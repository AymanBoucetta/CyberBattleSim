"""Politique « graphe » pour MaskablePPO (phase 8) : mêmes poids pour toutes les machines, actions notées par structure.

Deux défauts de la politique perceptron (phases 1-7) que celle-ci corrige :
  1. Elle apprend par indice : « l'identifiant 3 ouvre la machine 5 » doit être redécouvert pour chaque couple, donc
     la difficulté croît avec le nombre de machines (le « mur de taille » mesuré en 7c).
  2. Sa couche de sortie a une case par action (4589) sans aucun lien entre actions voisines.

Ici :
  - un encodeur de machine et un encodeur d'identifiant, PARTAGÉS entre tous les emplacements ;
  - K tours de passage de messages sur le graphe de ce qui a été appris (qui a révélé qui) + liens identifiant -> machine
    visée : une machine « sait » ainsi ce que ses voisines et ses identifiants valent ;
  - le score d'une action est calculé à partir des vecteurs des machines/identifiants qu'elle met en jeu :
        connect(s, t, p, c) = a(s) + b(t) + g(c) + paire(s, t) + port(p) + (delta + f(t, c)) * [c ouvre t sur p]
    où [c ouvre t sur p] est LU dans l'observation (cache d'identifiants : machine visée et port de chaque identifiant).
    C'est une information que l'attaquant possède ; la politique la reçoit sous une forme exploitable au lieu de devoir
    la reconstruire par cœur. Le MASQUE D'ACTIONS reste celui du simulateur, inchangé : rien n'est interdit à la main.
La sortie est exactement le même espace d'actions aplati que le perceptron (4589), donc évaluation et masque inchangés.
"""
from __future__ import annotations

import math

import torch as th
from torch import nn

from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from efm.envs.graphobs import C, CRED_F, GLOB_F, N, NODE_F, P, unpack

DELTA_INIT = 1.0  # prior de départ « un identifiant qui correspond à la cible est prometteur » ; appris ensuite


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class _Layer(nn.Module):
    """Un tour de messages : machine <- (machines révélées, machines révélatrices, identifiants qui la visent)."""

    def __init__(self, d: int):
        super().__init__()
        self.w_out, self.w_in, self.w_cred = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.upd = _mlp(4 * d, d, d)
        self.norm = nn.LayerNorm(d)
        self.cred_from_node = nn.Linear(d, d)
        self.cred_norm = nn.LayerNorm(d)

    def forward(self, h, hc, a, mcn):
        deg_out = a.sum(-1, keepdim=True).clamp(min=1.0)
        deg_in = a.sum(-2).unsqueeze(-1).clamp(min=1.0)
        n_cred = mcn.sum(-2).unsqueeze(-1).clamp(min=1.0)                       # (B, N, 1) identifiants visant la machine
        m_out = a @ self.w_out(h) / deg_out
        m_in = a.transpose(-1, -2) @ self.w_in(h) / deg_in
        m_cred = mcn.transpose(-1, -2) @ self.w_cred(hc) / n_cred
        h = self.norm(h + self.upd(th.cat([h, m_out, m_in, m_cred], dim=-1)))
        hc = self.cred_norm(hc + th.relu(self.cred_from_node(mcn @ h)))      # l'identifiant voit l'état de sa cible
        return h, hc


class GraphExtractor(nn.Module):
    """Remplace mlp_extractor + action_net : de l'observation graphe aux logits d'actions (4589) et à un vecteur de valeur."""

    def __init__(self, dim: int = 64, layers: int = 3, n_local: int = 2, n_remote: int = 1):
        super().__init__()
        self.n_local, self.n_remote = n_local, n_remote
        self.latent_dim_pi = N * N * P * C + N * n_local + N * N * n_remote
        self.latent_dim_vf = dim
        self.node_in = _mlp(NODE_F, dim, dim)
        self.cred_in = _mlp(1 + P + 1, dim, dim)
        self.glob_in = nn.Linear(GLOB_F, dim)
        self.layers = nn.ModuleList(_Layer(dim) for _ in range(layers))
        # têtes d'actions
        self.a_src, self.b_dst, self.g_cred = (nn.Linear(dim, 1) for _ in range(3))
        self.pair_s, self.pair_t = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.port_bias = nn.Parameter(th.zeros(P))
        # f(t, c) = w . relu(U h_t + V h_c + b) : première couche d'un MLP sur [h_t, h_c], sans matérialiser la concaténation
        self.match_u, self.match_v = nn.Linear(dim, dim), nn.Linear(dim, dim, bias=False)
        self.match_out = nn.Linear(dim, 1)
        self.delta = nn.Parameter(th.tensor(DELTA_INIT))
        self.local_head = nn.Linear(dim, n_local)
        self.remote_u, self.remote_w = nn.Linear(dim, n_remote), nn.Linear(dim, n_remote)
        self.value_mlp = _mlp(3 * dim, dim, dim)
        self._scale_outputs()

    def _scale_outputs(self) -> None:
        """Sorties initiales petites : politique de départ quasi uniforme (comme l'init de SB3 pour la couche de sortie)."""
        for m in (self.a_src, self.b_dst, self.g_cred, self.local_head, self.remote_u, self.remote_w, self.match_out):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)

    # --- encodage commun ------------------------------------------------------------------------------------------
    def _encode(self, x):
        xn, xc, a, g = unpack(x)
        mcn = xc[..., 1:1 + N]                                   # (B, C, N) : l'identifiant c vise la machine n
        cp = xc[..., 1 + N:1 + N + P]                            # (B, C, P) : port de l'identifiant
        gl = self.glob_in(g)                                     # (B, d)
        h = self.node_in(xn) + gl.unsqueeze(-2)
        hc = self.cred_in(th.cat([xc[..., :1], cp, xc[..., -1:]], dim=-1))
        for layer in self.layers:
            h, hc = layer(h, hc, a, mcn)
        return h, hc, mcn, cp, xn, g, gl

    def forward_actor(self, x):
        h, hc, mcn, cp, _, _, _ = self._encode(x)
        d = h.shape[-1]
        alpha = self.a_src(h).squeeze(-1)                         # (B, N)   machine source
        beta = self.b_dst(h).squeeze(-1)                          # (B, N)   machine cible
        gamma = self.g_cred(hc).squeeze(-1)                       # (B, C)   identifiant
        pair = th.einsum("bsd,btd->bst", self.pair_s(h), self.pair_t(h)) / math.sqrt(d)   # (B, N, N)
        # f(t, c) : valeur apprise d'un identifiant pour une cible ; (B, N, C)
        f = self.match_out(th.relu(self.match_u(h).unsqueeze(-2) + self.match_v(hc).unsqueeze(-3))).squeeze(-1)
        opens = th.einsum("bct,bcp->btpc", mcn, cp)               # (B, N, P, C) : 1 si l'identifiant c ouvre t sur p
        match = (self.delta + f).unsqueeze(-2) * opens
        connect = (alpha[:, :, None, None, None] + beta[:, None, :, None, None] + gamma[:, None, None, None, :]
                   + pair[:, :, :, None, None] + self.port_bias[None, None, None, :, None] + match[:, None])
        local = self.local_head(h)                                # (B, N, n_local)
        remote = self.remote_u(h)[:, :, None, :] + self.remote_w(h)[:, None, :, :]        # (B, N, N, n_remote)
        b = x.shape[0]
        return th.cat([connect.reshape(b, -1), local.reshape(b, -1), remote.reshape(b, -1)], dim=-1)

    def forward_critic(self, x):
        h, _, _, _, xn, _, gl = self._encode(x)
        disc, owned = xn[..., 0:1], xn[..., 1:2]
        m_disc = (h * disc).sum(-2) / disc.sum(-2).clamp(min=1.0)
        m_own = (h * owned).sum(-2) / owned.sum(-2).clamp(min=1.0)
        return self.value_mlp(th.cat([m_disc, m_own, gl], dim=-1))

    def forward(self, x):
        return self.forward_actor(x), self.forward_critic(x)


class GraphPolicy(MaskableActorCriticPolicy):
    """MaskablePPO avec l'extracteur graphe. `graph_dim` / `graph_layers` passent par `policy_kwargs`."""

    def __init__(self, *args, graph_dim: int = 64, graph_layers: int = 3, **kwargs):
        self.graph_dim, self.graph_layers = graph_dim, graph_layers
        kwargs.setdefault("ortho_init", False)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = GraphExtractor(self.graph_dim, self.graph_layers)

    def _build(self, lr_schedule) -> None:
        self._build_mlp_extractor()
        if self.mlp_extractor.latent_dim_pi != self.action_space.n:
            raise ValueError(f"{self.mlp_extractor.latent_dim_pi} logits attendus mais l'espace d'actions en a {self.action_space.n}")
        self.action_net = nn.Identity()       # les logits sortent déjà de l'extracteur
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
