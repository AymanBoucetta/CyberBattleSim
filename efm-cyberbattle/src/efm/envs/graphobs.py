"""Observation « graphe » : ce que l'attaquant SAIT, rangé par machine et par identifiant (phase 8).

Pourquoi : l'observation aplatie (phase 7) est un vecteur dont chaque case n'a de sens que pour UN indice de machine.
Un perceptron doit donc réapprendre « quel identifiant ouvre quelle machine » pour chaque indice, et l'espace d'actions
(n x n x ports x identifiants) explose avec la taille. Ici l'observation garde la MÊME information de jeu, mais :
  - rangée par machine (X_noeud) et par identifiant (X_cred), pour qu'un réseau partage ses poids entre machines ;
  - complétée par la MÉMOIRE de ce que l'attaquant a lui-même fait (quelles vulnérabilités déjà lancées sur quelle
    machine, quelles machines il a possédées puis perdues, qui a révélé qui). Le simulateur ne la fournit pas, alors
    que l'attaquant la connaît : ce sont ses propres actions. Aucune information cachée n'est ajoutée (pas de lecture
    de la topologie réelle, ni des machines non découvertes).

Disposition du vecteur (float32, tout dans [0, 1]) :
    [ X_noeud (N x NODE_F) | X_cred (C x CRED_F) | A (N x N) | G (GLOB_F) ]
  X_noeud  : découverte, possédée, perdue (possédée puis reprise par le défenseur), vulnérabilité locale 0 / 1 déjà
             lancée ici, nombre de tentatives de connexion vers cette machine (plafonné) ;
  X_cred   : valide, machine visée (one-hot sur N), port (one-hot), nombre d'essais (plafonné) ;
  A[s, t]  : 1 si une action lancée depuis s a RÉVÉLÉ la machine t (graphe de ce qu'on a appris du réseau) ;
  G        : machines découvertes, possédées, identifiants connus (fractions), avancement dans l'épisode.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from efm.netspec import CRED_BOUND, NODE_BOUND

N = NODE_BOUND          # emplacements de machines (bornes communes à tous les réseaux)
C = CRED_BOUND          # emplacements d'identifiants
P = 2                   # ports (SSH, HTTPS) : vérifié contre les bornes du simulateur à la construction
NODE_F = 6
CRED_F = 1 + N + P + 1
GLOB_F = 4
OBS_DIM = N * NODE_F + C * CRED_F + N * N + GLOB_F
TRY_CAP = 4.0           # plafond du compteur d'essais (normalisé par ce plafond)
EP_NORM = 2000.0        # normalisation de l'avancement dans l'épisode


def unpack(x):
    """Découpe un vecteur d'observation (numpy ou torch, avec ou sans dimension de lot) en ses quatre blocs."""
    a = N * NODE_F
    b = a + C * CRED_F
    c = b + N * N
    lead = x.shape[:-1]
    return (x[..., :a].reshape(*lead, N, NODE_F), x[..., a:b].reshape(*lead, C, CRED_F),
            x[..., b:c].reshape(*lead, N, N), x[..., c:])


class GraphObservationWrapper(gym.Wrapper):
    """Se place SOUS `FlatMaskedActionWrapper` : reçoit donc l'action native (dict) et peut la mémoriser."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        b = env.unwrapped.bounds
        if (b.maximum_node_count, b.maximum_total_credentials, b.port_count) != (N, C, P):
            raise ValueError(f"bornes inattendues {b}: l'observation graphe suppose {N} machines, {C} identifiants, {P} ports")
        self._n_local = b.local_attacks_count
        self.observation_space = spaces.Box(0.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self._reset_memory()

    def _reset_memory(self) -> None:
        self._edges = np.zeros((N, N), np.float32)
        self._done_local = np.zeros((N, self._n_local), np.float32)
        self._tries_node = np.zeros(N, np.float32)
        self._tries_cred = np.zeros(C, np.float32)
        self._ever_owned = np.zeros(N, np.float32)
        self._n_disc = 0
        self._t = 0

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self._reset_memory()
        self._n_disc = int(obs["discovered_node_count"])
        return self._encode(obs), info

    def step(self, action):
        (kind, coords), = action.items()
        before = self._n_disc
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._t += 1
        self._n_disc = int(obs["discovered_node_count"])
        if kind == "local_vulnerability":
            s, v = int(coords[0]), int(coords[1])
            self._done_local[s, v] = 1.0
            if self._n_disc > before:                      # ce que cette action vient de révéler
                self._edges[s, before:self._n_disc] = 1.0
        elif kind == "connect":
            _, t, _, c = (int(z) for z in coords)
            self._tries_node[t] += 1.0
            self._tries_cred[c] += 1.0
        return self._encode(obs), reward, terminated, truncated, info

    def _encode(self, obs) -> np.ndarray:
        priv = np.asarray(obs["nodes_privilegelevel"])
        disc = (np.arange(N) < self._n_disc).astype(np.float32)
        owned = (priv > 0).astype(np.float32)
        self._ever_owned = np.maximum(self._ever_owned, owned)
        lost = self._ever_owned * (1.0 - owned)
        nodes = np.concatenate([disc[:, None], owned[:, None], lost[:, None], self._done_local,
                                np.minimum(self._tries_node, TRY_CAP)[:, None] / TRY_CAP], axis=1)

        n_cred = int(obs["credential_cache_length"])
        cache = np.asarray(obs["credential_cache_matrix"])      # (C, 2) : machine visée, port
        creds = np.zeros((C, CRED_F), np.float32)
        for c in range(n_cred):
            creds[c, 0] = 1.0
            creds[c, 1 + int(cache[c, 0])] = 1.0
            creds[c, 1 + N + int(cache[c, 1])] = 1.0
        creds[:, -1] = np.minimum(self._tries_cred, TRY_CAP) / TRY_CAP

        glob = np.array([self._n_disc / N, owned.sum() / N, n_cred / C, min(self._t, EP_NORM) / EP_NORM], np.float32)
        return np.concatenate([nodes.ravel(), creds.ravel(), self._edges.ravel(), glob]).astype(np.float32)
