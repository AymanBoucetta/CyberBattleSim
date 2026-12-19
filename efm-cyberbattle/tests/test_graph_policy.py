"""Phase 8 : observation graphe et politique graphe.

On vérifie ce dont les résultats dépendent : (1) l'observation ne contient que ce que l'attaquant sait et reste cohérente
avec le simulateur ; (2) la politique est EQUIVARIANTE : renommer les machines (et les identifiants) renomme les logits
de la même façon, c'est ce qui permet de partager les poids entre réseaux de formes différentes ; (3) l'indice d'action
produit par la politique correspond à l'action que l'enveloppe décode.
"""
import numpy as np
import pytest
import torch as th

from efm.envs.graphobs import C, CRED_F, N, NODE_F, OBS_DIM, P, unpack
from efm.graphpolicy import GraphExtractor
from efm.netgen import generate
from efm.netspec import make_spec_env


def _env(seed=3, **kw):
    return make_spec_env(generate(seed), obs="graph", max_steps=200, **kw)


def test_dimensions_et_bornes():
    env = _env()
    obs, _ = env.reset()
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    assert obs.min() >= 0.0 and obs.max() <= 1.0
    assert env.action_space.n == N * N * P * C + N * 2 + N * N * 1


def test_etat_initial_ne_contient_que_la_machine_de_depart():
    obs, _ = _env().reset()
    xn, xc, a, g = unpack(obs)
    assert xn[:, 0].sum() == 1 and xn[:, 1].sum() == 1 and xn[0, 0] == 1 and xn[0, 1] == 1   # une machine connue, possédée
    assert xc[:, 0].sum() == 0 and a.sum() == 0                                             # ni identifiant ni arête


def test_memoire_des_actions_et_aretes():
    env = _env()
    obs, _ = env.reset()
    mask = env.action_masks()
    # la première action locale valide : vulnérabilité 0 de la machine 0 (T1083 : révèle les voisins)
    idx = int(np.flatnonzero(mask)[np.flatnonzero(mask) >= N * N * P * C][0])
    obs, *_ = env.step(idx)
    xn, _, a, _ = unpack(obs)
    assert xn[0, 3] == 1.0                                     # vulnérabilité locale 0 marquée « déjà lancée » sur la machine 0
    n_disc = int(xn[:, 0].sum())
    assert n_disc > 1 and a[0].sum() == n_disc - 1             # la machine 0 a révélé exactement les nouvelles machines
    assert a[1:].sum() == 0


def test_perte_de_machine_signalee():
    """Une machine possédée puis reprise par le défenseur est marquée « perdue » (et plus « possédée »)."""
    env = make_spec_env(generate(3), obs="graph", max_steps=400, defender="M1")
    env.reset()
    rng = np.random.default_rng(0)
    seen_lost = False
    for _ in range(400):
        mask = env.action_masks()
        obs, _, term, trunc, _ = env.step(int(rng.choice(np.flatnonzero(mask))))
        xn = unpack(obs)[0]
        assert not np.any((xn[:, 1] == 1) & (xn[:, 2] == 1))   # jamais « possédée » ET « perdue »
        seen_lost |= bool(xn[:, 2].any())
        if term or trunc:
            break
    assert seen_lost, "le défenseur M1 aurait dû reprendre au moins une machine en 400 pas aléatoires"


def _random_obs(b, rng):
    x = rng.random((b, OBS_DIM), dtype=np.float32)
    xn, xc, a, g = unpack(x)
    # des identifiants cohérents : one-hot de cible et de port
    xc[..., 1:1 + N] = np.eye(N, dtype=np.float32)[rng.integers(0, N, (b, C))]
    xc[..., 1 + N:1 + N + P] = np.eye(P, dtype=np.float32)[rng.integers(0, P, (b, C))]
    return x


def test_equivariance_aux_permutations_de_machines_et_d_identifiants():
    th.manual_seed(0)
    net = GraphExtractor(dim=16, layers=3).eval()
    rng = np.random.default_rng(1)
    x = _random_obs(2, rng)
    pi, sg = rng.permutation(N), rng.permutation(C)           # nouveau nom de la machine i : pi[i] ; de l'identifiant c : sg[c]
    xn, xc, a, g = (np.array(v) for v in unpack(x))
    xn2, xc2, a2 = np.zeros_like(xn), np.zeros_like(xc), np.zeros_like(a)
    xn2[:, pi] = xn
    a2[:, pi[:, None], pi[None, :]] = a
    xc2[:, sg] = xc
    cible = xc[..., 1:1 + N]
    xc2[:, sg, 1:1 + N] = 0
    new_t = np.zeros_like(cible)
    new_t[..., pi] = cible
    xc2[:, sg, 1:1 + N] = new_t
    x2 = np.concatenate([xn2.reshape(2, -1), xc2.reshape(2, -1), a2.reshape(2, -1), g], axis=1)
    with th.no_grad():
        l1 = net.forward_actor(th.tensor(x))
        l2 = net.forward_actor(th.tensor(x2))
    k = N * N * P * C
    c1, c2 = l1[:, :k].reshape(2, N, N, P, C), l2[:, :k].reshape(2, N, N, P, C)
    # connect(s, t, p, c) du réseau d'origine == connect(pi[s], pi[t], p, sg[c]) du réseau renommé
    renomme = c2[:, pi][:, :, pi][..., sg]
    assert th.allclose(c1, renomme, atol=1e-4)
    loc1, loc2 = l1[:, k:k + N * 2].reshape(2, N, 2), l2[:, k:k + N * 2].reshape(2, N, 2)
    assert th.allclose(loc1, loc2[:, pi], atol=1e-4)
    # la valeur est invariante
    with th.no_grad():
        assert th.allclose(net.forward_critic(th.tensor(x)), net.forward_critic(th.tensor(x2)), atol=1e-4)


def test_un_pas_d_apprentissage_complet():
    """MaskablePPO + GraphPolicy tourne de bout en bout, avec masque, et sa sortie est une action décodable."""
    from sb3_contrib import MaskablePPO
    from efm.graphpolicy import GraphPolicy
    from efm.netpool import MultiNetEnv

    env = MultiNetEnv(seeds=[0, 1], max_steps=100, obs="graph")
    model = MaskablePPO(GraphPolicy, env, n_steps=128, batch_size=64, seed=0, verbose=0,
                        policy_kwargs=dict(graph_dim=16, graph_layers=2))
    model.learn(256)
    obs, _ = env.reset()
    action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
    assert env.action_masks()[int(action)]
