"""Phase 7f : ajouter des réseaux CYCLIQUES à l'entraînement lève-t-il l'échec sur les réseaux cycliques ?

PHASE 8 : l'option `--arch graph` entraîne la MÊME expérience (mêmes réseaux, graines, budget, hyperparamètres PPO, évaluation) avec
l'observation par machine + la politique graphe ; seul `--arch mlp` (défaut) reproduit les phases 7. Le groupe `test_big` (9-12 machines,
dont 11-12 jamais approchés à l'entraînement) a été ajouté pour tester directement le « mur de taille ».

CONTEXTE (mesures 7d/7e) : les 24 réseaux d'entraînement de la phase 7 étaient tous acycliques. Contre M1, les 3 attaquants
font 95-100 % sur un anneau mais 0 % sur une chaîne bidirectionnelle (ils plafonnent à 3 machines sur 5) et ~33 % sur une maille
(ils approchent de la victoire mais ne tiennent pas).

HYPOTHÈSE H10 (écrite AVANT les résultats) :
  Un attaquant entraîné sur un MÉLANGE (24 réseaux acycliques + 24 cycliques) réussit nettement mieux que le témoin (24 acycliques,
  même budget) sur des réseaux cycliques JAMAIS VUS : au moins +30 points sur les 12 cycliques générés tenus à l'écart, et sa réussite
  sur la chaîne bidirectionnelle dessinée à la main dépasse 0 % ; SANS perdre plus de 10 points sur les acycliques jamais vus.
  Si la chaîne bidirectionnelle reste à ~0 % malgré des cycles à l'entraînement, l'échec n'est pas un manque de diversité mais une
  limite de la représentation (perceptron sur observation aplatie) : cela justifierait l'architecture graphe.

TROIS BRAS, mêmes graines, même budget, même évaluation : `mixte` (24 acycliques + 24 cycliques), `temoin` (24 acycliques) et `controle`
(24 acycliques + 24 AUTRES acycliques de tailles 4-8 : même nombre et même gabarit que les cycliques, sans cycle). Le contrôle sépare l'effet
« cycles » de l'effet « davantage de petits réseaux » (le mixte contient beaucoup de réseaux de 4-5 machines).

GARDE-FOUS : (1) aucun réseau d'entraînement n'est isomorphe (à renommage près) à un réseau de test : les doublons sont RETIRÉS de
l'entraînement et comptés ; (2) tous les réseaux sont solubles (solveur) ; (3) cycles garantis et vérifiés pour les cycliques ;
(4) le scripté est évalué sur les mêmes réseaux (référence basse).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
from networkx.algorithms.isomorphism import DiGraphMatcher

from efm.evaluate import greedy_connect_policy
from efm.netgen import generate, generate_cyclic, has_cycle
from efm.netpool import MultiNetEnv, evaluate_spec
from efm.netspec import NetSpec
from efm.seeding import seed_everything
from efm.solver import coverage

TRAIN_ACYC = list(range(0, 24))
TRAIN_CYC = list(range(200, 224))
TRAIN_CTRL = list(range(400, 424))  # bras contrôle : 24 réseaux ACYCLIQUES de tailles 4-8 (même gabarit que les cycliques)
TEST_ACYC = list(range(100, 112))
TEST_CYC = list(range(300, 312))
TEST_BIG = list(range(500, 512))   # phase 8 : réseaux de 9 à 12 machines (11 et 12 : plus grands que tout l'entraînement)
HAND_ACYC = ["networks/arbre.yaml", "networks/deux_chemins.yaml", "networks/exemple.yaml"]
HAND_CYC = ["networks/cycle_anneau.yaml", "networks/cycle_bidirectionnel.yaml", "networks/cycle_maille.yaml"]


def _graph(spec: NetSpec) -> nx.DiGraph:
    g = nx.DiGraph()
    for m, info in spec.machines.items():
        g.add_node(m, start=(m == spec.start), high=(info.get("value", 100) >= 1000))
        for nb in info.get("links", []):
            g.add_edge(m, nb)
    return g


def same_network(a: NetSpec, b: NetSpec) -> bool:
    """Isomorphes à renommage près (en respectant la machine de départ et la cible de forte valeur)."""
    ga, gb = _graph(a), _graph(b)
    if ga.number_of_nodes() != gb.number_of_nodes() or ga.number_of_edges() != gb.number_of_edges():
        return False
    return DiGraphMatcher(ga, gb, node_match=lambda x, y: x["start"] == y["start"] and x["high"] == y["high"]).is_isomorphic()


def build_sets() -> Dict[str, List[NetSpec]]:
    sets = {
        "train_acyc": [generate(s) for s in TRAIN_ACYC],
        "train_cyc": [generate_cyclic(s) for s in TRAIN_CYC],
        "train_ctrl": [generate(s, min_nodes=4, max_nodes=8) for s in TRAIN_CTRL],
        "test_acyc": [generate(s) for s in TEST_ACYC],
        "test_cyc": [generate_cyclic(s) for s in TEST_CYC],
        "test_big": [generate(s, min_nodes=9, max_nodes=12) for s in TEST_BIG],
        "hand_acyc": [NetSpec.from_yaml(p) for p in HAND_ACYC],
        "hand_cyc": [NetSpec.from_yaml(p) for p in HAND_CYC],
    }
    for name in ("test_cyc", "hand_cyc"):
        assert all(has_cycle(s) for s in sets[name]), f"{name} : un réseau sans cycle"
    assert not any(has_cycle(s) for s in sets["train_ctrl"]), "train_ctrl : un réseau avec cycle"
    for name in ("test_acyc", "test_big", "hand_acyc"):
        assert not any(has_cycle(s) for s in sets[name]), f"{name} : un réseau avec cycle"
    for group in sets.values():
        assert all(coverage(s) == 1.0 for s in group), "réseau non entièrement soluble"
    return sets


def drop_duplicates(sets: Dict[str, List[NetSpec]]) -> Tuple[Dict[str, List[NetSpec]], int]:
    """Retire de l'entraînement tout réseau isomorphe à un réseau de test (aucune fuite possible)."""
    tests = [s for k in ("test_acyc", "test_cyc", "test_big", "hand_acyc", "hand_cyc") for s in sets[k]]
    removed = 0
    for key in ("train_acyc", "train_cyc", "train_ctrl"):
        kept = []
        for s in sets[key]:
            if any(same_network(s, t) for t in tests):
                removed += 1
            else:
                kept.append(s)
        sets[key] = kept
    return sets, removed


def _rate(eps) -> float:
    return float(np.mean([e.success for e in eps]))


def run_seed(arm: str, seed: int, timesteps: int, episodes: int, scripted_episodes: int, max_steps: int, defender: str,
             save_dir: str | None, arch: str = "mlp") -> dict:
    from sb3_contrib import MaskablePPO

    if arm not in ("mixte", "temoin", "controle"):
        raise ValueError("arm doit valoir 'mixte', 'temoin' ou 'controle'")
    sets, removed = drop_duplicates(build_sets())
    extra = {"mixte": sets["train_cyc"], "controle": sets["train_ctrl"], "temoin": []}[arm]
    train = sets["train_acyc"] + extra
    seed_everything(seed)
    if arch not in ("mlp", "graph"):
        raise ValueError("arch doit valoir 'mlp' ou 'graph'")
    obs_mode = "graph" if arch == "graph" else "flat"   # phase 8 : observation par machine + politique graphe
    env = MultiNetEnv(specs=train, max_steps=max_steps, defender=defender, pick_seed=seed, obs=obs_mode)
    # MÊMES hyperparamètres PPO pour les deux architectures : seule la représentation change
    if arch == "graph":
        from efm.graphpolicy import GraphPolicy
        model = MaskablePPO(GraphPolicy, env, seed=seed, verbose=0, n_steps=1024, batch_size=256, ent_coef=0.01,
                            policy_kwargs=dict(graph_dim=64, graph_layers=3))
    else:
        model = MaskablePPO("MlpPolicy", env, seed=seed, verbose=0, n_steps=1024, batch_size=256, ent_coef=0.01)
    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps)
    train_s = time.perf_counter() - t0
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        model.save(str(Path(save_dir) / (f"phase7f_{arm}_s{seed}" if arch == "mlp" else f"phase8_{arm}_s{seed}")))

    learned = lambda obs, mask, rng: int(model.predict(obs, action_masks=mask, deterministic=False)[0])
    eval_seed = 60_000 + seed
    out = {"arch": arch, "arm": arm, "attacker_seed": seed, "defender": defender, "timesteps": timesteps, "train_networks": len(train),
           "duplicates_removed": removed, "train_seconds": round(train_s, 1), "groups": {}}
    for group in ("test_acyc", "test_cyc", "hand_acyc", "hand_cyc", "test_big"):
        rows = []
        for spec in sets[group]:
            rows.append({"net": spec.name, "n": len(spec.machines),
                         "appris": _rate(evaluate_spec(learned, spec, episodes, eval_seed, max_steps, defender, obs=obs_mode)),
                         "scripte": _rate(evaluate_spec(greedy_connect_policy, spec, scripted_episodes, eval_seed, max_steps, defender))})
        out["groups"][group] = rows
    return out


def main():
    ap = argparse.ArgumentParser(description="Phase 7f : cycles à l'entraînement")
    ap.add_argument("--arm", choices=["mixte", "temoin", "controle"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--timesteps", type=int, default=600_000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--scripted-episodes", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--defender", default="M1")
    ap.add_argument("--arch", choices=["mlp", "graph"], default="mlp", help="mlp : phases 1-7 ; graph : phase 8")
    ap.add_argument("--save-dir", default="results/models")
    ap.add_argument("--out", default="results/phase7f_ayman.jsonl")
    a = ap.parse_args()
    row = run_seed(a.arm, a.seed, a.timesteps, a.eval_episodes, a.scripted_episodes, a.max_steps, a.defender, a.save_dir, a.arch)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    g = row["groups"]
    mean = lambda k, w: float(np.mean([r[w] for r in g[k]]))
    print(f"[{a.arch}/{a.arm} s{a.seed}] acycliques jamais vus {mean('test_acyc','appris'):.0%} | cycliques jamais vus {mean('test_cyc','appris'):.0%} "
          f"| main cycliques {mean('hand_cyc','appris'):.0%} | scripté cycliques {mean('test_cyc','scripte'):.0%} | {row['train_seconds']}s")


if __name__ == "__main__":
    main()
