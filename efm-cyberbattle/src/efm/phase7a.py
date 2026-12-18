"""Phase 7a : un seul attaquant, entraîné sur beaucoup de réseaux, testé sur des réseaux jamais vus.

HYPOTHÈSE (écrite AVANT les résultats) :
  H7 — Un attaquant MaskablePPO entraîné sur un ensemble de réseaux générés (un réseau différent par épisode) réussit
       sur des réseaux TENUS À L'ÉCART (graines jamais vues + réseaux dessinés à la main) à un taux proche de celui
       qu'il atteint sur ses réseaux d'entraînement. Concrètement : écart (entraînement − jamais vus) faible, et taux
       sur les jamais-vus nettement supérieur à l'attaquant scripté de référence. S'il réussit sur les jamais-vus,
       c'est qu'il a appris une POLITIQUE d'attaque transférable, pas la carte d'un réseau particulier.

  Garde-fous (pour ne pas se mentir) :
   - référence basse : l'attaquant scripté greedy-connect sur les mêmes réseaux jamais vus (un attaquant appris qui ne
     le dépasse pas n'a rien appris d'utile) ;
   - référence haute : le solver dit que chaque réseau est entièrement soluble (100 % atteignable), donc 100 % est
     le plafond théorique ;
   - aucun réseau de test n'est dans l'ensemble d'entraînement (vérifié : intersection des graines vide).

Sortie : results/phase7a_ayman.jsonl (une ligne par graine d'entraînement de l'attaquant) + results/phase7a.md.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from efm.evaluate import EpisodeResult, greedy_connect_policy
from efm.netgen import generate
from efm.netpool import MultiNetEnv, evaluate_spec
from efm.seeding import seed_everything
from efm.solver import coverage

# Ensembles de réseaux : DISJOINTS par construction (plages de graines séparées).
TRAIN_SEEDS = list(range(0, 24))      # réseaux vus pendant l'entraînement
HELDOUT_SEEDS = list(range(100, 112))  # réseaux générés jamais vus
HAND_NETS = ["networks/arbre.yaml", "networks/deux_chemins.yaml", "networks/exemple.yaml"]  # dessinés à la main


def _rate(episodes: List[EpisodeResult]) -> float:
    return float(np.mean([e.success for e in episodes])) if episodes else 0.0


def _eval_group(policy, specs, episodes: int, seed: int, max_steps: int, defender: str = "none") -> float:
    """Taux de succès moyen sur un groupe de réseaux (moyenne des taux par réseau)."""
    return float(np.mean([_rate(evaluate_spec(policy, s, episodes, seed, max_steps, defender)) for s in specs]))


def run_seed(attacker_seed: int, timesteps: int, eval_episodes: int, max_steps: int, defender: str = "none",
             detail: bool = False, save_dir: str | None = None) -> Dict:
    from sb3_contrib import MaskablePPO

    seed_everything(attacker_seed)
    train_specs = [generate(s) for s in TRAIN_SEEDS]
    heldout_specs = [generate(s) for s in HELDOUT_SEEDS]
    from efm.netspec import NetSpec
    hand_specs = [NetSpec.from_yaml(p) for p in HAND_NETS]

    env = MultiNetEnv(TRAIN_SEEDS, max_steps=max_steps, defender=defender, pick_seed=attacker_seed)
    model = MaskablePPO("MlpPolicy", env, seed=attacker_seed, verbose=0, n_steps=1024, batch_size=256, ent_coef=0.01)
    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps)
    train_s = time.perf_counter() - t0

    def policy(obs, mask, rng):
        return int(model.predict(obs, action_masks=mask, deterministic=False)[0])

    eval_seed = 10_000 + attacker_seed
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        model.save(str(Path(save_dir) / f"phase7_{defender}_s{attacker_seed}"))
    # on sous-échantillonne les réseaux d'entraînement évalués (sinon trop long) : 6 réseaux représentatifs
    train_sample = train_specs[::4]
    par_reseau = None
    if detail:  # taux par réseau + taille : permet de comparer train et jamais-vus A TAILLE ÉGALE
        def per_net(seeds, specs):
            return [{"seed": sd, "n": len(sp.machines),
                     "rate": _rate(evaluate_spec(policy, sp, eval_episodes, eval_seed, max_steps, defender))}
                    for sd, sp in zip(seeds, specs)]
        par_reseau = {"train": per_net(TRAIN_SEEDS, train_specs), "heldout": per_net(HELDOUT_SEEDS, heldout_specs)}
    return {
        "par_reseau": par_reseau,
        "attacker_seed": attacker_seed,
        "defender": defender,
        "timesteps": timesteps,
        "eval_episodes": eval_episodes,
        "train_seeds": len(TRAIN_SEEDS),
        "heldout_seeds": HELDOUT_SEEDS,
        "appris": {
            "entrainement": _eval_group(policy, train_sample, eval_episodes, eval_seed, max_steps, defender),
            "generes_jamais_vus": _eval_group(policy, heldout_specs, eval_episodes, eval_seed, max_steps, defender),
            "dessines_main": _eval_group(policy, hand_specs, eval_episodes, eval_seed, max_steps, defender),
        },
        "scripte": {
            "generes_jamais_vus": _eval_group(greedy_connect_policy, heldout_specs, eval_episodes, eval_seed, max_steps, defender),
            "dessines_main": _eval_group(greedy_connect_policy, hand_specs, eval_episodes, eval_seed, max_steps, defender),
        },
        "train_seconds": round(train_s, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Phase 7a : généralisation d'un attaquant à des réseaux jamais vus")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="graines de l'attaquant (répétitions)")
    ap.add_argument("--timesteps", type=int, default=300_000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--defender", default="none", help="none (7a) | M1 | M2 | M3 (7b)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--detail", action="store_true", help="taux par réseau (train + jamais vus) avec la taille")
    ap.add_argument("--save-dir", default=None, help="dossier où sauver le modèle entraîné")
    args = ap.parse_args()

    # garde-fou : tous les réseaux de test sont entièrement solubles, et disjoints de l'entraînement
    assert not (set(TRAIN_SEEDS) & set(HELDOUT_SEEDS)), "les graines d'entraînement et de test doivent être disjointes"
    for s in HELDOUT_SEEDS:
        assert coverage(generate(s)) == 1.0, f"réseau de test gen{s} non entièrement soluble"

    out = Path(args.out or f"results/phase7_{args.defender}_ayman.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in args.seeds:
        row = run_seed(s, args.timesteps, args.eval_episodes, args.max_steps, args.defender, args.detail, args.save_dir)
        rows.append(row)
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        a = row["appris"]
        print(f"[seed {s}] entraînement {a['entrainement']:.0%} | jamais vus {a['generes_jamais_vus']:.0%} "
              f"| main {a['dessines_main']:.0%} | scripté jamais vus {row['scripte']['generes_jamais_vus']:.0%} "
              f"| {row['train_seconds']}s")
    return rows


if __name__ == "__main__":
    main()
