"""Phase 7c : le « mur de taille » vient-il du budget de pas (1000) ou de la capacité de l'attaquant ?

HYPOTHÈSE H8 (écrite AVANT les résultats) :
  Sur les réseaux de 8 à 10 machines, contre M1, une partie de l'échec est un artefact du plafond de 1000 pas par épisode
  (mesuré : le scripté met ~700 pas pour 9 machines SANS défenseur). Donc, avec les MÊMES modèles évalués à 3000 puis
  6000 pas, le taux de réussite à 9-10 machines monte nettement (au moins +30 points). Si ce n'est pas le cas, le mur
  est une limite de capacité de la politique (architecture / observation), pas de temps.

Aucun réentraînement : on recharge les modèles de la phase 7b (results/models/phase7_M1_s<graine>.zip) et on change
seulement la limite de pas à l'ÉVALUATION. Pour chaque taille de réseau et chaque budget on sépare les issues :
succès / évincé par le défenseur / timeout. C'est ce qui dit POURQUOI l'attaquant échoue.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from efm.netgen import generate
from efm.netpool import evaluate_spec
from efm.phase7a import HELDOUT_SEEDS, TRAIN_SEEDS

MIN_SIZE = 8  # on ne regarde que les réseaux où le mur apparaît (8 machines et plus)


def pick_specs():
    """Réseaux de taille >= MIN_SIZE parmi tous les réseaux connus (entraînement + jamais vus), avec leur origine."""
    out = []
    for origin, seeds in (("train", TRAIN_SEEDS), ("heldout", HELDOUT_SEEDS)):
        for s in seeds:
            spec = generate(s)
            if len(spec.machines) >= MIN_SIZE:
                out.append((origin, s, spec))
    return out


def run(model_path: str, budgets, episodes: int, defender: str) -> dict:
    from sb3_contrib import MaskablePPO

    model = MaskablePPO.load(model_path)

    def policy(obs, mask, rng):
        return int(model.predict(obs, action_masks=mask, deterministic=False)[0])

    cells = defaultdict(list)  # (taille, budget) -> liste d'épisodes
    for origin, seed, spec in pick_specs():
        for budget in budgets:
            eps = evaluate_spec(policy, spec, episodes, seed=30_000 + seed, max_steps=budget, defender=defender)
            cells[(len(spec.machines), budget)].extend(eps)
    rows = []
    for (n, budget), eps in sorted(cells.items()):
        wins = [e for e in eps if e.success]
        rows.append({"n": n, "budget": budget, "episodes": len(eps),
                     "success": sum(e.success for e in eps) / len(eps),
                     "evicted": sum(e.outcome == "evicted" for e in eps) / len(eps),
                     "timeout": sum(e.outcome == "timeout" for e in eps) / len(eps),
                     "steps_to_goal": float(np.mean([e.steps for e in wins])) if wins else None})
    return {"model": Path(model_path).name, "defender": defender, "episodes_per_cell": episodes, "cells": rows}


def main():
    ap = argparse.ArgumentParser(description="Phase 7c : budget de pas contre capacité (modèles de la phase 7b rechargés)")
    ap.add_argument("--model", required=True, help="chemin du modèle .zip (phase 7b)")
    ap.add_argument("--budgets", type=int, nargs="+", default=[1000, 3000, 6000])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--defender", default="M1")
    ap.add_argument("--out", default="results/phase7_diag_ayman.jsonl")
    args = ap.parse_args()
    if not Path(args.model).exists():
        raise SystemExit(f"modèle introuvable : {args.model} (lance d'abord la phase 7b détaillée, qui le sauvegarde)")
    row = run(args.model, args.budgets, args.episodes, args.defender)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    for c in row["cells"]:
        print(f"{row['model']} | {c['n']:2d} machines | {c['budget']:4d} pas | succès {c['success']:.0%} "
              f"évincé {c['evicted']:.0%} timeout {c['timeout']:.0%}")


if __name__ == "__main__":
    main()
