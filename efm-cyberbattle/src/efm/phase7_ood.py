"""Phase 7d : l'attaquant sait-il s'infiltrer dans des réseaux CYCLIQUES, d'une famille qu'il n'a jamais vue ?

Constat d'audit : les 24 réseaux d'entraînement, les 12 jamais vus et les 3 dessinés à la main sont TOUS sans cycle (graphes
orientés acycliques : le générateur ne relie qu'une machine vers une machine d'indice supérieur). La généralisation mesurée
vaut donc pour cette famille. Ce test sort de la famille : anneau, chaîne bidirectionnelle, maille avec retours en arrière.

HYPOTHÈSE H9 (écrite AVANT les résultats) : sur ces réseaux cycliques, l'attaquant appris reste au-dessus de l'attaquant
scripté face à M1, avec une baisse modérée par rapport aux réseaux sans cycle de même taille (<= 6 machines : 100 %).
Si l'attaquant tombe au niveau du scripté ou en dessous, la généralisation était limitée à la famille sans cycle.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from efm.evaluate import greedy_connect_policy
from efm.netpool import evaluate_spec
from efm.netspec import NetSpec
from efm.solver import coverage

NETS = ["networks/cycle_anneau.yaml", "networks/cycle_bidirectionnel.yaml", "networks/cycle_maille.yaml"]


def main():
    from sb3_contrib import MaskablePPO

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--budgets", type=int, nargs="+", default=[1000, 3000])
    ap.add_argument("--defender", default="M1")
    ap.add_argument("--out", default="results/phase7_ood_ayman.jsonl")
    a = ap.parse_args()
    if not Path(a.model).exists():
        raise SystemExit(f"modèle introuvable : {a.model}")
    model = MaskablePPO.load(a.model)
    learned = lambda obs, mask, rng: int(model.predict(obs, action_masks=mask, deterministic=False)[0])
    rows = []
    for path in NETS:
        spec = NetSpec.from_yaml(path)
        assert coverage(spec) == 1.0, f"{path} n'est pas entièrement soluble"
        for budget in a.budgets:
            r = {"model": Path(a.model).name, "net": spec.name, "n": len(spec.machines), "budget": budget, "defender": a.defender}
            for who, pol in (("appris", learned), ("scripte", greedy_connect_policy)):
                eps = evaluate_spec(pol, spec, a.episodes, seed=40_000, max_steps=budget, defender=a.defender)
                r[who] = float(np.mean([e.success for e in eps]))
            rows.append(r)
            print(f"{r['model']} | {spec.name:22s} {r['n']} machines | {budget} pas | appris {r['appris']:.0%} | scripté {r['scripte']:.0%}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
