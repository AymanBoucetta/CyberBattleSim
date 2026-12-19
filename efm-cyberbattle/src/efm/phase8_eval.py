"""Phase 8 : évaluer des modèles DÉJÀ ENTRAÎNÉS (sans réentraîner) sur le groupe `test_big` (9-12 machines).

Sert à donner au perceptron des phases 7 le MÊME examen que le modèle graphe, sur les mêmes réseaux et avec la même graine
d'évaluation : la comparaison de taille se fait ainsi sur des modèles déjà produits, sans les réentraîner.
Les réseaux de test viennent de `phase7f.build_sets` (même générateur, mêmes graines) : rien n'est redéfini ici.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from efm.netpool import evaluate_spec
from efm.phase7f import _rate, build_sets


def main():
    ap = argparse.ArgumentParser(description="Évaluer des modèles sauvegardés sur test_big")
    ap.add_argument("--arch", choices=["mlp", "graph"], required=True)
    ap.add_argument("--arm", default="mixte")
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--prefix", required=True, help="préfixe des fichiers, ex. phase7f_mixte_s (cherche <prefix><graine>.zip)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--groups", nargs="+", default=["test_big"])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--defender", default="M1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from sb3_contrib import MaskablePPO

    sets = build_sets()
    obs_mode = "graph" if a.arch == "graph" else "flat"
    for seed in a.seeds:
        path = Path(a.models_dir) / f"{a.prefix}{seed}.zip"
        if not path.exists():
            raise FileNotFoundError(f"modèle introuvable : {path}")
        model = MaskablePPO.load(str(path), device="cpu")
        learned = lambda obs, mask, rng: int(model.predict(obs, action_masks=mask, deterministic=False)[0])
        row = {"arch": a.arch, "arm": a.arm, "attacker_seed": seed, "defender": a.defender, "source": "eval-only", "groups": {}}
        for g in a.groups:
            row["groups"][g] = [{"net": s.name, "n": len(s.machines),
                                 "appris": _rate(evaluate_spec(learned, s, a.episodes, 60_000 + seed, a.max_steps, a.defender, obs=obs_mode))}
                                for s in sets[g]]
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{a.arch}/{a.arm} s{seed}] " + " | ".join(f"{g} {np.mean([r['appris'] for r in row['groups'][g]]):.0%}" for g in a.groups))


if __name__ == "__main__":
    main()
