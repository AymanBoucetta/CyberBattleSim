"""Phase 5 : réglage des hyperparamètres de MaskablePPO par recherche aléatoire (graine fixe, reproductible).

Pourquoi une recherche aléatoire et pas Optuna : pas de dépendance de plus, et à ~24 essais parallèles un échantillonneur
bayésien n'apporte presque rien (Bergstra et Bengio, 2012). Si le budget augmente, Optuna s'y branche sans rien changer d'autre.

Protocole (pour ne pas gonfler les résultats) :
  - le réglage utilise des graines d'ENTRAÎNEMENT 100 et 101 et des épisodes d'évaluation de graines 10100/10101, donc
    jamais les graines 0 à 9 qui servent au test final ;
  - l'essai 0 est la configuration par défaut (phase 3) : c'est elle qu'on doit battre ;
  - le score d'un essai est le taux de succès moyen sur ces 2 graines (20 épisodes chacune), contre le défenseur visé.

    uv run python -m efm.tune --trials 24 --workers 4           # lance (reprenable)
    uv run python -m efm.tune --best                            # écrit results/tune_best.json et results/tune.md
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from efm.train import DEFAULT_HP

TUNE_SEEDS = (100, 101)
SPACE = {  # intervalles choisis par moi (à justifier dans le rapport) ; l'échelle log est indiquée
    "learning_rate": ("log", 1e-5, 1e-3),
    "ent_coef": ("log", 1e-4, 5e-2),
    "n_steps": ("choice", [512, 1024, 2048]),
    "batch_size": ("choice", [64, 128, 256, 512]),
    "gamma": ("uniform", 0.95, 0.999),
    "gae_lambda": ("uniform", 0.9, 0.99),
}
DEFAULT_FULL = {"learning_rate": 3e-4, "gamma": 0.99, "gae_lambda": 0.95, **DEFAULT_HP}  # valeurs par défaut de sb3 pour ce qui n'est pas fixé


def sample(trial: int, rng_seed: int = 12345) -> dict:
    """Essai 0 = défaut. Essai k : tirage reproductible (ne dépend que de k)."""
    if trial == 0:
        return dict(DEFAULT_FULL)
    rng = np.random.default_rng([rng_seed, trial])
    hp = {}
    for key, spec in SPACE.items():
        if spec[0] == "log":
            hp[key] = float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
        elif spec[0] == "uniform":
            hp[key] = float(rng.uniform(spec[1], spec[2]))
        else:
            hp[key] = int(rng.choice(spec[1]))
    return hp


def _init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)


def _job(cfg: dict) -> dict:
    from efm.train import run_training

    t0 = time.perf_counter()
    res = run_training("maskable-ppo", cfg["preset"], cfg["defender"], cfg["seed"], cfg["timesteps"], eval_episodes=20, checkpoints=1, hp=cfg["hp"])
    wins = [e["outcome"] == "success" for e in res["curve"][-1]["episodes"]]
    return {**cfg, "success": float(np.mean(wins)), "seconds": round(time.perf_counter() - t0, 1)}


def run(a) -> None:
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["trial"], r["seed"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    jobs = [dict(trial=k, seed=s, hp=sample(k), preset=a.preset, defender=a.defender, timesteps=a.timesteps)
            for k in range(a.trials) for s in TUNE_SEEDS if (k, s) not in done]
    print(f"{a.trials} essais x {len(TUNE_SEEDS)} graines : {len(jobs)} runs à lancer ({a.workers} processus)", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as pool, out.open("a") as f:
        futs = [pool.submit(_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{i}/{len(jobs)}] essai {r['trial']} graine {r['seed']} succès {r['success']:.0%} ({r['seconds']}s)", flush=True)
    print(f"terminé en {(time.perf_counter() - t0) / 60:.1f} min -> {out}")


def best(a) -> None:
    rows = [json.loads(l) for l in Path(a.out).read_text().splitlines() if l.strip()]
    by: dict = {}
    for r in rows:
        by.setdefault(r["trial"], []).append(r)
    complete = {k: v for k, v in by.items() if len(v) == len(TUNE_SEEDS)}
    if not complete:
        raise SystemExit("Aucun essai complet : rien à retenir.")
    score = {k: float(np.mean([r["success"] for r in v])) for k, v in complete.items()}
    ranked = sorted(score, key=lambda k: (-score[k], k))  # à égalité, l'essai de plus petit numéro (donc le défaut s'il est à égalité)
    top = ranked[0]
    lines = ["| Rang | Essai | Succès (validation) | learning_rate | ent_coef | n_steps | batch_size | gamma | gae_lambda |", "|---|---|---|---|---|---|---|---|---|"]
    for rank, k in enumerate(ranked, 1):
        h = complete[k][0]["hp"]
        tag = " (défaut)" if k == 0 else ""
        lines.append(f"| {rank} | {k}{tag} | {score[k]:.0%} | {h['learning_rate']:.2e} | {h['ent_coef']:.2e} | {h['n_steps']} | {h['batch_size']} | {h['gamma']:.4f} | {h['gae_lambda']:.3f} |")
    Path(a.out).with_suffix(".md").write_text("\n".join(lines) + "\n")
    Path(a.best_file).write_text(json.dumps({"trial": top, "validation_success": score[top], "default_validation_success": score.get(0),
                                              "hp": complete[top][0]["hp"]}, indent=2))
    print("\n".join(lines[:8]))
    print(f"retenu : essai {top} ({score[top]:.0%}) ; défaut : {score.get(0, float('nan')):.0%} -> {a.best_file}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=24)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--preset", default="chain-4")
    p.add_argument("--defender", default="M1")
    p.add_argument("--timesteps", type=int, default=100_000)
    p.add_argument("--out", default="results/tune.jsonl")
    p.add_argument("--best-file", dest="best_file", default="results/tune_best.json")
    p.add_argument("--best", action="store_true")
    a = p.parse_args()
    best(a) if a.best else run(a)


if __name__ == "__main__":
    main()
