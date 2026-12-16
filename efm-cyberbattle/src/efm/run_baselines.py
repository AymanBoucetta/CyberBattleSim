"""Lance les baselines (parallèle, reprenable) et écrit une ligne JSON par (agent, réseau, défenseur, graine).

    uv run python -m efm.run_baselines --workers 3                       # benchmark complet par défaut
    uv run python -m efm.run_baselines --seeds 2 --presets chain-4 --defenders none,D0 --agents cred-lookup,tabular-q   # essai

Reprise : relancer la même commande ignore les combinaisons déjà présentes dans le fichier de sortie.
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)


def _job(cfg: dict) -> dict:
    from efm.baselines import run_repo_baseline

    t0 = time.perf_counter()
    eps = run_repo_baseline(cfg["agent"], cfg["preset"], cfg["defender"], cfg["seed"], cfg["train_episodes"], cfg["eval_episodes"], cfg["iterations"])
    return {**cfg, "seconds": round(time.perf_counter() - t0, 1), "episodes": [e.to_dict() for e in eps]}


def _key(c: dict) -> tuple:
    return (c["agent"], c["preset"], c["defender"], c["seed"], c["train_episodes"], c["eval_episodes"], c["iterations"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agents", default="random-valid,repo-random,cred-lookup,tabular-q,dql")
    p.add_argument("--presets", default="chain-4,toyctf-small")
    p.add_argument("--defenders", default="none,D0,D1")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--train-episodes", type=int, default=20)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", default="results/baselines.jsonl")
    a = p.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {_key(json.loads(line)) for line in out.read_text().splitlines() if line.strip()}

    jobs = [dict(agent=ag, preset=pr, defender=d, seed=s, train_episodes=a.train_episodes, eval_episodes=a.eval_episodes, iterations=a.iterations)
            for ag, pr, d, s in itertools.product(a.agents.split(","), a.presets.split(","), a.defenders.split(","), range(a.seeds))]
    todo = [j for j in jobs if _key(j) not in done]
    print(f"{len(jobs)} combinaisons, {len(jobs) - len(todo)} déjà faites, {len(todo)} à lancer ({a.workers} processus)", flush=True)

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"), initializer=_init_worker) as pool, out.open("a") as f:
        futures = {pool.submit(_job, j): j for j in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            j = futures[fut]
            try:
                res = fut.result()
            except Exception as exc:  # une combinaison qui échoue ne doit pas perdre les autres
                print(f"[ÉCHEC] {j['agent']} {j['preset']} {j['defender']} seed={j['seed']}: {exc!r}", flush=True)
                continue
            f.write(json.dumps(res) + "\n")
            f.flush()
            wins = sum(e["outcome"] == "success" for e in res["episodes"])
            print(f"[{i}/{len(todo)}] {res['agent']:12s} {res['preset']:13s} {res['defender']:4s} seed={res['seed']} succès {wins}/{len(res['episodes'])} ({res['seconds']}s)", flush=True)
    print(f"terminé en {(time.perf_counter() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
