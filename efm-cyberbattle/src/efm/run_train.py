"""Lance les entraînements de la Phase 3 (parallèle, reprenable, découpable entre machines).

    uv run python -m efm.run_train --workers 4
    uv run python -m efm.run_train --shard 1/2 --machine ayman      # la moitié des tâches, sur ta machine
    uv run python -m efm.run_train --shard 2/2 --machine exauce     # l'autre moitié, sur une autre machine

Reprise : relancer la même commande ignore les combinaisons déjà présentes dans le fichier de sortie.
Fusion : `cat results/train_*.jsonl > results/train.jsonl` ; les doublons éventuels sont ignorés par le rapport.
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
    from efm.train import run_training

    t0 = time.perf_counter()
    res = run_training(cfg["algo"], cfg["preset"], cfg["defender"], cfg["seed"], cfg["timesteps"], cfg["eval_episodes"], cfg["checkpoints"])
    return {**cfg, "seconds": round(time.perf_counter() - t0, 1), **res}


def _key(c: dict) -> tuple:
    return (c["algo"], c["preset"], c["defender"], c["seed"], c["timesteps"])


def parse_shard(text: str) -> tuple:
    i, n = (int(x) for x in text.split("/"))
    if not (1 <= i <= n):
        raise ValueError("--shard attend i/n avec 1 <= i <= n, par exemple 1/2")
    return i, n


def select_shard(jobs: list, i: int, n: int) -> list:
    """Découpe déterministe : la tâche k va au bloc (k mod n) ; deux machines ne reçoivent jamais la même tâche."""
    return [j for k, j in enumerate(jobs) if k % n == i - 1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algos", default="maskable-ppo,ppo,dqn")
    p.add_argument("--presets", default="chain-4")
    p.add_argument("--defenders", default="none,D0")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--timesteps", type=int, default=100_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--checkpoints", type=int, default=4)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--shard", default="1/1")
    p.add_argument("--machine", default="local", help="nom de la machine, enregistré dans chaque ligne de résultats")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    i, n = parse_shard(a.shard)
    out = Path(a.out or f"results/train_{a.machine}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in Path("results").glob("train*.jsonl"):  # tout ce qui existe déjà, quelle que soit la machine
        done |= {_key(json.loads(line)) for line in f.read_text().splitlines() if line.strip()}

    jobs = [dict(algo=al, preset=pr, defender=d, seed=s, timesteps=a.timesteps, eval_episodes=a.eval_episodes, checkpoints=a.checkpoints, machine=a.machine)
            for s, al, pr, d in itertools.product(range(a.seeds), a.algos.split(","), a.presets.split(","), a.defenders.split(","))]
    mine = select_shard(jobs, i, n)
    todo = [j for j in mine if _key(j) not in done]
    print(f"{len(jobs)} tâches au total, {len(mine)} pour ce bloc {a.shard}, {len(mine) - len(todo)} déjà faites, {len(todo)} à lancer ({a.workers} processus)", flush=True)

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"), initializer=_init_worker) as pool, out.open("a") as f:
        futures = {pool.submit(_job, j): j for j in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            j = futures[fut]
            try:
                res = fut.result()
            except Exception as exc:
                print(f"[ÉCHEC] {j['algo']} {j['preset']} {j['defender']} seed={j['seed']}: {exc!r}", flush=True)
                continue
            f.write(json.dumps(res) + "\n")
            f.flush()
            last = res["curve"][-1]["episodes"]
            wins = sum(e["outcome"] == "success" for e in last)
            print(f"[{k}/{len(todo)}] {res['algo']:13s} {res['preset']:9s} {res['defender']:4s} seed={res['seed']} succès final {wins}/{len(last)} ({res['seconds']}s)", flush=True)
    print(f"terminé en {(time.perf_counter() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
