"""Phase 4 : calibration de l'échelle de défenseurs.

On balaie une grille (probabilité, capacité de scan, fréquence) avec l'attaquant scripté `cred-lookup`
(le plus fort de nos références, qui ne dépend pas d'un entraînement) et on mesure son taux de succès.
But : choisir des niveaux D0 < D1 < D2 < D3 dont la force est GRADUÉE (succès de cred-lookup ~100 %, ~75 %, ~50 %, ~20 %).

    uv run python -m efm.calibrate --seeds 3 --workers 2
    uv run python -m efm.calibrate --report
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from efm.defenders import param_name
from efm.evaluate import ci95

PROBS = [0.3, 0.5, 0.7]
CAPS = [1, 2, 3]
FREQS = [5, 3, 2]


def _job(cfg: dict) -> dict:
    from efm.baselines import run_repo_baseline
    t = time.time()
    eps = run_repo_baseline(cfg["agent"], "chain-4", cfg["defender"], cfg["seed"], 0, cfg["episodes"], 1000)
    return dict(cfg, wins=sum(e.success for e in eps), n=len(eps), steps=[e.steps for e in eps if e.success],
                reimages=float(np.mean([e.reimages for e in eps])), seconds=round(time.time() - t, 1))


def _key(c: dict):
    return (c["agent"], c["defender"], c["seed"], c["episodes"])


def run(a) -> None:
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {_key(json.loads(l)) for l in out.read_text().splitlines() if l.strip()}
    jobs = [dict(agent=a.agent, defender=param_name(p, c, f), seed=s, episodes=a.episodes)
            for s in range(a.seeds) for p, c, f in itertools.product(PROBS, CAPS, FREQS)]
    todo = [j for j in jobs if _key(j) not in done]
    print(f"{len(jobs)} tâches, {len(todo)} à lancer ({a.workers} processus)", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool, out.open("a") as f:
        for i, r in enumerate(pool.imap_unordered(_job, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {r['defender']:9s} seed={r['seed']} succès {r['wins']}/{r['n']} ({r['seconds']}s)", flush=True)
    print(f"terminé en {(time.time() - t0) / 60:.1f} min -> {out}")


def report(path: str) -> str:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    by: dict = {}
    for r in rows:
        by.setdefault(r["defender"], []).append(r)
    lines = ["| Défenseur | prob. | capacité | fréquence | Succès cred-lookup | Pas jusqu'au but | Réinstallations / épisode | Graines |", "|---|---|---|---|---|---|---|---|"]
    table = []
    for d, rs in by.items():
        rate = [r["wins"] / r["n"] for r in rs]
        steps = [x for r in rs for x in r["steps"]]
        p, c, f = d[1:].replace("c", " ").replace("f", " ").split()
        ci = ci95(rate)
        table.append((float(np.mean(rate)), d, p, c, f, ci, steps, float(np.mean([r["reimages"] for r in rs])), len(rs)))
    for rate, d, p, c, f, ci, steps, rei, n in sorted(table, reverse=True):
        lines.append(f"| {d} | {p} | {c} | {f} | {rate:.0%}" + (f" ± {ci:.0%}" if ci is not None else "") +
                     f" | {np.mean(steps):.0f}" if steps else f"| {d} | {p} | {c} | {f} | {rate:.0%} | –")
        lines[-1] += f" | {rei:.1f} | {n} |" if steps else f" | {rei:.1f} | {n} |"
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="cred-lookup")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results/calibration.jsonl")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        text = report(a.out)
        Path(a.out).with_suffix(".md").write_text(text + "\n")
        print(text)
    else:
        run(a)
