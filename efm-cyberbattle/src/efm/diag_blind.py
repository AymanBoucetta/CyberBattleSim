"""Phase 6d (diagnostic, environ 15 min) : le défenseur appris a-t-il besoin de ses scans ?

Constat de la phase 6c : même avec une détection réduite à 0,05, le défenseur appris battait l'attaquant. Hypothèse :
il a appris à réimager les nœuds par anticipation, sans attendre une détection (la phase 6a montrait déjà 26 à 33
réimages de nœuds sains par épisode sur 3 graines). Test : pour chaque graine, on fait jouer le défenseur appris de la
phase 6a et le défenseur scripté (scan puis réimage sur alerte) avec des probabilités de détection de 0 à 0,5, contre
l'attaquant le plus fort de la phase 6b (fixe_s{s}_a3). Si le défenseur appris garde sa force à détection 0, il est
« aveugle » ; le scripté, lui, ne peut rien faire sans détection.

    uv run python -m efm.diag_blind --seeds 5 --workers 5     # -> results/diag_blind_<machine>.jsonl et results/diag_blind.md
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

MODELS = Path("results/models")
PROBS = (0.0, 0.05, 0.25, 0.5)
EPISODES = 20


def _init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import logging

    import torch

    torch.set_num_threads(1)
    logging.disable(logging.WARNING)


def _job(seed: int, episodes: int) -> dict:
    from sb3_contrib import MaskablePPO

    from efm.blue import DefenderEnv, load_attacker, make_scan_reimage_policy
    from efm.run_blue import evaluate

    att = MODELS / f"fixe_s{seed}_a3.zip"
    blue = MODELS / f"blue_vs_hpM1_s{seed}.zip"
    for p in (att, blue):
        if not p.exists():
            raise FileNotFoundError(f"{p} manque : il faut les modèles des phases 6a et 6b")
    model = MaskablePPO.load(str(blue), device="cpu")
    learned = lambda o, m: int(model.predict(o, action_masks=m, deterministic=False)[0])  # noqa: E731
    out = {"seed": seed, "episodes": episodes, "results": []}
    for p in PROBS:
        env = DefenderEnv(load_attacker(str(att), seed=50_000 + seed), "chain-4", max_steps=1000, detect_prob=p)
        scripted = make_scan_reimage_policy(env.core.actions, seed)
        for name, pol in (("appris", learned), ("scripte", scripted)):
            r = evaluate(env, pol, seed, episodes)
            out["results"].append({"defender": name, "detect_prob": p, **r})
    return out


def run(a) -> None:
    out = Path(f"results/diag_blind_{a.machine}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["seed"] for l in out.read_text().splitlines()} if out.exists() else set()
    seeds = [s for s in range(a.seeds) if s not in done]
    print(f"{a.seeds} graines, {len(done)} faites, {len(seeds)} à lancer -> {out}", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as pool, out.open("a") as f:
        for fut in as_completed([pool.submit(_job, s, a.episodes) for s in seeds]):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"graine {r['seed']} faite", flush=True)
    print(f"terminé en {(time.perf_counter() - t0) / 60:.1f} min")
    report(a)


def report(a) -> None:
    rows = [json.loads(l) for p in sorted(Path("results").glob("diag_blind_*.jsonl")) for l in p.read_text().splitlines() if l]
    n_ep = rows[0].get("episodes", EPISODES) if rows else EPISODES
    lines = [f"Diagnostic 6d, {len(rows)} graines, attaquant fixe_s*_a3, {n_ep} épisodes par cas. Moyenne entre graines.", "",
             "| Défenseur | Détection | L'attaquant gagne | Réimages | dont nœuds sains | Disponibilité |",
             "|---|---|---|---|---|---|"]
    for name in ("appris", "scripte"):
        for p in PROBS:
            rs = [x for r in rows for x in r["results"] if x["defender"] == name and x["detect_prob"] == p]
            if rs:
                lines.append(f"| {name} | {p:g} | {np.mean([x['attacker_win'] for x in rs]):.0%} | "
                             f"{np.mean([x['reimages'] for x in rs]):.0f} | {np.mean([x['false_positives'] for x in rs]):.0f} | "
                             f"{np.mean([x['availability'] for x in rs]):.0%} |")
    Path("results/diag_blind.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--episodes", type=int, default=EPISODES)
    p.add_argument("--machine", default="ayman")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    report(a) if a.report else run(a)


if __name__ == "__main__":
    main()
