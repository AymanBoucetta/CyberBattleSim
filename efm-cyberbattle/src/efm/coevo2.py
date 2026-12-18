"""Phase 6b bis : co-entraînement dans le jeu corrigé (attente de 16 pas entre réimages, voir check_game.py).

Différences avec la phase 6b, et pourquoi :
  - règle corrigée : le défenseur appris ne peut plus tenir le nœud d'entrée éteint (faille de 6a à 6c) ;
  - départ : le meilleur attaquant à ce jour, 6c_long_s{s}_a3 (700 000 pas contre M1), et le défenseur appris honnête
    de la phase 6a bis, blue_k16_vs_hpM1_s{s} ;
  - deux bras seulement : « aléatoire » a été écarté, la phase 6b a montré qu'il dégrade l'attaquant ;
  - nouvelle évaluation : les défenseurs appris HONNÊTES des deux autres graines (jamais vus par l'attaquant).
Bras, même budget d'attaquant (CYCLES x STEPS) :
  - coevo : attaquant contre le défenseur appris, puis défenseur contre l'attaquant, à tour de rôle ;
  - fixe  : l'attaquant continue contre M1 (témoin : même budget, défenseur fixe).
Hypothèses écrites avant les résultats :
  H5 : coevo > fixe contre les défenseurs appris jamais vus ;
  H6 : coevo n'est pas pire que fixe de plus de 10 points sur les défenseurs scriptés de test.

    uv run python -m efm.coevo2 --seeds 5 --workers 8
    uv run python -m efm.coevo2 --report        # -> results/coevo2.md
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from efm.coevo import HELD_OUT, TEST_DEFENDERS, PoolAttacker, PoolDefender, _sb3_policy, attack_eval, eval_on_tests

COOLDOWN = 16
OUT = "results/coevo2_{machine}.jsonl"
MODELS = Path("results/models")
ARMS = ("coevo", "fixe")


def start_attacker(seed: int) -> Path:
    return MODELS / f"6c_long_s{seed}_a3.zip"


def start_defender(seed: int) -> Path:
    return MODELS / f"blue_k{COOLDOWN}_vs_hpM1_s{seed}.zip"


def unseen_learned(seed: int, n_seeds: int) -> list:
    """Graines des défenseurs appris utilisés comme test : jamais celle de l'attaquant évalué."""
    return [(seed + k) % n_seeds for k in (1, 2)]


def eval_learned(policy, seed: int, n_seeds: int, episodes: int) -> dict:
    from sb3_contrib import MaskablePPO

    from efm.blue import PolicyDefender

    out = {}
    for other in unseen_learned(seed, n_seeds):
        model = MaskablePPO.load(str(start_defender(other)), device="cpu")
        d = PolicyDefender(_sb3_policy(model), seed=60_000 + other, reimage_cooldown=COOLDOWN)
        out[f"appris_s{other}"] = attack_eval(policy, d, episodes, 60_000 + 1000 * seed + 100 * other)["success"]
    return out


def _evaluate(policy, cfg: dict) -> dict:
    return {**eval_on_tests(policy, cfg["seed"], cfg["eval_episodes"]),
            **eval_learned(policy, cfg["seed"], cfg["n_seeds"], cfg["eval_episodes"])}


def _job(cfg: dict) -> dict:
    from sb3_contrib import MaskablePPO

    from efm.blue import DefenderEnv, PolicyDefender
    from efm.defenders import make_defender
    from efm.envs import make_env
    from efm.seeding import seed_everything

    t0 = time.perf_counter()
    seed, arm, steps, cycles = cfg["seed"], cfg["arm"], cfg["steps"], cfg["cycles"]
    seed_everything(seed)
    needed = [start_attacker(seed), start_defender(seed)] + [start_defender(o) for o in unseen_learned(seed, cfg["n_seeds"])]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise FileNotFoundError(f"modèles manquants (phases 6a bis et 6c) : {missing}")
    attackers, defenders = [str(start_attacker(seed))], [str(start_defender(seed))]
    evals = [{"cycle": 0, **_evaluate(_sb3_policy(MaskablePPO.load(attackers[0], device="cpu")), cfg)}]
    for c in range(1, cycles + 1):
        if arm == "coevo":
            pols = [_sb3_policy(MaskablePPO.load(p, device="cpu")) for p in defenders]
            defender = PoolDefender(pols, seed=1000 * seed + c, reimage_cooldown=COOLDOWN)
        else:
            defender = make_defender("M1")
        attacker = MaskablePPO.load(attackers[-1], env=make_env("chain-4", defender=defender, max_steps=1000), device="cpu")
        attacker.set_random_seed(1000 * seed + c)
        attacker.learn(total_timesteps=steps, reset_num_timesteps=False)
        path = MODELS / f"6bbis_{arm}_s{seed}_a{c}.zip"
        attacker.save(str(path))
        attackers.append(str(path))
        evals.append({"cycle": c, **_evaluate(_sb3_policy(attacker), cfg)})
        if arm == "coevo":
            pols = [_sb3_policy(MaskablePPO.load(p, device="cpu")) for p in attackers]
            denv = DefenderEnv(PoolAttacker(pols, seed=2000 * seed + c), "chain-4", max_steps=1000, reimage_cooldown=COOLDOWN)
            blue = MaskablePPO.load(defenders[-1], env=denv, device="cpu")
            blue.set_random_seed(2000 * seed + c)
            blue.learn(total_timesteps=steps, reset_num_timesteps=False)
            dpath = MODELS / f"6bbis_coevo_s{seed}_d{c}.zip"
            blue.save(str(dpath))
            defenders.append(str(dpath))
    out = {**cfg, "evals": evals}
    if arm == "coevo":  # matrice croisée : attaquant du cycle i contre défenseur du cycle j
        a_pols = [_sb3_policy(MaskablePPO.load(p, device="cpu")) for p in attackers]
        d_pols = [_sb3_policy(MaskablePPO.load(p, device="cpu")) for p in defenders]
        out["matrix"] = [[attack_eval(ap, PolicyDefender(dp, seed=seed, reimage_cooldown=COOLDOWN), cfg["matrix_episodes"],
                                      70_000 + 1000 * seed + 50 * j)["success"] for j, dp in enumerate(d_pols)]
                         for ap in a_pols]
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out


def _init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import logging

    import torch

    torch.set_num_threads(1)
    logging.disable(logging.WARNING)


def scripted(e: dict) -> float:
    return float(np.mean([e[d] for d in HELD_OUT]))


def learned(e: dict) -> float:
    return float(np.mean([v for k, v in e.items() if k.startswith("appris_")]))


def run(a) -> None:
    out = Path(OUT.format(machine=a.machine))
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["arm"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    jobs = [dict(arm=arm, seed=s, steps=a.steps, cycles=a.cycles, eval_episodes=a.eval_episodes,
                 matrix_episodes=a.matrix_episodes, n_seeds=a.seeds)
            for s in range(a.seeds) for arm in ARMS if (arm, s) not in done]
    print(f"{len(ARMS)} bras x {a.seeds} graines : {len(done)} faits, {len(jobs)} à lancer ({a.workers} processus) -> {out}",
          flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as pool, out.open("a") as f:
        for fut in as_completed([pool.submit(_job, j) for j in jobs]):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            first, last = r["evals"][0], r["evals"][-1]
            print(f"{r['arm']:5s} graine {r['seed']} : scriptés de test {scripted(first):.0%} -> {scripted(last):.0%}, "
                  f"défenseurs appris jamais vus {learned(first):.0%} -> {learned(last):.0%} ({r['seconds'] / 60:.0f} min)",
                  flush=True)
    print(f"terminé en {(time.perf_counter() - t0) / 60:.1f} min -> {out}")


def report(a) -> None:
    from scipy import stats

    rows = [json.loads(l) for p in sorted(Path("results").glob("coevo2_*.jsonl")) for l in p.read_text().splitlines() if l]
    if not rows:
        raise SystemExit("aucun résultat dans results/coevo2_*.jsonl")
    by = {(r["arm"], r["seed"]): r for r in rows}
    seeds = sorted({s for (_, s) in by if all((arm, s) in by for arm in ARMS)})
    head = "| Attaquant | " + " | ".join(TEST_DEFENDERS) + " | Scriptés de test | Défenseurs appris jamais vus |"
    lines = [f"Phase 6b bis (attente de {COOLDOWN} pas entre réimages), chain-4, {len(seeds)} graines complètes. "
             "Succès de l'attaquant, moyenne entre graines.", "", head, "|---|" + "---|" * (len(TEST_DEFENDERS) + 2)]

    def row(name, es):
        cells = [f"{np.mean([e[d] for e in es]):.0%}" for d in TEST_DEFENDERS]
        return f"| {name} | " + " | ".join(cells) + f" | {np.mean([scripted(e) for e in es]):.0%} | {np.mean([learned(e) for e in es]):.0%} |"

    lines.append(row("départ (6c long, 700 000 pas contre M1)", [by[("fixe", s)]["evals"][0] for s in seeds]))
    for arm in ARMS:
        lines.append(row(arm, [by[(arm, s)]["evals"][-1] for s in seeds]))
    if len(seeds) > 1:
        C = [by[("coevo", s)]["evals"][-1] for s in seeds]
        F = [by[("fixe", s)]["evals"][-1] for s in seeds]
        for name, f, rule in (("H5, défenseurs appris jamais vus", learned, "coevo > fixe"),
                              ("H6, scriptés de test", scripted, "écart > -10 points")):
            c, o = np.array([f(x) for x in C]), np.array([f(x) for x in F])
            lines.append(f"- {name} ({rule}) : écart moyen {np.mean(c - o):+.1%}, test t apparié p = {stats.ttest_rel(c, o).pvalue:.3g}")
    mats = [by[("coevo", s)]["matrix"] for s in seeds if "matrix" in by[("coevo", s)]]
    if mats:
        m = np.mean(np.array(mats), axis=0)
        lines += ["", "Matrice croisée du bras coevo (succès de l'attaquant du cycle i contre le défenseur du cycle j) :", "",
                  "| | " + " | ".join(f"d{j}" for j in range(m.shape[1])) + " |", "|---|" + "---|" * m.shape[1]]
        lines += [f"| a{i} | " + " | ".join(f"{v:.0%}" for v in m[i]) + " |" for i in range(m.shape[0])]
    Path("results/coevo2.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eval-episodes", dest="eval_episodes", type=int, default=20)
    p.add_argument("--matrix-episodes", dest="matrix_episodes", type=int, default=10)
    p.add_argument("--machine", default="ayman")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    report(a) if a.report else run(a)


if __name__ == "__main__":
    main()
