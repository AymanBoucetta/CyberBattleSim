"""Phase 6c : co-entraînement ÉQUILIBRÉ (difficulté adaptative), contre entraînement long contre M1.

Leçon de la phase 6b : un attaquant face à un adversaire qu'il ne bat jamais n'a plus de signal de victoire et
désapprend. Ici, la probabilité de détection du défenseur appris s'ajuste pendant l'entraînement pour que l'attaquant
gagne entre TARGET_LOW et TARGET_HIGH de ses épisodes (contrôleur simple : +STEP si l'attaquant gagne trop, -STEP
s'il perd trop, sur les WINDOW derniers épisodes, borné entre P_MIN et P_MAX).

Point de départ (par graine s) : l'attaquant le plus fort de la phase 6b, results/models/fixe_s{s}_a3.zip (400 000 pas
contre M1, 55 % en moyenne sur les défenseurs de test), et le défenseur appris de la phase 6a, blue_vs_hpM1_s{s}.zip.
Deux bras, même budget d'attaquant (CYCLES x STEPS) :
  - long   : l'attaquant continue contre M1 (le meilleur bras de la phase 6b, prolongé) ;
  - adapt  : CYCLES cycles « attaquant contre le défenseur appris à difficulté adaptative, puis défenseur contre
             l'attaquant » ; adversaires tirés dans les versions passées (80 % la plus récente).
Évaluation de chaque attaquant :
  - défenseurs scriptés de test (M2, M3, P0.4c2f2, P0.6c3f4) et M1, comme en 6b ;
  - DÉFENSEURS APPRIS JAMAIS VUS : ceux de la phase 6a des deux graines suivantes, détection 0,5 (pleine force).
Hypothèses écrites avant les résultats : H3 adapt > long contre les défenseurs appris jamais vus ;
H4 adapt n'est pas pire que long sur les défenseurs scriptés de test (écart > -10 points).

    uv run python -m efm.coevo_adapt --seeds 5 --workers 8
    uv run python -m efm.coevo_adapt --report        # -> results/coevo_adapt.md
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gymnasium as gym
import numpy as np

from efm.coevo import HELD_OUT, TEST_DEFENDERS, PoolAttacker, PoolDefender, _sb3_policy, attack_eval, eval_on_tests

OUT = "results/coevo_adapt_{machine}.jsonl"
MODELS = Path("results/models")
ARMS = ("long", "adapt")
TARGET_LOW, TARGET_HIGH = 0.3, 0.7  # choix non mesurés
WINDOW, STEP, P_MIN, P_MAX = 20, 0.05, 0.05, 0.5
P_START = 0.25
LEARNED_TEST_EPISODES = 20


class Difficulty:
    """Probabilité de détection partagée, ajustée selon les victoires récentes de l'attaquant."""

    def __init__(self, p: float = P_START):
        self.p, self.wins, self.history = p, deque(maxlen=WINDOW), []

    def record(self, attacker_won: bool) -> None:
        self.wins.append(float(attacker_won))
        if len(self.wins) == WINDOW:
            rate = float(np.mean(self.wins))
            if rate > TARGET_HIGH:
                self.p = min(P_MAX, self.p + STEP)
                self.wins.clear()
            elif rate < TARGET_LOW:
                self.p = max(P_MIN, self.p - STEP)
                self.wins.clear()
        self.history.append(round(self.p, 3))


class AdaptiveAttackerEnv(gym.Wrapper):
    """Environnement de l'attaquant : en fin d'épisode, informe le contrôleur et règle la détection des défenseurs."""

    def __init__(self, env, ctrl: Difficulty, pool: PoolDefender):
        super().__init__(env)
        self.ctrl, self.pool = ctrl, pool
        self._apply()

    def _apply(self):
        for m in self.pool.members:
            m.detect_prob = self.ctrl.p
            if m.core is not None:
                m.core.detect_prob = self.ctrl.p

    def step(self, action):
        from efm.envs.factory import WIN_REWARD

        obs, r, te, tr, info = self.env.step(action)
        if te or tr:
            self.ctrl.record(bool(te and r >= WIN_REWARD))
            self._apply()
        return obs, r, te, tr, info

    def action_masks(self):
        return self.env.action_masks()


class AdaptiveDefenderEnv(gym.Wrapper):
    """Environnement du défenseur : même contrôleur, la détection suit la force de l'attaquant."""

    def __init__(self, env, ctrl: Difficulty):
        super().__init__(env)
        self.ctrl = ctrl
        env.core.detect_prob = ctrl.p

    def step(self, action):
        obs, r, te, tr, info = self.env.step(action)
        if te or tr:
            self.ctrl.record(info["attacker_won"])
            self.env.core.detect_prob = self.ctrl.p
        return obs, r, te, tr, info

    def action_masks(self):
        return self.env.action_masks()


def eval_learned_tests(policy, seed: int, n_seeds: int, episodes: int) -> dict:
    """Contre les défenseurs appris (phase 6a) de deux AUTRES graines, à pleine force (détection 0,5)."""
    from sb3_contrib import MaskablePPO

    from efm.blue import PolicyDefender

    out = {}
    for k in (1, 2):
        other = (seed + k) % n_seeds
        path = MODELS / f"blue_vs_hpM1_s{other}.zip"
        d = PolicyDefender(_sb3_policy(MaskablePPO.load(str(path), device="cpu")), seed=40_000 + other)
        out[f"appris_s{other}"] = attack_eval(policy, d, episodes, 40_000 + seed * 1000 + 100 * k)["success"]
    return out


def _evaluate(policy, cfg) -> dict:
    return {**eval_on_tests(policy, cfg["seed"], cfg["eval_episodes"]),
            **eval_learned_tests(policy, cfg["seed"], cfg["n_seeds"], cfg["eval_episodes"])}


def _job(cfg: dict) -> dict:
    from sb3_contrib import MaskablePPO

    from efm.blue import DefenderEnv
    from efm.defenders import make_defender
    from efm.envs import make_env
    from efm.seeding import seed_everything

    t0 = time.perf_counter()
    seed, arm, steps, cycles = cfg["seed"], cfg["arm"], cfg["steps"], cfg["cycles"]
    seed_everything(seed)
    a_path, d_path = MODELS / f"fixe_s{seed}_a3.zip", MODELS / f"blue_vs_hpM1_s{seed}.zip"
    for p in [a_path, d_path] + [MODELS / f"blue_vs_hpM1_s{(seed + k) % cfg['n_seeds']}.zip" for k in (1, 2)]:
        if not p.exists():
            raise FileNotFoundError(f"{p} manque : il faut les modèles des phases 6a et 6b")
    attackers, defenders = [str(a_path)], [str(d_path)]
    evals = [{"cycle": 0, **_evaluate(_sb3_policy(MaskablePPO.load(str(a_path), device="cpu")), cfg)}]
    ctrl = Difficulty()
    for c in range(1, cycles + 1):
        if arm == "adapt":
            pool = PoolDefender([_sb3_policy(MaskablePPO.load(p, device="cpu")) for p in defenders], seed=1000 * seed + c)
            env = AdaptiveAttackerEnv(make_env("chain-4", defender=pool, max_steps=1000), ctrl, pool)
        else:
            env = make_env("chain-4", defender=make_defender("M1"), max_steps=1000)
        attacker = MaskablePPO.load(attackers[-1], env=env, device="cpu")
        attacker.set_random_seed(1000 * seed + c)
        attacker.learn(total_timesteps=steps, reset_num_timesteps=False)
        path = MODELS / f"6c_{arm}_s{seed}_a{c}.zip"
        attacker.save(str(path))
        attackers.append(str(path))
        evals.append({"cycle": c, "detect_prob": ctrl.p if arm == "adapt" else None,
                      **_evaluate(_sb3_policy(attacker), cfg)})
        if arm == "adapt":
            pols = [_sb3_policy(MaskablePPO.load(p, device="cpu")) for p in attackers]
            denv = AdaptiveDefenderEnv(DefenderEnv(PoolAttacker(pols, seed=2000 * seed + c), "chain-4", max_steps=1000), ctrl)
            blue = MaskablePPO.load(defenders[-1], env=denv, device="cpu")
            blue.set_random_seed(2000 * seed + c)
            blue.learn(total_timesteps=steps, reset_num_timesteps=False)
            dpath = MODELS / f"6c_adapt_s{seed}_d{c}.zip"
            blue.save(str(dpath))
            defenders.append(str(dpath))
    hist = ctrl.history
    return {**cfg, "evals": evals, "detect_history": hist[:: max(1, len(hist) // 200)],
            "seconds": round(time.perf_counter() - t0, 1)}


def _init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import logging

    import torch

    torch.set_num_threads(1)
    logging.disable(logging.WARNING)


def learned_keys(e: dict) -> list:
    return [k for k in e if k.startswith("appris_")]


def run(a) -> None:
    out = Path(OUT.format(machine=a.machine))
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["arm"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    jobs = [dict(arm=arm, seed=s, steps=a.steps, cycles=a.cycles, eval_episodes=a.eval_episodes, n_seeds=a.seeds)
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
            sc = lambda e: np.mean([e[d] for d in HELD_OUT])  # noqa: E731
            lr = lambda e: np.mean([e[k] for k in learned_keys(e)])  # noqa: E731
            print(f"{r['arm']:5s} graine {r['seed']} : scriptés de test {sc(first):.0%} -> {sc(last):.0%}, "
                  f"défenseurs appris jamais vus {lr(first):.0%} -> {lr(last):.0%} ({r['seconds'] / 60:.0f} min)", flush=True)
    print(f"terminé en {(time.perf_counter() - t0) / 60:.1f} min -> {out}")


def report(a) -> None:
    from scipy import stats

    rows = [json.loads(l) for p in sorted(Path("results").glob("coevo_adapt_*.jsonl")) for l in p.read_text().splitlines() if l]
    if not rows:
        raise SystemExit("aucun résultat dans results/coevo_adapt_*.jsonl")
    by = {(r["arm"], r["seed"]): r for r in rows}
    seeds = sorted({s for (_, s) in by if all((arm, s) in by for arm in ARMS)})
    sc = lambda e: float(np.mean([e[d] for d in HELD_OUT]))  # noqa: E731
    lr = lambda e: float(np.mean([e[k] for k in learned_keys(e)]))  # noqa: E731
    lines = [f"Phase 6c, chain-4, {len(seeds)} graines complètes. Succès de l'attaquant (moyenne entre graines).", "",
             "| Attaquant | " + " | ".join(TEST_DEFENDERS) + " | Scriptés de test | Défenseurs appris jamais vus |",
             "|---|" + "---|" * (len(TEST_DEFENDERS) + 2)]
    rowfmt = lambda name, es: (f"| {name} | " + " | ".join(f"{np.mean([e[d] for e in es]):.0%}" for d in TEST_DEFENDERS)  # noqa: E731
                               + f" | {np.mean([sc(e) for e in es]):.0%} | {np.mean([lr(e) for e in es]):.0%} |")
    lines.append(rowfmt("départ (fixe 6b, 400 000 pas)", [by[("long", s)]["evals"][0] for s in seeds]))
    for arm in ARMS:
        lines.append(rowfmt(arm, [by[(arm, s)]["evals"][-1] for s in seeds]))
    if len(seeds) > 1:
        A = [by[("adapt", s)]["evals"][-1] for s in seeds]
        L = [by[("long", s)]["evals"][-1] for s in seeds]
        d3 = np.array([lr(x) for x in A]) - np.array([lr(x) for x in L])
        d4 = np.array([sc(x) for x in A]) - np.array([sc(x) for x in L])
        lines += ["", f"- H3 adapt contre long, défenseurs appris jamais vus : écart {d3.mean():+.1%}, "
                      f"test t apparié p = {stats.ttest_rel([lr(x) for x in A], [lr(x) for x in L]).pvalue:.3g}",
                  f"- H4 adapt contre long, scriptés de test : écart {d4.mean():+.1%} (seuil de non-infériorité -10 points), "
                  f"test t apparié p = {stats.ttest_rel([sc(x) for x in A], [sc(x) for x in L]).pvalue:.3g}"]
        ps = [by[("adapt", s)]["evals"][-1].get("detect_prob") for s in seeds]
        lines.append(f"- Détection du défenseur à la fin du co-entraînement adaptatif : {', '.join(f'{p:.2f}' for p in ps)}")
    Path("results/coevo_adapt.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eval-episodes", dest="eval_episodes", type=int, default=20)
    p.add_argument("--machine", default="ayman")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    report(a) if a.report else run(a)


if __name__ == "__main__":
    main()
