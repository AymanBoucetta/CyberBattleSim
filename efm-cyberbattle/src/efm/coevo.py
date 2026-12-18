"""Phase 6b : co-entraînement attaquant / défenseur, et question de recherche.

Question : un attaquant co-entraîné contre un défenseur qui apprend généralise-t-il mieux à des défenseurs JAMAIS VUS
qu'un attaquant qui a reçu le même budget d'entraînement contre un défenseur fixe ?

Point de départ (phase 6a, par graine s) : attaquant a0 = results/models/attacker_hpM1_s{s}.zip (réglé contre M1) et
défenseur d0 = results/models/blue_vs_hpM1_s{s}.zip (appris contre a0). Trois bras, même budget d'attaquant :
  - coevo   : CYCLES cycles « attaquant STEPS pas contre le défenseur appris, puis défenseur STEPS pas contre l'attaquant ».
              Chacun garde ses poids d'un cycle à l'autre. L'adversaire est tiré à chaque épisode dans les versions
              passées : 80 % la plus récente, 20 % une plus ancienne (pour limiter l'oubli).
  - fixe    : témoin 1, l'attaquant continue CYCLES x STEPS pas contre M1 (même budget, défenseur fixe).
  - aleatoire : témoin 2, l'attaquant continue contre un défenseur scripté dont les paramètres sont tirés au hasard à
              chaque épisode (probabilité 0,3 ou 0,7 ; capacité 1 à 3 ; fréquence 5, 3 ou 2).
Défenseurs de test, jamais vus à l'entraînement d'aucun bras : M2, M3, P0.4c2f2, P0.6c3f4 (probabilités 0,4 à 0,6,
absentes du tirage du témoin 2). M1 est aussi mesuré (vu par les bras coevo et fixe au départ).
Hypothèses écrites avant les résultats : H1 coevo > fixe et H2 coevo > aleatoire, en succès moyen de l'attaquant sur les
défenseurs de test (tests t appariés par graine, même attaquant de départ).

    uv run python -m efm.coevo --seeds 5 --workers 6       # 15 tâches (3 bras x 5 graines), reprenable
    uv run python -m efm.coevo --report                     # -> results/coevo.md
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, List

import numpy as np

from cyberbattle._env.defender import DefenderAgent

OUT = "results/coevo_{machine}.jsonl"
MODELS = Path("results/models")
ARMS = ("coevo", "fixe", "aleatoire")
TEST_DEFENDERS = ("M1", "M2", "M3", "P0.4c2f2", "P0.6c3f4")
HELD_OUT = ("M2", "M3", "P0.4c2f2", "P0.6c3f4")
RANDOM_GRID = dict(probability=(0.3, 0.7), scan_capacity=(1, 2, 3), scan_frequency=(5, 3, 2))
RECENT = 0.8  # probabilité de tirer l'adversaire le plus récent (choix non mesuré, conception initiale)
EVAL_EPISODES = 20
MATRIX_EPISODES = 10


def _init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import logging

    import torch

    torch.set_num_threads(1)
    logging.disable(logging.WARNING)


# --- adversaires -------------------------------------------------------------------------------------------------
def _sb3_policy(model) -> Callable:
    return lambda obs, mask: int(model.predict(obs, action_masks=mask, deterministic=False)[0])


class PoolDefender(DefenderAgent):
    """Défenseur appris tiré au début de chaque épisode dans un ensemble de versions (80 % la plus récente)."""

    def __init__(self, policies: List[Callable], seed: int, reimage_cooldown: int = 0):
        from efm.blue import PolicyDefender

        self.members = [PolicyDefender(p, seed=seed + i, reimage_cooldown=reimage_cooldown) for i, p in enumerate(policies)]
        self.rng = np.random.default_rng(seed)
        self.current = self.members[-1]

    def step(self, environment, actions, t: int):
        if t == 1:
            k = len(self.members) - 1
            if k > 0 and self.rng.random() > RECENT:
                k = int(self.rng.integers(0, k))
            self.current = self.members[k]
        self.current.step(environment, actions, t)

    def pop_reimage_events(self) -> int:
        return sum(m.pop_reimage_events() for m in self.members)


class PoolAttacker:
    """Attaquant appris tiré au début de chaque épisode (appelé par DefenderEnv.reset via new_episode)."""

    def __init__(self, policies: List[Callable], seed: int):
        self.policies, self.rng, self.current = policies, np.random.default_rng(seed), policies[-1]

    def new_episode(self) -> None:
        k = len(self.policies) - 1
        if k > 0 and self.rng.random() > RECENT:
            k = int(self.rng.integers(0, k))
        self.current = self.policies[k]

    def __call__(self, obs, mask) -> int:
        return self.current(obs, mask)


def random_scripted_defender(seed: int) -> DefenderAgent:
    """Témoin 2 : défenseur scripté dont les paramètres changent à chaque épisode."""
    from efm.defenders import InstrumentedScanAndReimage

    class _Random(InstrumentedScanAndReimage):
        def __init__(self):
            super().__init__(0.3, 1, 5)
            self.rng = np.random.default_rng(seed)

        def step(self, environment, actions, t):
            if t == 1:
                self.probability = float(self.rng.choice(RANDOM_GRID["probability"]))
                self.scan_capacity = int(self.rng.choice(RANDOM_GRID["scan_capacity"]))
                self.scan_frequency = int(self.rng.choice(RANDOM_GRID["scan_frequency"]))
            super().step(environment, actions, t)

    return _Random()


# --- évaluation --------------------------------------------------------------------------------------------------
def attack_eval(policy: Callable, defender: DefenderAgent, episodes: int, seed: int) -> dict:
    """Taux de succès de l'attaquant contre un défenseur donné (évaluation stochastique, comme partout)."""
    from efm.envs import make_env
    from efm.evaluate import classify
    from efm.seeding import seed_everything

    seed_everything(seed)
    env = make_env("chain-4", defender=defender, max_steps=1000)
    wins, steps = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, n, r, te = False, 0, 0.0, False
        while not done:
            obs, r, te, tr, _ = env.step(policy(obs, env.action_masks()))
            n += 1
            done = te or tr
        wins.append(classify(te, float(r)) == "success")
        steps.append(n)
    return {"success": float(np.mean(wins)), "steps": float(np.mean(steps))}


def eval_on_tests(policy: Callable, seed: int, episodes: int = EVAL_EPISODES) -> dict:
    from efm.defenders import make_defender

    return {d: attack_eval(policy, make_defender(d), episodes, 20_000 + seed * 1000 + 100 * i)["success"]
            for i, d in enumerate(TEST_DEFENDERS)}


# --- les trois bras ----------------------------------------------------------------------------------------------
def _job(cfg: dict) -> dict:
    from sb3_contrib import MaskablePPO

    from efm.blue import DefenderEnv
    from efm.envs import make_env
    from efm.seeding import seed_everything

    t0 = time.perf_counter()
    seed, arm, steps, cycles = cfg["seed"], cfg["arm"], cfg["steps"], cfg["cycles"]
    seed_everything(seed)
    a_path, d_path = MODELS / f"attacker_hpM1_s{seed}.zip", MODELS / f"blue_vs_hpM1_s{seed}.zip"
    for p in (a_path, d_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} manque : lancer d'abord la phase 6a (scripts/phase6a.sh)")
    attackers = [str(a_path)]
    defenders = [str(d_path)]
    evals = [{"cycle": 0, **eval_on_tests(_sb3_policy(MaskablePPO.load(str(a_path), device="cpu")), seed, cfg["eval_episodes"])}]
    attacker = None
    for c in range(1, cycles + 1):
        # 1) l'attaquant s'entraîne
        if arm == "coevo":
            pols = [_sb3_policy(MaskablePPO.load(p, device="cpu")) for p in defenders]
            env = make_env("chain-4", defender=PoolDefender(pols, seed=1000 * seed + c), max_steps=1000)
        elif arm == "fixe":
            from efm.defenders import make_defender

            env = make_env("chain-4", defender=make_defender("M1"), max_steps=1000)
        else:
            env = make_env("chain-4", defender=random_scripted_defender(1000 * seed + c), max_steps=1000)
        attacker = MaskablePPO.load(attackers[-1], env=env, device="cpu")
        attacker.set_random_seed(1000 * seed + c)
        attacker.learn(total_timesteps=steps, reset_num_timesteps=False)
        path = MODELS / f"{arm}_s{seed}_a{c}.zip"
        attacker.save(str(path))
        attackers.append(str(path))
        evals.append({"cycle": c, **eval_on_tests(_sb3_policy(attacker), seed, cfg["eval_episodes"])})
        # 2) le défenseur s'entraîne (bras coevo seulement)
        if arm == "coevo":
            pols = [_sb3_policy(MaskablePPO.load(p, device="cpu")) for p in attackers]
            denv = DefenderEnv(PoolAttacker(pols, seed=2000 * seed + c), "chain-4", max_steps=1000)
            blue = MaskablePPO.load(defenders[-1], env=denv, device="cpu")
            blue.set_random_seed(2000 * seed + c)
            blue.learn(total_timesteps=steps, reset_num_timesteps=False)
            dpath = MODELS / f"coevo_s{seed}_d{c}.zip"
            blue.save(str(dpath))
            defenders.append(str(dpath))
    out = {**cfg, "evals": evals, "seconds": round(time.perf_counter() - t0, 1)}
    if arm == "coevo":  # matrice croisée : attaquant du cycle i contre défenseur du cycle j
        from efm.blue import PolicyDefender

        a_pols = [_sb3_policy(MaskablePPO.load(p, device="cpu")) for p in attackers]
        d_pols = [_sb3_policy(MaskablePPO.load(p, device="cpu")) for p in defenders]
        out["matrix"] = [[attack_eval(ap, PolicyDefender(dp, seed=seed), cfg["matrix_episodes"], 30_000 + seed * 1000 + 50 * j)["success"]
                          for j, dp in enumerate(d_pols)] for ap in a_pols]
        out["seconds"] = round(time.perf_counter() - t0, 1)
    return out


def run(a) -> None:
    out = Path(OUT.format(machine=a.machine))
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["arm"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    jobs = [dict(arm=arm, seed=s, steps=a.steps, cycles=a.cycles, eval_episodes=a.eval_episodes,
                 matrix_episodes=a.matrix_episodes) for s in range(a.seeds) for arm in ARMS
            if (arm, s) not in done]
    print(f"{len(ARMS)} bras x {a.seeds} graines : {len(done)} faits, {len(jobs)} à lancer ({a.workers} processus) -> {out}",
          flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as pool, out.open("a") as f:
        for fut in as_completed([pool.submit(_job, j) for j in jobs]):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            last = r["evals"][-1]
            held = np.mean([last[d] for d in HELD_OUT])
            print(f"{r['arm']:9s} graine {r['seed']} : succès sur les défenseurs de test {held:.0%} "
                  f"(départ {np.mean([r['evals'][0][d] for d in HELD_OUT]):.0%}) ({r['seconds'] / 60:.0f} min)", flush=True)
    print(f"terminé en {(time.perf_counter() - t0) / 60:.1f} min -> {out}")


def report(a) -> None:
    from scipy import stats

    rows = [json.loads(l) for p in sorted(Path("results").glob("coevo_*.jsonl")) for l in p.read_text().splitlines() if l]
    if not rows:
        raise SystemExit("aucun résultat dans results/coevo_*.jsonl")
    by = {(r["arm"], r["seed"]): r for r in rows}
    seeds = sorted({s for (_, s) in by if all((arm, s) in by for arm in ARMS)})
    held = lambda e: float(np.mean([e[d] for d in HELD_OUT]))  # noqa: E731
    lines = [f"Co-entraînement (phase 6b), chain-4, {len(seeds)} graines complètes. Succès de l'attaquant (moyenne entre graines).",
             "", "| Bras | " + " | ".join(TEST_DEFENDERS) + " | Moyenne test (M2, M3, P0.4c2f2, P0.6c3f4) |",
             "|---|" + "---|" * (len(TEST_DEFENDERS) + 1)]
    start = [by[("fixe", s)]["evals"][0] for s in seeds]
    lines.append("| départ (a0) | " + " | ".join(f"{np.mean([e[d] for e in start]):.0%}" for d in TEST_DEFENDERS)
                 + f" | {np.mean([held(e) for e in start]):.0%} |")
    final = {arm: [by[(arm, s)]["evals"][-1] for s in seeds] for arm in ARMS}
    for arm in ARMS:
        lines.append(f"| {arm} | " + " | ".join(f"{np.mean([e[d] for e in final[arm]]):.0%}" for d in TEST_DEFENDERS)
                     + f" | {np.mean([held(e) for e in final[arm]]):.0%} |")
    lines.append("")
    if len(seeds) > 1:
        c = np.array([held(e) for e in final["coevo"]])
        for name, other in (("H1 coevo contre fixe", "fixe"), ("H2 coevo contre aléatoire", "aleatoire")):
            o = np.array([held(e) for e in final[other]])
            lines.append(f"- {name} : écart moyen {np.mean(c - o):+.1%}, test t apparié p = {stats.ttest_rel(c, o).pvalue:.3g}")
    mats = [by[("coevo", s)]["matrix"] for s in seeds if "matrix" in by[("coevo", s)]]
    if mats:
        m = np.mean(np.array(mats), axis=0)
        lines += ["", "Matrice croisée du bras coevo (succès de l'attaquant du cycle i contre le défenseur du cycle j) :", "",
                  "| | " + " | ".join(f"d{j}" for j in range(m.shape[1])) + " |", "|---|" + "---|" * m.shape[1]]
        lines += [f"| a{i} | " + " | ".join(f"{v:.0%}" for v in m[i]) + " |" for i in range(m.shape[0])]
    Path("results/coevo.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--eval-episodes", dest="eval_episodes", type=int, default=EVAL_EPISODES)
    p.add_argument("--matrix-episodes", dest="matrix_episodes", type=int, default=MATRIX_EPISODES)
    p.add_argument("--machine", default="ayman")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    report(a) if a.report else run(a)


if __name__ == "__main__":
    main()
