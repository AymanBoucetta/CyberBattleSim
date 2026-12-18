"""Phase 6a : le défenseur appris apprend-il, et fait-il mieux qu'un défenseur scripté au même budget ?

Pour chaque graine s :
  1. attaquant figé : MaskablePPO réglé (+hp) entraîné contre M1 (100 000 pas), sauvegardé dans results/models/ ;
  2. défenseur : MaskablePPO (scan + réimage) entraîné contre CET attaquant figé, évalué à chaque point de contrôle ;
  3. références dans la même interface et contre le même attaquant : rien, aléatoire, scripté « scan + réimage ».
Évaluation : 20 épisodes de 1 000 pas, graines 10 000 + s (jamais celles de l'entraînement).

    uv run python -m efm.run_blue --seeds 5 --timesteps 500000 --workers 4      # reprenable
    uv run python -m efm.run_blue --report                                       # -> results/blue.md
    uv run python -m efm.run_blue --cooldown 16 ...      # règle d'attente entre réimages (audit, section 9) ; fichiers « blue_k16 »
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

OUT = "results/blue{tag}_{machine}.jsonl"
MODELS = Path("results/models")
EVAL_EPISODES = 20


def _init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import logging

    import torch

    torch.set_num_threads(1)
    logging.disable(logging.WARNING)


def tag(cooldown: int) -> str:
    """Suffixe des fichiers : les résultats et modèles des règles d'origine (attente 0) ne se mélangent jamais aux autres."""
    return f"_k{cooldown}" if cooldown else ""


def attacker_path(seed: int) -> Path:
    return MODELS / f"attacker_hpM1_s{seed}.zip"


def _ensure_attacker(seed: int, timesteps: int) -> dict:
    """Entraîne et sauvegarde l'attaquant figé s'il n'existe pas encore (reprise)."""
    from efm.train import run_training

    path = attacker_path(seed)
    if path.exists():
        return {}
    res = run_training("maskable-ppo+hp", "chain-4", "M1", seed, timesteps, eval_episodes=EVAL_EPISODES, checkpoints=1,
                       save_path=str(path))
    wins = [e["outcome"] == "success" for e in res["curve"][-1]["episodes"]]
    return {"attacker_vs_M1": float(np.mean(wins))}


def evaluate(env, policy, seed: int, episodes: int = EVAL_EPISODES) -> dict:
    wins, rets, av, rim, fp, steps = [], [], [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=10_000 + seed * 100 + ep)
        done, ret, a = False, 0.0, []
        while not done:
            obs, _, te, tr, info = env.step(policy(obs, env.action_masks()))
            ret += info["raw_reward"]
            a.append(info["availability"])
            done = te or tr
        wins.append(info["attacker_won"]); rets.append(ret); av.append(float(np.mean(a)))
        rim.append(info["reimages"]); fp.append(info["fp"]); steps.append(env.core.t)
    return {"attacker_win": float(np.mean(wins)), "return": float(np.mean(rets)), "availability": float(np.mean(av)),
            "reimages": float(np.mean(rim)), "false_positives": float(np.mean(fp)), "steps": float(np.mean(steps))}


def _job(cfg: dict) -> dict:
    from sb3_contrib import MaskablePPO

    from efm.blue import DefenderEnv, load_attacker, make_random_policy, make_scan_reimage_policy, noop_policy
    from efm.seeding import seed_everything

    t0 = time.perf_counter()
    seed = cfg["seed"]
    extra = _ensure_attacker(seed, cfg["attacker_timesteps"])
    seed_everything(seed)
    k = cfg["cooldown"]
    train_env = DefenderEnv(load_attacker(str(attacker_path(seed)), seed=seed), "chain-4", max_steps=1000, reimage_cooldown=k)
    eval_env = DefenderEnv(load_attacker(str(attacker_path(seed)), seed=10_000 + seed), "chain-4", max_steps=1000,
                           reimage_cooldown=k)
    acts = eval_env.core.actions
    baselines = {name: evaluate(eval_env, pol, seed) for name, pol in
                 [("rien", noop_policy), ("aleatoire", make_random_policy(seed)), ("scripte", make_scan_reimage_policy(acts, seed, eval_env.core.per_node))]}
    model = MaskablePPO("MlpPolicy", train_env, seed=seed, verbose=0, n_steps=2048, batch_size=256, ent_coef=0.01)
    curve, done, chunk = [], 0, cfg["timesteps"] // cfg["checkpoints"]
    while done < cfg["timesteps"]:
        model.learn(total_timesteps=chunk, reset_num_timesteps=False)
        done += chunk
        pol = lambda o, m: int(model.predict(o, action_masks=m, deterministic=False)[0])  # noqa: E731
        curve.append({"timesteps": done, **evaluate(eval_env, pol, seed)})
    MODELS.mkdir(parents=True, exist_ok=True)
    model.save(str(MODELS / f"blue{tag(k)}_vs_hpM1_s{seed}.zip"))
    return {**cfg, **extra, "baselines": baselines, "curve": curve, "seconds": round(time.perf_counter() - t0, 1)}


def run(a) -> None:
    out = Path(OUT.format(tag=tag(a.cooldown), machine=a.machine))
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["seed"] for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    jobs = [dict(seed=s, timesteps=a.timesteps, checkpoints=a.checkpoints, attacker_timesteps=a.attacker_timesteps,
                 cooldown=a.cooldown)
            for s in range(a.seeds) if s not in done]
    print(f"{a.seeds} graines, {len(done)} déjà faites, {len(jobs)} à lancer ({a.workers} processus) -> {out}", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as pool, out.open("a") as f:
        for fut in as_completed([pool.submit(_job, j) for j in jobs]):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            last = r["curve"][-1]
            print(f"graine {r['seed']} : attaquant gagne {last['attacker_win']:.0%} contre le défenseur appris "
                  f"(scripté : {r['baselines']['scripte']['attacker_win']:.0%}), retour {last['return']:.0f} "
                  f"(scripté {r['baselines']['scripte']['return']:.0f}) ({r['seconds']:.0f}s)", flush=True)
    print(f"terminé en {(time.perf_counter() - t0) / 60:.1f} min -> {out}")


def report(a) -> None:
    from scipy import stats

    from efm.evaluate import ci95

    import re

    pattern = re.compile(rf"blue{tag(a.cooldown)}_(?!k\d+_).+\.jsonl")  # attente 0 : exclut les fichiers blue_k16_...
    files = [p for p in sorted(Path("results").glob("blue*.jsonl")) if pattern.fullmatch(p.name)]
    rows = [json.loads(l) for p in files for l in p.read_text().splitlines() if l]
    if not rows:
        raise SystemExit("aucun résultat dans results/blue_*.jsonl")
    keys = ["attacker_win", "return", "availability", "reimages", "false_positives"]
    fmt = lambda v, k: f"{v:.0%}" if k in ("attacker_win", "availability") else f"{v:.1f}"  # noqa: E731

    def line(name, dicts):
        cells = []
        for k in keys:
            vals = [d[k] for d in dicts]
            h = ci95(vals)
            cells.append(fmt(np.mean(vals), k) + (f" ± {fmt(h, k)}" if h is not None else ""))
        return f"| {name} | " + " | ".join(cells) + " |"

    lines = [f"Défenseur appris contre attaquant figé (réglé contre M1), chain-4, attente entre réimages {a.cooldown}, {len(rows)} graines, "
             f"{EVAL_EPISODES} épisodes d'évaluation par graine. Moyenne ± IC95 entre graines.", "",
             "| Défenseur | Victoires attaquant | Retour défenseur | Disponibilité | Réimages | Faux positifs |",
             "|---|---|---|---|---|---|"]
    for b in ("rien", "aleatoire", "scripte"):
        lines.append(line(b, [r["baselines"][b] for r in rows]))
    for i in range(len(rows[0]["curve"])):
        lines.append(line(f"appris, {rows[0]['curve'][i]['timesteps']} pas", [r["curve"][i] for r in rows]))
    learned = [r["curve"][-1]["return"] for r in rows]
    scripted = [r["baselines"]["scripte"]["return"] for r in rows]
    if len(rows) > 1:
        t = stats.ttest_rel(learned, scripted)
        lines += ["", f"Appris (fin) contre scripté, même graine et même attaquant : écart de retour moyen "
                      f"{np.mean(np.array(learned) - np.array(scripted)):.0f}, test t apparié p = {t.pvalue:.3g}."]
    Path(f"results/blue{tag(a.cooldown)}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--timesteps", type=int, default=500_000)
    p.add_argument("--checkpoints", type=int, default=5)
    p.add_argument("--attacker-timesteps", dest="attacker_timesteps", type=int, default=100_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--machine", default="ayman")
    p.add_argument("--cooldown", type=int, default=0, help="attente imposée entre deux réimages d'un même nœud (0 = règles d'origine)")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    report(a) if a.report else run(a)


if __name__ == "__main__":
    main()
