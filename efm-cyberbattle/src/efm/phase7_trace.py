"""Phase 7e : POURQUOI l'attaquant échoue-t-il sous défense sur la chaîne bidirectionnelle ?

Constat (phase 7d) : sans défenseur il réussit (17/20), contre M1 les 3 modèles font 0 %. Ce script rejoue des épisodes en
enregistrant, pas à pas, le nombre de machines contrôlées. Pour la victoire il faut contrôler TOUTES les machines EN MÊME
TEMPS : on mesure donc le maximum atteint, la valeur finale et le nombre de réimages subis. Trois lectures possibles :
  - max = n-1 puis retombe : l'attaquant prend presque tout mais ne tient pas (le défenseur défait plus vite qu'il ne reprend) ;
  - max plafonne bas : il n'arrive pas à progresser (problème d'exploration / représentation) ;
  - max = n sans victoire : problème de mesure (à investiguer en premier).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from efm.defenders import make_defender
from efm.netspec import NetSpec, make_spec_env
from efm.seeding import seed_everything
from efm.solver import reachable_from_start


def owned_count(env) -> int:
    core = env.unwrapped
    return len(core._CyberBattleEnv__get__owned_nodes_indices())


def trace(policy, spec: NetSpec, defender: str, episodes: int, budget: int, seed: int) -> dict:
    seed_everything(seed)
    agent = make_defender(defender)
    env = make_spec_env(spec, defender=agent, max_steps=budget, own_atleast=len(reachable_from_start(spec)))
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    n = len(spec.machines)
    eps = []
    for _ in range(episodes):
        agent.pop_reimage_events()
        owned, done, steps, reward = [], False, 0, 0.0
        while not done:
            obs, reward, term, trunc, _ = env.step(policy(obs, env.action_masks(), rng))
            owned.append(owned_count(env))
            steps += 1
            done = term or trunc
        eps.append({"max_owned": max(owned), "final_owned": owned[-1], "steps": steps, "reimages": agent.pop_reimage_events(),
                    "won": bool(term and reward >= 5000.0), "steps_at_max": int(sum(o == max(owned) for o in owned))})
        obs, _ = env.reset()
    return {"net": spec.name, "n": n, "defender": defender, "budget": budget, "episodes": eps}


def summarize(t: dict) -> str:
    e, n = t["episodes"], t["n"]
    return (f"{t['net']:22s} n={n} {t['defender']} {t['budget']} pas | victoires {np.mean([x['won'] for x in e]):.0%} | "
            f"max contrôlé moy {np.mean([x['max_owned'] for x in e]):.1f}/{n} | atteint n-1 : {np.mean([x['max_owned'] >= n - 1 for x in e]):.0%} | "
            f"atteint n : {np.mean([x['max_owned'] >= n for x in e]):.0%} | final moy {np.mean([x['final_owned'] for x in e]):.1f} | "
            f"réimages moy {np.mean([x['reimages'] for x in e]):.0f}")


def main():
    from sb3_contrib import MaskablePPO

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--nets", nargs="+", default=["networks/cycle_anneau.yaml", "networks/cycle_bidirectionnel.yaml", "networks/cycle_maille.yaml"])
    ap.add_argument("--defender", default="M1")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--out", default="results/phase7_trace_ayman.jsonl")
    a = ap.parse_args()
    if not Path(a.model).exists():
        raise SystemExit(f"modèle introuvable : {a.model}")
    model = MaskablePPO.load(a.model)
    policy = lambda obs, mask, rng: int(model.predict(obs, action_masks=mask, deterministic=False)[0])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for p in a.nets:
        t = trace(policy, NetSpec.from_yaml(p), a.defender, a.episodes, a.budget, seed=50_000)
        t["model"] = Path(a.model).name
        print(t["model"], "|", summarize(t), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(t) + "\n")


if __name__ == "__main__":
    main()
