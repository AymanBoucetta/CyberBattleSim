"""Rapport de la Phase 3 : tableau final, courbes d'apprentissage et comparaison avec les agents de référence.

    uv run python -m efm.report_train [--in results/train_*.jsonl ...] [--out results]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from efm.evaluate import EpisodeResult, ci95, summarize
from efm.report import _fmt, load as load_baselines

ALGOS = ["maskable-ppo", "ppo", "dqn"]
DEFS = ["none", "D0", "M1", "M2", "M3", "D1"]
COLORS = {"maskable-ppo": "#2a6fdb", "ppo": "#d9822b", "dqn": "#7a7a7a"}
_PALETTE = ["#1f9d55", "#c2185b", "#8e44ad", "#16a085", "#b8860b", "#34495e", "#e91e63", "#00acc1", "#6d4c41", "#9e9d24"]


def algos_in(rows: list) -> list:
    """Algorithmes présents (base d'abord, puis les variantes de la phase 5 par ordre alphabétique)."""
    names = {r["algo"] for r in rows}
    return sorted(names, key=lambda a: (ALGOS.index(a) if a in ALGOS else len(ALGOS), a))


def color(a: str, rows: list) -> str:
    if a in COLORS:
        return COLORS[a]
    extra = [x for x in algos_in(rows) if x not in COLORS]
    return _PALETTE[extra.index(a) % len(_PALETTE)]


def load(paths: list) -> list:
    seen, rows = set(), []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["algo"], r["preset"], r["defender"], r["seed"], r["timesteps"])
            if key not in seen:  # fusion de plusieurs machines : les doublons sont ignorés
                seen.add(key)
                rows.append(r)
    return rows


def _episodes(r: dict, ckpt: int) -> list:
    return [EpisodeResult(**e) for e in r["curve"][ckpt]["episodes"]]


def final_groups(rows: list) -> dict:
    """Clé : (réseau, défenseur, algorithme, budget en pas). Deux budgets différents ne sont JAMAIS mélangés."""
    g: dict = defaultdict(dict)
    for r in rows:
        g[(r["preset"], r["defender"], r["algo"], r["timesteps"])][r["seed"]] = _episodes(r, -1)
    return g


def curve(rows: list, preset: str, defender: str, algo: str, budget: int):
    sel = [r for r in rows if (r["preset"], r["defender"], r["algo"], r["timesteps"]) == (preset, defender, algo, budget)]
    if not sel:
        return None
    xs = [c["timesteps"] for c in sel[0]["curve"]]
    per_seed = np.array([[np.mean([e["outcome"] == "success" for e in c["episodes"]]) for c in r["curve"]] for r in sel])
    m = per_seed.mean(0)
    h = np.array([ci95(list(per_seed[:, i])) or 0.0 for i in range(per_seed.shape[1])])
    return xs, m, h


def table(rows: list, baselines: dict) -> str:
    g = final_groups(rows)
    out = ["Fin de l'entraînement, évaluation stochastique, %d épisodes par graine. Moyenne entre graines avec IC95 (Student). Un tableau par budget : les budgets ne sont jamais mélangés." % rows[0]["eval_episodes"], ""]
    for preset, budget in sorted({(k[0], k[3]) for k in g}):
        out += [f"### {preset} : budget de {budget} pas", "", "| Défenseur | Algorithme | Succès | Pas jusqu'au but | Retour (hors bonus) | Machines réinstallées | Graines | Durée d'un run |", "|---|---|---|---|---|---|---|---|"]
        for d in DEFS:
            for a in algos_in(rows):
                if (preset, d, a, budget) not in g:
                    continue
                s = summarize(g[(preset, d, a, budget)])
                secs = np.mean([r["seconds"] for r in rows if (r["preset"], r["defender"], r["algo"], r["timesteps"]) == (preset, d, a, budget)])
                steps = _fmt(s["steps_to_goal"], nd=0) + f" ({s['seeds_with_success']})" if s["seeds_with_success"] else "–"
                out.append(f"| {d} | {a} | {_fmt(s['success_rate'], pct=True)} | {steps} | {_fmt(s['return'], nd=0)} | {_fmt(s['reimages'])} | {s['n_seeds']} | {secs / 60:.1f} min |")
        out.append("")
        out += ["#### Pour comparer : agents de référence du dépôt (chain-4, budget : 20 épisodes d'entraînement)", "", "| Défenseur | Agent | Succès | Pas jusqu'au but | Machines réinstallées |", "|---|---|---|---|---|"]
        for d in DEFS:
            for a in ["cred-lookup", "tabular-q", "dql"]:
                if (preset, d, a) in baselines:
                    s = summarize(baselines[(preset, d, a)])
                    steps = _fmt(s["steps_to_goal"], nd=0) + f" ({s['seeds_with_success']})" if s["seeds_with_success"] else "–"
                    out.append(f"| {d} | {a} | {_fmt(s['success_rate'], pct=True)} | {steps} | {_fmt(s['reimages'])} |")
        out.append("")
    return "\n".join(out)


def figure(rows: list, out: Path, preset: str = "chain-4", budget: int = 100_000) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    defs = [d for d in DEFS if any(r["preset"] == preset and r["defender"] == d and r["timesteps"] == budget for r in rows)] or DEFS
    fig, axes = plt.subplots(1, len(defs), figsize=(3.6 * len(defs), 4), sharey=True, dpi=150, squeeze=False)
    axes = axes[0]
    for ax, d in zip(axes, defs):
        for a in algos_in(rows):
            c = curve(rows, preset, d, a, budget)
            if c is None:
                continue
            xs, m, h = c
            ax.plot(xs, 100 * m, marker="o", color=color(a, rows), label=a, lw=2)
            ax.fill_between(xs, 100 * np.clip(m - h, 0, 1), 100 * np.clip(m + h, 0, 1), color=color(a, rows), alpha=0.15)
        ax.set_title("Sans défenseur" if d == "none" else f"Défenseur {d}")
        ax.set_xlabel("Pas d'entraînement")
        ax.set_ylim(-3, 103)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Taux de succès (%)")
    handles, labels = {}, []
    for ax in axes:
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            if l_ not in handles:
                handles[l_] = h_
                labels.append(l_)
    fig.legend([handles[l_] for l_ in labels], labels, frameon=False, loc="lower center", ncol=min(len(labels), 5))
    fig.suptitle(f"{preset} : courbes d'apprentissage, budget {budget} pas (moyenne entre graines, 5 ou 10 selon la variante ; bande = IC95)")
    fig.tight_layout(rect=(0, 0.06 * (1 + (len(labels) - 1) // 5), 1, 1))
    fig.savefig(out / f"train_curves_{budget}.png")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", nargs="+", default=sorted(str(f) for f in Path("results").glob("train_*.jsonl")))
    p.add_argument("--baselines", default="results/baselines.jsonl")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    rows = load(a.inp)
    out = Path(a.out)
    base = load_baselines(Path(a.baselines)) if Path(a.baselines).exists() else {}
    (out / "train.md").write_text(table(rows, base))
    budgets = sorted({r["timesteps"] for r in rows})
    for b in budgets:
        figure(rows, out, budget=b)
    print(f"{len(rows)} entraînements, budgets {budgets} -> {out / 'train.md'} et {out}/train_curves_<budget>.png")


if __name__ == "__main__":
    main()
