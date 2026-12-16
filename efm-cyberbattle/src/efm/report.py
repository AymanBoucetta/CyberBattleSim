"""Tableau de référence (markdown) et figure à partir de results/baselines.jsonl.

    uv run python -m efm.report [--in results/baselines.jsonl] [--out results]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from efm.evaluate import EpisodeResult, summarize

AGENT_ORDER = ["random-valid", "repo-random", "cred-lookup", "tabular-q", "dql"]
DEF_ORDER = ["none", "D0", "D1"]


def load(path: Path) -> dict:
    groups: dict = defaultdict(lambda: defaultdict(list))
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        groups[(r["preset"], r["defender"], r["agent"])][r["seed"]] = [EpisodeResult(**e) for e in r["episodes"]]
    return groups


def _fmt(m: dict, pct: bool = False, nd: int = 1) -> str:
    if m["mean"] is None:
        return "–"
    if pct:  # un taux reste dans [0, 100] : l'intervalle est borné à l'affichage
        v = 100 * m["mean"]
        if m["ci95"] is None:
            return f"{v:.0f} %"
        lo, hi = max(0.0, v - 100 * m["ci95"]), min(100.0, v + 100 * m["ci95"])
        return f"{v:.0f} % [{lo:.0f}–{hi:.0f}]"
    ci = "" if m["ci95"] is None else f" ± {m['ci95']:.{nd}f}"
    return f"{m['mean']:.{nd}f}{ci}"


def table(groups: dict) -> str:
    lines = ["Moyenne entre graines avec IC95 (loi de Student ; pour les taux, intervalle [bas–haut] borné à 0–100 %). « Pas jusqu'au but » : seulement les graines avec au moins un succès (n entre parenthèses).", ""]
    for preset in sorted({k[0] for k in groups}):
        lines += [f"### {preset}", "", "| Défenseur | Agent | Succès | Évincé | Pas jusqu'au but | Retour (hors bonus) | Machines réinstallées | Graines |", "|---|---|---|---|---|---|---|---|"]
        for d in DEF_ORDER:
            for ag in AGENT_ORDER:
                if (preset, d, ag) not in groups:
                    continue
                s = summarize(groups[(preset, d, ag)])
                steps = _fmt(s["steps_to_goal"], nd=0) + (f" ({s['seeds_with_success']})" if s["steps_to_goal"]["mean"] is not None else "")
                lines.append(f"| {d} | {ag} | {_fmt(s['success_rate'], pct=True, nd=0)} | {_fmt(s['evicted_rate'], pct=True, nd=0)} | {steps} | {_fmt(s['return'], nd=0)} | {_fmt(s['reimages'])} | {s['n_seeds']} |")
        lines.append("")
    return "\n".join(lines)


def figure(groups: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    presets = sorted({k[0] for k in groups})
    fig, axes = plt.subplots(1, len(presets), figsize=(5.5 * len(presets), 3.8), squeeze=False)
    for ax, preset in zip(axes[0], presets):
        agents = [a for a in AGENT_ORDER if any((preset, d, a) in groups for d in DEF_ORDER)]
        width = 0.8 / max(len(agents), 1)
        for i, ag in enumerate(agents):
            xs, ys, errs = [], [], []
            for j, d in enumerate(DEF_ORDER):
                if (preset, d, ag) in groups:
                    s = summarize(groups[(preset, d, ag)])["success_rate"]
                    xs.append(j + i * width - 0.4 + width / 2)
                    ys.append(100 * s["mean"])
                    errs.append(100 * (s["ci95"] or 0))
            ax.bar(xs, ys, width * 0.92, yerr=errs, capsize=2, label=ag)
        ax.set_xticks(range(len(DEF_ORDER)), DEF_ORDER)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Taux de succès (%)")
        ax.set_xlabel("Défenseur")
        ax.set_title(preset)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=160)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default="results/baselines.jsonl")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    groups = load(Path(a.inp))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = table(groups)
    (out / "baselines.md").write_text(md + "\n")
    figure(groups, out / "baselines_success.png")
    print(md)


if __name__ == "__main__":
    main()
