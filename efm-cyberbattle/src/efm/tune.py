"""Phase 5 : réglage des hyperparamètres de MaskablePPO.

Deux méthodes, même espace de recherche, mêmes graines de réglage, même format de résultats :
  - `--method random` (phase 5b, contre M1) : recherche aléatoire reproductible ;
  - `--method optuna` (phase 5e, contre M2) : échantillonneur TPE d'Optuna. Les premiers essais sont aléatoires, puis TPE
    propose des configurations proches des meilleures. Deux configurations sont essayées d'office : le défaut (phase 3)
    et la meilleure du réglage contre M1 (si results/tune_best.json existe). Avec --best, Optuna estime aussi
    l'importance de chaque hyperparamètre (PED-ANOVA). L'étude est stockée dans un journal : le réglage est reprenable.

Protocole (pour ne pas gonfler les résultats) :
  - le réglage utilise des graines d'ENTRAÎNEMENT 100 et 101 et des épisodes d'évaluation de graines 10100/10101, donc
    jamais les graines 0 à 9 qui servent au test final ;
  - l'essai 0 est la configuration par défaut (phase 3) : c'est elle qu'on doit battre ;
  - le score d'un essai est le taux de succès moyen sur ces 2 graines (20 épisodes chacune), contre le défenseur visé.

    uv run python -m efm.tune --trials 24 --workers 4                                  # aléatoire, contre M1
    uv run python -m efm.tune --best                                                   # -> results/tune_best.json
    uv run python -m efm.tune --method optuna --defender M2 --tag M2 --trials 24       # Optuna, contre M2 (reprenable)
    uv run python -m efm.tune --tag M2 --best                                          # -> results/tune_best_M2.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from efm.train import DEFAULT_HP

TUNE_SEEDS = (100, 101)
TPE_STARTUP = 8  # essais aléatoires avant que TPE prenne le relais (choix non mesuré)
SPACE = {  # intervalles choisis par moi (à justifier dans le rapport) ; l'échelle log est indiquée
    "learning_rate": ("log", 1e-5, 1e-3),
    "ent_coef": ("log", 1e-4, 5e-2),
    "n_steps": ("choice", [512, 1024, 2048]),
    "batch_size": ("choice", [64, 128, 256, 512]),
    "gamma": ("uniform", 0.95, 0.999),
    "gae_lambda": ("uniform", 0.9, 0.99),
}
DEFAULT_FULL = {"learning_rate": 3e-4, "gamma": 0.99, "gae_lambda": 0.95, **DEFAULT_HP}  # valeurs par défaut de sb3 pour ce qui n'est pas fixé


def sample(trial: int, rng_seed: int = 12345) -> dict:
    """Essai 0 = défaut. Essai k : tirage reproductible (ne dépend que de k)."""
    if trial == 0:
        return dict(DEFAULT_FULL)
    rng = np.random.default_rng([rng_seed, trial])
    hp = {}
    for key, spec in SPACE.items():
        if spec[0] == "log":
            hp[key] = float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
        elif spec[0] == "uniform":
            hp[key] = float(rng.uniform(spec[1], spec[2]))
        else:
            hp[key] = int(rng.choice(spec[1]))
    return hp


def _init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)


def _job(cfg: dict) -> dict:
    from efm.train import run_training

    t0 = time.perf_counter()
    res = run_training("maskable-ppo", cfg["preset"], cfg["defender"], cfg["seed"], cfg["timesteps"], eval_episodes=20, checkpoints=1, hp=cfg["hp"])
    wins = [e["outcome"] == "success" for e in res["curve"][-1]["episodes"]]
    return {**cfg, "success": float(np.mean(wins)), "seconds": round(time.perf_counter() - t0, 1)}


def run(a) -> None:
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["trial"], r["seed"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    jobs = [dict(trial=k, seed=s, hp=sample(k), preset=a.preset, defender=a.defender, timesteps=a.timesteps)
            for k in range(a.trials) for s in TUNE_SEEDS if (k, s) not in done]
    print(f"{a.trials} essais x {len(TUNE_SEEDS)} graines : {len(jobs)} runs à lancer ({a.workers} processus)", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as pool, out.open("a") as f:
        futs = [pool.submit(_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{i}/{len(jobs)}] essai {r['trial']} graine {r['seed']} succès {r['success']:.0%} ({r['seconds']}s)", flush=True)
    print(f"terminé en {(time.perf_counter() - t0) / 60:.1f} min -> {out}")


def suggest(trial) -> dict:
    """Même espace que SPACE, exprimé pour Optuna."""
    hp = {}
    for key, spec in SPACE.items():
        if spec[0] == "log":
            hp[key] = trial.suggest_float(key, spec[1], spec[2], log=True)
        elif spec[0] == "uniform":
            hp[key] = trial.suggest_float(key, spec[1], spec[2])
        else:
            hp[key] = trial.suggest_categorical(key, spec[1])
    return hp


def _storage(log_path: str):
    import optuna
    from optuna.storages.journal import JournalFileBackend

    return optuna.storages.JournalStorage(JournalFileBackend(log_path))


def _optuna_worker(cfg: dict) -> None:
    """Un processus : prend des essais dans l'étude partagée jusqu'à ce qu'il y ait `trials` essais terminés."""
    _init()
    import optuna
    from optuna.trial import TrialState

    import warnings

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    study = optuna.load_study(study_name=cfg["study"], storage=_storage(cfg["log"]),
                              sampler=optuna.samplers.TPESampler(seed=12345 + cfg["worker"], n_startup_trials=TPE_STARTUP,
                                                                 multivariate=True, constant_liar=True))

    def objective(trial) -> float:
        hp = suggest(trial)
        scores = []
        for s in TUNE_SEEDS:
            r = _job(dict(trial=trial.number, seed=s, hp=hp, preset=cfg["preset"], defender=cfg["defender"],
                          timesteps=cfg["timesteps"], method="optuna"))
            with open(cfg["out"], "a") as f:  # petites lignes en mode ajout : sûres entre processus
                f.write(json.dumps(r) + "\n")
            print(f"essai {trial.number} graine {s} succès {r['success']:.0%} ({r['seconds']}s)", flush=True)
            scores.append(r["success"])
        return float(np.mean(scores))

    # Un essai à la fois : on recompte avant chaque essai (terminés + en cours) pour ne pas dépasser le nombre demandé.
    while len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.RUNNING))) < cfg["trials"]:
        study.optimize(objective, n_trials=1)


def run_optuna(a) -> None:
    import optuna
    from optuna.trial import TrialState

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = str(out.with_suffix(".optuna.log"))
    study_name = f"maskable-ppo-{a.preset}-{a.defender}-{a.timesteps}"
    study = optuna.create_study(study_name=study_name, storage=_storage(log), direction="maximize", load_if_exists=True)
    # Un essai interrompu (PC éteint) reste « en cours » dans le journal : on le marque échoué pour qu'il soit refait.
    for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study._storage.set_trial_state_values(t._trial_id, state=TrialState.FAIL)
    if not study.trials:
        study.enqueue_trial(dict(DEFAULT_FULL))  # témoin : la configuration par défaut
        if Path(a.seed_file).exists():  # la meilleure configuration du réglage précédent (contre M1)
            study.enqueue_trial(json.loads(Path(a.seed_file).read_text())["hp"])
    done = len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))
    print(f"Optuna ({study_name}) : {done}/{a.trials} essais terminés, {a.workers} processus, "
          f"{len(TUNE_SEEDS)} graines par essai -> {out}", flush=True)
    t0 = time.perf_counter()
    cfg = dict(study=study_name, log=log, out=str(out), trials=a.trials, preset=a.preset, defender=a.defender, timesteps=a.timesteps)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for fut in [pool.submit(_optuna_worker, {**cfg, "worker": w}) for w in range(a.workers)]:
            fut.result()
    print(f"terminé en {(time.perf_counter() - t0) / 60:.1f} min -> {out}")


def importances(out: Path) -> list:
    """Importance de chaque hyperparamètre (PED-ANOVA d'Optuna, sans dépendance de plus), si le réglage a été fait avec Optuna."""
    log = out.with_suffix(".optuna.log")
    if not log.exists():
        return []
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = _storage(str(log))
    study = optuna.load_study(study_name=optuna.get_all_study_names(storage)[0], storage=storage)
    try:
        imp = optuna.importance.get_param_importances(study, evaluator=optuna.importance.PedAnovaImportanceEvaluator())
    except (RuntimeError, ValueError, ImportError) as e:  # par exemple si tous les essais ont le même score
        return [f"Importance des hyperparamètres : non calculable ({e})."]
    lines = ["", "Importance des hyperparamètres (PED-ANOVA, Optuna) :", "", "| Hyperparamètre | Importance |", "|---|---|"]
    lines += [f"| {k} | {v:.2f} |" for k, v in imp.items()]
    return lines


def best(a) -> None:
    rows = [json.loads(l) for l in Path(a.out).read_text().splitlines() if l.strip()]
    by: dict = {}
    for r in rows:
        by.setdefault(r["trial"], []).append(r)
    complete = {k: v for k, v in by.items() if len(v) == len(TUNE_SEEDS)}
    if not complete:
        raise SystemExit("Aucun essai complet : rien à retenir.")
    score = {k: float(np.mean([r["success"] for r in v])) for k, v in complete.items()}
    ranked = sorted(score, key=lambda k: (-score[k], k))  # à égalité, l'essai de plus petit numéro (donc le défaut s'il est à égalité)
    top = ranked[0]
    lines = ["| Rang | Essai | Succès (validation) | learning_rate | ent_coef | n_steps | batch_size | gamma | gae_lambda |", "|---|---|---|---|---|---|---|---|---|"]
    for rank, k in enumerate(ranked, 1):
        h = complete[k][0]["hp"]
        tag = " (défaut)" if k == 0 else ""
        lines.append(f"| {rank} | {k}{tag} | {score[k]:.0%} | {h['learning_rate']:.2e} | {h['ent_coef']:.2e} | {h['n_steps']} | {h['batch_size']} | {h['gamma']:.4f} | {h['gae_lambda']:.3f} |")
    imp = importances(Path(a.out))
    Path(a.out).with_suffix(".md").write_text("\n".join(lines + imp) + "\n")
    Path(a.best_file).write_text(json.dumps({"trial": top, "validation_success": score[top], "default_validation_success": score.get(0),
                                              "hp": complete[top][0]["hp"]}, indent=2))
    print("\n".join(lines[:8] + imp))
    print(f"retenu : essai {top} ({score[top]:.0%}) ; défaut : {score.get(0, float('nan')):.0%} -> {a.best_file}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=24)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--preset", default="chain-4")
    p.add_argument("--defender", default="M1")
    p.add_argument("--timesteps", type=int, default=100_000)
    p.add_argument("--method", choices=("random", "optuna"), default="random")
    p.add_argument("--tag", default=None, help="étiquette : results/tune_<tag>.jsonl et results/tune_best_<tag>.json (variante '+hp=<tag>')")
    p.add_argument("--seed-file", dest="seed_file", default="results/tune_best.json",
                   help="Optuna : configuration à essayer d'office en plus du défaut")
    p.add_argument("--out", default=None)
    p.add_argument("--best-file", dest="best_file", default=None)
    p.add_argument("--best", action="store_true")
    a = p.parse_args()
    suffix = f"_{a.tag}" if a.tag else ""
    a.out = a.out or f"results/tune{suffix}.jsonl"
    a.best_file = a.best_file or f"results/tune_best{suffix}.json"
    if a.best:
        best(a)
    else:
        run_optuna(a) if a.method == "optuna" else run(a)


if __name__ == "__main__":
    main()
