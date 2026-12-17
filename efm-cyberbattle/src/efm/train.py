"""Entraînement d'un attaquant (Phase 3) : MaskablePPO, PPO sans masque, DQN. Même budget, mêmes graines, même évaluation.

Protocole (identique pour tous les algorithmes, pour que la comparaison soit honnête) :
  - budget en PAS d'environnement (`timesteps`), pas en épisodes ;
  - hyperparamètres par défaut raisonnables, NON réglés : aucun algorithme n'est avantagé par du réglage ;
  - évaluation à `checkpoints` points du budget (courbe d'apprentissage) avec le cadre commun `efm.evaluate` ;
  - à l'évaluation, seul MaskablePPO reçoit le masque d'actions valides (c'est précisément ce qu'on mesure) ;
  - évaluation stochastique (voir `_policy` : l'évaluation déterministe sous-estime gravement ces algorithmes).
"""

from __future__ import annotations

import io
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

from efm.defenders import make_defender
from efm.envs import make_env
from efm.evaluate import EpisodeResult, evaluate_flat_policy
from efm.seeding import seed_everything

ALGOS = ("maskable-ppo", "ppo", "dqn")

# --- Phase 5 : innovations de l'attaquant, activables par un suffixe sur le nom de l'algorithme ------------------
#   "maskable-ppo+best"             : meilleur checkpoint, choisi sur des épisodes de VALIDATION séparés du test
#   "maskable-ppo+curr"             : curriculum D0 -> M1 -> M2 -> M3 jusqu'au défenseur visé
#   "maskable-ppo+stealth"          : pénalité de furtivité : chaque machine réinstallée coûte STEALTH_PENALTY
#   "maskable-ppo+best+curr+stealth": les trois ensemble
#   "maskable-ppo+stealth=0.1"      : même chose avec une pénalité choisie (sans valeur : STEALTH_PENALTY)
#   "maskable-ppo+hp=M2"            : hyperparamètres de results/tune_best_M2.json (réglage fait contre M2) ; "+hp" seul : results/tune_best.json
#   "maskable-ppo+hp"               : hyperparamètres issus du réglage (results/tune_best.json), voir efm.tune
VARIANTS = ("best", "curr", "stealth", "hp")
TUNE_FILE = "results/tune_best.json"
HP_KEYS = ("learning_rate", "ent_coef", "n_steps", "batch_size", "gamma", "gae_lambda")
LADDER = ("D0", "M1", "M2", "M3")
STEALTH_PENALTY = 10.0
VAL_EPISODES = 20


def parse_algo(name: str) -> Tuple[str, Dict[str, Any]]:
    """'maskable-ppo+best+stealth=0.1+hp=M2' -> ('maskable-ppo', {'best': None, 'stealth': 0.1, 'hp': 'M2'})."""
    base, *opts = name.split("+")
    if base not in ALGOS:
        raise ValueError(f"Algorithme inconnu: {name!r}. Choix: {', '.join(ALGOS)} (+ suffixes {', '.join(VARIANTS)})")
    parsed: Dict[str, Any] = {}
    for o in opts:
        key, _, val = o.partition("=")
        if key not in VARIANTS:
            raise ValueError(f"Variante inconnue: {key!r}. Choix: {', '.join(VARIANTS)}")
        if val and key not in ("stealth", "hp"):
            raise ValueError(f"La variante {key!r} n'accepte pas de valeur")
        if key == "hp" and val and not val.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"Étiquette de réglage invalide: {val!r}")
        parsed[key] = (float(val) if key == "stealth" else val) if val else None
    return base, parsed


def curriculum_stages(defender: str) -> List[str]:
    """Défenseurs successifs du curriculum : de D0 jusqu'au défenseur visé inclus (ou le seul défenseur visé s'il est hors échelle)."""
    return list(LADDER[: LADDER.index(defender) + 1]) if defender in LADDER else [defender]


class StealthPenalty(gym.Wrapper):
    """Récompense d'entraînement uniquement : retire `penalty` par machine réinstallée par le défenseur (l'évaluation reste inchangée)."""

    def __init__(self, env: gym.Env, agent, penalty: float):
        super().__init__(env)
        self._agent, self._penalty = agent, penalty

    def reset(self, **kw):
        self._agent.pop_reimage_events()
        return self.env.reset(**kw)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward - self._penalty * self._agent.pop_reimage_events(), terminated, truncated, info

    def action_masks(self):
        return self.env.action_masks()


def _train_env(preset: str, defender: str, max_steps: int, penalty: Optional[float]):
    agent = make_defender(defender)
    env = make_env(preset, defender=agent, max_steps=max_steps)
    if penalty is not None and agent is not None:
        env = StealthPenalty(env, agent, penalty)
    return env


def tune_file(tag: Optional[str] = None) -> str:
    """Fichier des hyperparamètres retenus : results/tune_best.json (réglage contre M1) ou results/tune_best_<tag>.json."""
    return TUNE_FILE if not tag else f"results/tune_best_{tag}.json"


def load_hp(path: str = TUNE_FILE) -> Dict:
    import json
    from pathlib import Path

    if not Path(path).exists():
        raise FileNotFoundError(f"{path} introuvable : lance d'abord `uv run python -m efm.tune` (variante '+hp').")
    return {k: v for k, v in json.loads(Path(path).read_text())["hp"].items() if k in HP_KEYS}


DEFAULT_HP = dict(n_steps=1024, batch_size=256, ent_coef=0.01)  # valeurs de la phase 3, jamais réglées


def _build(algo: str, env, seed: int, hp: Optional[Dict] = None):
    cfg = {**DEFAULT_HP, **(hp or {})}
    if algo == "maskable-ppo":
        from sb3_contrib import MaskablePPO

        return MaskablePPO("MlpPolicy", env, seed=seed, verbose=0, **cfg)
    if algo == "ppo":
        from stable_baselines3 import PPO

        return PPO("MlpPolicy", env, seed=seed, verbose=0, **cfg)
    if algo == "dqn":
        from stable_baselines3 import DQN

        return DQN("MlpPolicy", env, buffer_size=50_000, learning_starts=1_000, train_freq=4, target_update_interval=1_000,
                   exploration_fraction=0.3, exploration_final_eps=0.05, seed=seed, verbose=0)
    raise ValueError(f"Algorithme inconnu: {algo!r}. Choix: {', '.join(ALGOS)}")


def _policy(algo: str, model) -> Callable:
    """Évaluation STOCHASTIQUE (on tire dans la politique apprise ; DQN : epsilon final de 5 %).

    Mesuré sur chain-4 (MaskablePPO, 60 000 pas, même modèle) : évaluation déterministe (argmax) = 0 victoire sur 10,
    évaluation stochastique = 10 victoires sur 10 en 268 pas en moyenne. Le déterministe reste bloqué à répéter
    la même action. L'évaluer ainsi sous-estimerait massivement les algorithmes à politique."""
    if algo == "maskable-ppo":
        return lambda obs, mask, rng: int(model.predict(obs, action_masks=mask, deterministic=False)[0])
    return lambda obs, mask, rng: int(model.predict(obs, deterministic=False)[0])


def run_training(algo: str, preset: str, defender: str, seed: int, timesteps: int, eval_episodes: int = 10,
                 checkpoints: int = 4, max_steps: int = 1000, hp: Optional[Dict] = None,
                 save_path: Optional[str] = None) -> Dict:
    """Entraîne puis évalue. Retourne {'curve': [{'timesteps', 'episodes': [...]}, ...], 'train_seconds': ...}.

    Variante `best` : la dernière entrée de la courbe est l'évaluation (sur les épisodes de TEST) du meilleur checkpoint,
    choisi sur VAL_EPISODES épisodes de VALIDATION (graines différentes) ; elle porte `selected_at`, `val_success`
    et `last_episodes` (l'évaluation du dernier checkpoint, pour comparer)."""
    # Les algorithmes sans masque tirent des actions invalides : le simulateur les journalise une par une (des milliers de lignes).
    logging.getLogger().setLevel(logging.ERROR)
    base, opts = parse_algo(algo)
    if "hp" in opts and hp is None:
        hp = load_hp(tune_file(opts["hp"]))
    penalty = (STEALTH_PENALTY if opts["stealth"] is None else opts["stealth"]) if "stealth" in opts else None
    seed_everything(seed)
    stages = curriculum_stages(defender) if "curr" in opts else [defender]
    stage = 0
    env = _train_env(preset, stages[0], max_steps, penalty)
    model = _build(base, env, seed, hp)
    policy = _policy(base, model)
    chunk = max(1, timesteps // checkpoints)
    curve: List[dict] = []
    train_s = 0.0
    done = 0
    best: Optional[tuple] = None  # (score, timesteps, modèle sérialisé)
    while done < timesteps:
        wanted = min(int(done / timesteps * len(stages)), len(stages) - 1)
        if wanted != stage:
            stage = wanted
            model.set_env(_train_env(preset, stages[stage], max_steps, penalty))
        n = min(chunk, timesteps - done)
        t0 = time.perf_counter()
        model.learn(total_timesteps=n, reset_num_timesteps=False)
        train_s += time.perf_counter() - t0
        done += n
        eps: List[EpisodeResult] = evaluate_flat_policy(policy, preset, defender, eval_episodes, seed=10_000 + seed, max_steps=max_steps)
        curve.append({"timesteps": done, "episodes": [e.to_dict() for e in eps]})
        if "best" in opts:
            val = evaluate_flat_policy(policy, preset, defender, VAL_EPISODES, seed=20_000 + seed, max_steps=max_steps)
            score = (float(np.mean([e.success for e in val])), -float(np.mean([e.reimages for e in val])))
            if best is None or score > best[0]:  # strictement meilleur : à égalité, on garde le plus précoce
                buf = io.BytesIO()
                model.save(buf)
                best = (score, done, buf.getvalue())
    if best is not None:
        loaded = type(model).load(io.BytesIO(best[2]))
        test = evaluate_flat_policy(_policy(base, loaded), preset, defender, eval_episodes, seed=10_000 + seed, max_steps=max_steps)
        curve[-1] = {"timesteps": done, "episodes": [e.to_dict() for e in test], "selected_at": best[1],
                     "val_success": best[0][0], "last_episodes": curve[-1]["episodes"]}
    if save_path:  # modèle final (phase 6 : attaquant figé face au défenseur appris)
        from pathlib import Path

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(save_path)
    out = {"curve": curve, "train_seconds": round(train_s, 1)}
    if hp:
        out["hp"] = hp  # traçabilité : les hyperparamètres utilisés sont enregistrés dans la ligne de résultats
    return out
