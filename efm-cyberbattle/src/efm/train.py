"""Entraînement d'un attaquant (Phase 3) : MaskablePPO, PPO sans masque, DQN. Même budget, mêmes graines, même évaluation.

Protocole (identique pour tous les algorithmes, pour que la comparaison soit honnête) :
  - budget en PAS d'environnement (`timesteps`), pas en épisodes ;
  - hyperparamètres par défaut raisonnables, NON réglés : aucun algorithme n'est avantagé par du réglage ;
  - évaluation à `checkpoints` points du budget (courbe d'apprentissage) avec le cadre commun `efm.evaluate` ;
  - à l'évaluation, seul MaskablePPO reçoit le masque d'actions valides (c'est précisément ce qu'on mesure) ;
  - évaluation stochastique (voir `_policy` : l'évaluation déterministe sous-estime gravement ces algorithmes).
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Dict, List

import numpy as np

from efm.envs import make_env
from efm.evaluate import EpisodeResult, evaluate_flat_policy
from efm.seeding import seed_everything

ALGOS = ("maskable-ppo", "ppo", "dqn")


def _build(algo: str, env, seed: int):
    if algo == "maskable-ppo":
        from sb3_contrib import MaskablePPO

        return MaskablePPO("MlpPolicy", env, n_steps=1024, batch_size=256, ent_coef=0.01, seed=seed, verbose=0)
    if algo == "ppo":
        from stable_baselines3 import PPO

        return PPO("MlpPolicy", env, n_steps=1024, batch_size=256, ent_coef=0.01, seed=seed, verbose=0)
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
                 checkpoints: int = 4, max_steps: int = 1000) -> Dict:
    """Entraîne puis évalue. Retourne {'curve': [{'timesteps', 'episodes': [...]}, ...], 'train_seconds': ...}."""
    # Les algorithmes sans masque tirent des actions invalides : le simulateur les journalise une par une (des milliers de lignes).
    logging.getLogger().setLevel(logging.ERROR)
    seed_everything(seed)
    env = make_env(preset, defender=defender, max_steps=max_steps)
    model = _build(algo, env, seed)
    policy = _policy(algo, model)
    chunk = max(1, timesteps // checkpoints)
    curve: List[dict] = []
    train_s = 0.0
    done = 0
    while done < timesteps:
        n = min(chunk, timesteps - done)
        t0 = time.perf_counter()
        model.learn(total_timesteps=n, reset_num_timesteps=False)
        train_s += time.perf_counter() - t0
        done += n
        eps: List[EpisodeResult] = evaluate_flat_policy(policy, preset, defender, eval_episodes, seed=10_000 + seed, max_steps=max_steps)
        curve.append({"timesteps": done, "episodes": [e.to_dict() for e in eps]})
    return {"curve": curve, "train_seconds": round(train_s, 1)}
