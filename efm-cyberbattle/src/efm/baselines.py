"""Baselines officielles du dépôt CyberBattleSim, mesurées avec NOTRE cadre (mêmes défenseurs, même but, mêmes métriques).

Agents : repo-random, cred-lookup, tabular-q, dql  (+ "random-valid", notre aléatoire sur l'environnement aplati).

Précautions (vérifiées dans le code du dépôt) :
  * `on_step` met à jour la table Q / les poids du DQL : on GÈLE donc l'agent pendant l'évaluation (FrozenLearner),
    sinon réexécuter avec epsilon=0 continuerait l'entraînement ;
  * l'entraînement et l'évaluation se font face au MÊME défenseur ;
  * le but de l'attaquant est celui de `efm.envs.factory` (voir ATTACKER_GOAL).
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
from typing import List

import gymnasium as gym
import numpy as np

import cyberbattle  # noqa: F401
import cyberbattle.agents.baseline.agent_dql as dqla
import cyberbattle.agents.baseline.agent_tabularqlearning as tqa
import cyberbattle.agents.baseline.agent_wrapper as w
import cyberbattle.agents.baseline.learner as learner_mod
from cyberbattle.agents.baseline.agent_randomcredlookup import CredentialCacheExploiter
from cyberbattle.agents.baseline.agent_wrapper import Verbosity
from efm.defenders import make_defender
from efm.envs.factory import ENV_PRESETS, WIN_REWARD, goal_for
from efm.evaluate import EpisodeResult, classify, evaluate_flat_policy, random_valid_policy
from efm.seeding import seed_everything

REPO_AGENTS = ("repo-random", "cred-lookup", "tabular-q", "dql")
ALL_AGENTS = ("random-valid",) + REPO_AGENTS

# Hyperparamètres = ceux du dépôt (baseline_test.py / run.py). Aucun réglage : ce sont des baselines.
_EPS = {  # (epsilon, epsilon_minimum, decroissance exponentielle)
    "tabular-q": (0.90, 0.01, 5000),
    "dql": (0.90, 0.10, 5000),
}


class FrozenLearner(learner_mod.Learner):
    """Délègue explore/exploit à l'agent appris mais ne met JAMAIS à jour ses paramètres."""

    def __init__(self, inner: learner_mod.Learner):
        self.inner = inner

    def new_episode(self):
        self.inner.new_episode()

    def explore(self, wrapped_env):
        return self.inner.explore(wrapped_env)

    def exploit(self, wrapped_env, observation):
        return self.inner.exploit(wrapped_env, observation)

    def on_step(self, wrapped_env, observation, reward, done, truncated, info, action_metadata):
        return None  # gel : pas d'apprentissage

    def end_of_iteration(self, t, done):
        return None

    def end_of_episode(self, i_episode, t):
        return None

    def parameters_as_string(self):
        return self.inner.parameters_as_string()

    def loss_as_string(self):
        return ""

    def stateaction_as_string(self, action_metadata):
        return ""


def _make_repo_env(preset: str, defender: str):
    """Environnement NON aplati (le dépôt a ses propres wrappers), même but et même défenseur que le nôtre."""
    env_id, kwargs = ENV_PRESETS[preset]
    nodes, creds = kwargs["maximum_node_count"], kwargs["maximum_total_credentials"]
    extra = {k: v for k, v in kwargs.items() if not k.startswith("maximum_")}
    agent = make_defender(defender)
    env = gym.make(env_id, defender_agent=agent, attacker_goal=goal_for(preset), disable_env_checker=True, **extra)
    bounds = w.EnvironmentBounds.of_identifiers(maximum_total_credentials=creds, maximum_node_count=nodes, identifiers=env.identifiers)
    return env, bounds, agent


@contextlib.contextmanager
def _silence_fds():
    """Coupe stdout/stderr au niveau du DESCRIPTEUR de fichier : la barre de progression du dépôt écrit directement
    sur le descripteur 2 et ignore `contextlib.redirect_stderr`."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in (*saved, devnull):
            os.close(fd)


def _quiet_search(**kwargs):
    """epsilon_greedy_search est très bavard (stdout + barre de progression) : on le fait taire."""
    with _silence_fds():
        return learner_mod.epsilon_greedy_search(render=False, plot_episodes_length=False, verbosity=Verbosity.Quiet, **kwargs)


def _build_learner(agent: str, bounds) -> learner_mod.Learner:
    if agent == "repo-random":
        return learner_mod.RandomPolicy()
    if agent == "cred-lookup":
        return CredentialCacheExploiter()
    if agent == "tabular-q":
        return tqa.QTabularLearner(bounds, gamma=0.015, learning_rate=0.01, exploit_percentile=100)
    if agent == "dql":
        return dqla.DeepQLearnerPolicy(ep=bounds, gamma=0.015, replay_memory_size=10000, target_update=10, batch_size=512, learning_rate=0.01)
    raise ValueError(f"Agent inconnu: {agent!r}. Choix: {', '.join(ALL_AGENTS)}")


def _episodes_from_run(run, iterations: int, reimages_per_episode: List[int]) -> List[EpisodeResult]:
    out = []
    for rewards, reim in zip(run["all_episodes_rewards"], reimages_per_episode):
        rewards = list(rewards)
        # Le dépôt n'indique pas explicitement la fin : un épisode terminé avant la limite, ou dont le dernier gain
        # vaut la récompense de victoire, est terminé ; sinon il est tronqué (timeout).
        terminated = len(rewards) < iterations or (len(rewards) > 0 and rewards[-1] >= WIN_REWARD)
        outcome = classify(terminated, rewards[-1] if rewards else 0.0)
        ret = float(sum(rewards)) - (WIN_REWARD if outcome == "success" else 0.0)
        out.append(EpisodeResult(outcome, len(rewards), ret, reim))
    return out


def run_repo_baseline(agent: str, preset: str, defender: str, seed: int, train_episodes: int, eval_episodes: int, iterations: int) -> List[EpisodeResult]:
    """Entraîne (si l'agent apprend) puis évalue GELÉ en epsilon=0 (epsilon=1 pour l'aléatoire pur)."""
    if agent == "random-valid":
        return evaluate_flat_policy(random_valid_policy, preset, defender, eval_episodes, seed, max_steps=iterations)

    seed_everything(seed)
    train_env, bounds, _ = _make_repo_env(preset, defender)
    the_learner = _build_learner(agent, bounds)

    if agent in _EPS and train_episodes > 0:
        eps, eps_min, decay = _EPS[agent]
        _quiet_search(cyberbattle_gym_env=train_env, environment_properties=bounds, learner=the_learner, episode_count=train_episodes,
                      iteration_count=iterations, epsilon=eps, epsilon_minimum=eps_min, epsilon_exponential_decay=decay, title=agent)

    # Évaluation : environnement neuf (défenseur neuf), agent gelé.
    eval_env, bounds, eval_defender = _make_repo_env(preset, defender)
    reimages: List[int] = []
    state = {"stepped": False}
    original_reset, original_step = eval_env.reset, eval_env.step

    def step_and_flag(*a, **k):
        state["stepped"] = True
        return original_step(*a, **k)

    def reset_and_record(*a, **k):
        # Le dépôt appelle reset() deux fois avant le premier épisode : on ne relève le compteur que si des pas ont eu lieu.
        if state["stepped"]:
            reimages.append(eval_defender.pop_reimage_events() if eval_defender is not None else 0)
            state["stepped"] = False
        return original_reset(*a, **k)

    eval_env.step = step_and_flag  # type: ignore[method-assign]
    eval_env.reset = reset_and_record  # type: ignore[method-assign]
    epsilon = 1.0 if agent == "repo-random" else 0.0
    run = _quiet_search(cyberbattle_gym_env=eval_env, environment_properties=bounds, learner=FrozenLearner(the_learner),
                        episode_count=eval_episodes, iteration_count=iterations, epsilon=epsilon, title=f"{agent}-eval")
    if state["stepped"]:  # dernier épisode : aucun reset ne le clôt
        reimages.append(eval_defender.pop_reimage_events() if eval_defender is not None else 0)
    assert len(reimages) == eval_episodes, f"relevé de réinstallations incohérent: {len(reimages)} != {eval_episodes}"
    return _episodes_from_run(run, iterations, reimages)
