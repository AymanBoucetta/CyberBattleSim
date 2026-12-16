"""Fabrique d'environnements : l'unique façon de construire l'environnement de l'attaquant."""

from __future__ import annotations

import gymnasium as gym
from gymnasium.wrappers import TimeLimit

import cyberbattle  # noqa: F401  (enregistre les environnements Gym "CyberBattle*")
from cyberbattle._env.cyberbattle_env import AttackerGoal
from efm.defenders import make_defender
from efm.envs.wrappers import FlatMaskedActionWrapper, FlatObservationWrapper

# BUT DE L'ATTAQUANT : posséder 100 % des machines.
# `low_availability=2.0` est INDISPENSABLE : avec la valeur par défaut du simulateur (1.0), la victoire est
# refusée tant que la disponibilité du réseau vaut 1.0 dès qu'un défenseur est présent. Mesuré : un attaquant
# qui réussit 4 épisodes sur 4 sans défenseur échoue 4 sur 4 face à D0 avec le but par défaut.
ATTACKER_GOAL = AttackerGoal(own_atleast_percent=1.0, low_availability=2.0)
# EXCEPTION ToyCtf : la solution complète du CTF (rejouée dans le simulateur) ne possède que 6 machines sur 10 :
# GitHubProject, Sharepoint, Website.Directory et AzureVM ne sont jamais « possédées » (AzureVM est inaccessible).
# Un but à 100 % y est donc IMPOSSIBLE : tous les agents font 0 % par construction. Le but enregistré par le dépôt
# (`AttackerGoal(own_atleast=6)`) l'est AUSSI : `own_atleast_percent` vaut 1.0 par défaut et les deux conditions sont cumulatives.
# Il faut donc own_atleast=6 ET own_atleast_percent=0.0.
TOYCTF_GOAL = AttackerGoal(own_atleast=6, own_atleast_percent=0.0, low_availability=2.0)
GOALS = {"toyctf-small": TOYCTF_GOAL}


def goal_for(preset: str) -> AttackerGoal:
    """But de l'attaquant pour un preset (100 % des machines sauf exception documentée ci-dessus)."""
    return GOALS.get(preset, ATTACKER_GOAL)

WIN_REWARD = 5000.0  # récompense terminale de victoire du simulateur (`winning_reward`)

# RÈGLE DES BORNES : maximum_node_count >= (nombre réel de machines) + 1. Le simulateur accepte un réseau pile à la borne
# mais `discovered_node_count` est un Discrete(maximum_node_count) : l'observation DÉBORDE dès que tout le réseau est découvert.
# Bornes SERRÉES obligatoires : avec les bornes par défaut (100 machines, 1000 identifiants)
# l'espace d'actions aplati dépasse 70 millions d'actions.
ENV_PRESETS = {
    "toyctf-small": ("CyberBattleToyCtf-v0", dict(maximum_node_count=12, maximum_total_credentials=10)),
    "chain-4": ("CyberBattleChain-v0", dict(size=4, maximum_node_count=7, maximum_total_credentials=7)),
    "chain-10": ("CyberBattleChain-v0", dict(size=10, maximum_node_count=13, maximum_total_credentials=13)),
}


def make_env(preset: str = "toyctf-small", defender="none", max_steps: int = 1000, flat: bool = True) -> gym.Env:
    """Construit un environnement attaquant.

    defender : 'none' | 'D0' | 'D1' | une instance de DefenderAgent.
    flat     : True -> observation vecteur + action Discrete + action_masks() (pour SB3).
    """
    if preset not in ENV_PRESETS:
        raise ValueError(f"Preset inconnu: {preset!r}. Choix: {', '.join(ENV_PRESETS)}")
    env_id, kwargs = ENV_PRESETS[preset]
    agent = make_defender(defender) if isinstance(defender, str) else defender
    env = gym.make(
        env_id,
        defender_agent=agent,
        attacker_goal=goal_for(preset),
        observation_padding=True,
        throws_on_invalid_actions=False,
        disable_env_checker=True,
        **kwargs,
    )
    env = TimeLimit(env, max_episode_steps=max_steps)
    if flat:
        env = FlatMaskedActionWrapper(FlatObservationWrapper(env))
    return env
