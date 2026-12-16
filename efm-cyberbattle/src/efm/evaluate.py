"""Cadre d'évaluation COMMUN : mêmes métriques pour tous les agents (nos politiques et les baselines du dépôt).

Issues d'un épisode :
  - success : l'attaquant possède 100 % des machines (récompense terminale de victoire) ;
  - evicted : le défenseur a évincé l'attaquant de toutes les machines (le simulateur termine l'épisode) ;
  - timeout : limite de pas atteinte.
`return` exclut le bonus terminal de victoire, pour que la récompense cumulée mesure le chemin parcouru.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from efm.defenders import make_defender
from efm.envs import make_env
from efm.envs.factory import WIN_REWARD
from efm.seeding import seed_everything

Policy = Callable[[np.ndarray, np.ndarray, np.random.Generator], int]


@dataclass(frozen=True)
class EpisodeResult:
    outcome: str  # "success" | "evicted" | "timeout"
    steps: int
    ret: float  # récompense cumulée hors bonus de victoire
    reimages: int  # machines réinstallées par le défenseur (mesure de furtivité)

    @property
    def success(self) -> bool:
        return self.outcome == "success"

    def to_dict(self) -> dict:
        return asdict(self)


def classify(terminated: bool, last_reward: float) -> str:
    if terminated:
        return "success" if last_reward >= WIN_REWARD else "evicted"
    return "timeout"


# --- statistiques -------------------------------------------------------------------------------------------
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def ci95(values: List[float]) -> Optional[float]:
    """Demi-largeur de l'intervalle de confiance à 95 % de la moyenne (loi de Student). None si < 2 valeurs."""
    n = len(values)
    if n < 2:
        return None
    t = _T95.get(n - 1, 2.05 if n - 1 < 30 else 1.96)
    return float(t * np.std(values, ddof=1) / math.sqrt(n))


def _mean_ci(values: List[float]) -> dict:
    return {"mean": float(np.mean(values)) if values else None, "ci95": ci95(values)}


def summarize(per_seed: Dict[int, List[EpisodeResult]]) -> dict:
    """Agrège par graine d'abord (une graine = une unité statistique), puis moyenne et IC95 entre graines."""
    rows = []
    for episodes in per_seed.values():
        n = len(episodes)
        wins = [e for e in episodes if e.success]
        rows.append({
            "success": len(wins) / n,
            "evicted": sum(e.outcome == "evicted" for e in episodes) / n,
            "steps_to_goal": float(np.mean([e.steps for e in wins])) if wins else None,
            "return": float(np.mean([e.ret for e in episodes])),
            "reimages": float(np.mean([e.reimages for e in episodes])),
        })
    steps = [r["steps_to_goal"] for r in rows if r["steps_to_goal"] is not None]
    return {
        "n_seeds": len(rows),
        "n_episodes": sum(len(v) for v in per_seed.values()),
        "success_rate": _mean_ci([r["success"] for r in rows]),
        "evicted_rate": _mean_ci([r["evicted"] for r in rows]),
        "steps_to_goal": _mean_ci(steps),  # moyenne sur les graines ayant au moins un succès
        "seeds_with_success": len(steps),
        "return": _mean_ci([r["return"] for r in rows]),
        "reimages": _mean_ci([r["reimages"] for r in rows]),
    }


# --- politiques sur l'environnement aplati (nos agents) -----------------------------------------------------
def random_valid_policy(obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
    """Uniforme parmi les actions valides (équivalent du RandomPolicy du dépôt)."""
    return int(rng.choice(np.flatnonzero(mask)))


def evaluate_flat_policy(policy: Policy, preset: str, defender: str, episodes: int, seed: int, max_steps: int = 1000) -> List[EpisodeResult]:
    seed_everything(seed)
    agent = make_defender(defender)
    env = make_env(preset, defender=agent, max_steps=max_steps)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    out: List[EpisodeResult] = []
    for _ in range(episodes):
        total, steps, reward, terminated, truncated = 0.0, 0, 0.0, False, False
        while not (terminated or truncated):
            obs, reward, terminated, truncated, _ = env.step(policy(obs, env.action_masks(), rng))
            total += float(reward)
            steps += 1
        outcome = classify(terminated, float(reward))
        if outcome == "success":
            total -= WIN_REWARD
        out.append(EpisodeResult(outcome, steps, total, agent.pop_reimage_events() if agent is not None else 0))
        obs, _ = env.reset()
    return out


def greedy_connect_policy(obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
    """Attaquant scripté de référence : une fois sur deux, exploite une connexion valide (identifiants découverts) ;
    sinon explore (vulnérabilités locales/distantes) au hasard.

    Le mélange est indispensable : « toujours connect » reste bloqué à répéter des connexions vers des machines déjà
    possédées (mesuré). Même principe que l'agent `cred-lookup` du dépôt (epsilon = 0,5).
    Sert de test de bout en bout : si cet attaquant ne possède pas tout le réseau, la chaîne de mesure est cassée.
    Les actions `connect` occupent le début de l'indice aplati (ordre fixé dans envs/wrappers.py)."""
    valid = np.flatnonzero(mask)
    n_connect = _connect_segment_size(mask)
    connect, other = valid[valid < n_connect], valid[valid >= n_connect]
    if len(connect) and (len(other) == 0 or rng.random() < 0.5):
        return int(rng.choice(connect))
    return int(rng.choice(other))


def _connect_segment_size(mask: np.ndarray) -> int:
    from efm.envs import wrappers

    return wrappers.CONNECT_SIZE[len(mask)]
