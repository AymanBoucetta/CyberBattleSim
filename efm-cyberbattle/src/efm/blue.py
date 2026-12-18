"""Phase 6 : défenseur appris (« bleu ») branché sur CyberBattleSim sans modifier son code.

Conception (voir docs/audit_defenseur.md) :
  - Actions par défaut : rien, scanner un nœud, réimager un nœud. Avec firewall=True s'ajoutent bloquer / rouvrir un port
    en entrée et arrêter / relancer un service ; mais sur chain-4 et toyctf-small, bloquer UN port d'entrée arrête
    l'attaquant pour toujours (audit, section 8) : le jeu devient trivial, d'où le défaut sans pare-feu.
    Une action par pas de l'attaquant. Masque des actions valides (MaskablePPO, comme l'attaquant).
  - Observation PARTIELLE : jamais la vérité terrain. Le défenseur ne sait qu'un nœud est compromis que si l'un de SES
    scans l'a détecté (probabilité DETECT_PROB, pas de faux positif, comme le défenseur natif).
  - Coût du pare-feu : un port bloqué compte comme un service arrêté dans la disponibilité (le simulateur, lui, ne
    compte rien pour le pare-feu, ce qui rendait « tout bloquer » gratuit).
  - Récompense (par pas) : -OWNED_COST par nœud compromis, -SLA_COST x (1 - disponibilité effective),
    +TP_REWARD si un réimage touche un nœud réellement compromis, -FP_COST sinon. Si l'attaquant gagne :
    -OWNED_COST x (nœuds réimageables) x (pas restants), comme si le réseau restait compromis jusqu'à la fin ;
    ainsi le défenseur n'a jamais intérêt à laisser l'attaquant gagner pour arrêter l'épisode plus tôt.

Branchement : `CyberBattleEnv.step` appelle `defender_agent.step(environment, actions, t)` après chaque action de
l'attaquant. `PuppetDefender` y applique l'action choisie par `DefenderEnv` (entraînement du bleu, attaquant figé) ;
`PolicyDefender` y applique une politique bleue figée (entraînement ou évaluation de l'attaquant).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from cyberbattle._env.defender import DefenderAgent
from cyberbattle.simulation import model
from cyberbattle.simulation.actions import DefenderAgentActions

from efm.envs import make_env
from efm.envs.factory import WIN_REWARD

# Choix non mesurés (à citer tels quels dans le rapport). Les quatre valeurs de récompense viennent de la conception initiale.
DETECT_PROB = 0.5  # probabilité qu'un scan détecte un attaquant présent (celle de M2 et M3)
OWNED_COST = 2.0  # par nœud compromis et par pas
TP_REWARD = 10.0  # réimage d'un nœud réellement compromis
FP_COST = 8.0  # réimage d'un nœud sain
SLA_COST = 10.0  # par pas, multiplié par la perte de disponibilité (0 à 1)
REIMAGE_COOLDOWN = 0  # pas d'attente imposés après le retour d'un nœud réimagé avant de pouvoir le réimager de nouveau ;
#   0 = règles d'origine (le nœud d'entrée peut être tenu éteint en permanence : audit, section 9)
REWARD_SCALE = 0.01  # l'apprentissage voit la récompense x 0,01 (ordres de grandeur ~1) ; les rapports gardent l'échelle brute
REIMAGE_STEPS = DefenderAgentActions.REIMAGING_DURATION + 1  # 16 pas mesurés (voir l'audit)

KINDS = ("noop", "scan", "reimage", "block", "unblock", "stop", "start")


def _port_blocked(node: model.NodeInfo, port: str) -> bool:
    """Même règle que le simulateur : la première règle d'entrée qui cite le port décide ; aucune règle = bloqué."""
    for rule in node.firewall.incoming:
        if rule.port == port:
            return rule.permission != model.RulePermission.ALLOW
    return True


def effective_availability(env: model.Environment) -> float:
    """Disponibilité du simulateur, où un service dont le port est bloqué en entrée compte comme arrêté."""
    total_w, avail = 0.0, 0.0
    for _, node in env.nodes():
        tot = sum(s.sla_weight for s in node.services)
        up = sum(s.sla_weight for s in node.services if s.running and not _port_blocked(node, s.name))
        a = (1 + up) / (1 + tot) if node.status == model.MachineStatus.Running else 0.0
        total_w += node.sla_weight
        avail += a * node.sla_weight
    return avail / total_w


def owned_count(env: model.Environment) -> int:
    """Vérité terrain (pour la RÉCOMPENSE seulement) : nœuds réimageables où l'attaquant est installé."""
    return sum(1 for _, n in env.nodes() if n.reimagable and n.agent_installed)


@dataclass
class BlueCore:
    """État et logique du défenseur, indépendants de la façon dont l'action est choisie."""

    environment: model.Environment
    max_steps: int = 1000
    detect_prob: float = DETECT_PROB
    seed: Optional[int] = None
    firewall: bool = False
    reimage_cooldown: int = REIMAGE_COOLDOWN
    nodes: List[str] = field(init=False)
    actions: List[Tuple] = field(init=False)

    def __post_init__(self):
        self.nodes = [nid for nid, n in self.environment.nodes() if n.reimagable]
        self.ports = {nid: [s.name for s in self.environment.get_node(nid).services] for nid in self.nodes}
        acts: List[Tuple] = [("noop",)]
        acts += [("scan", n) for n in self.nodes]
        acts += [("reimage", n) for n in self.nodes]
        if self.firewall:
            for kind in ("block", "unblock", "stop", "start"):
                acts += [(kind, n, p) for n in self.nodes for p in self.ports[n]]
        self.actions = acts
        self.rng = np.random.default_rng(self.seed)
        self._actuator: Optional[DefenderAgentActions] = None
        port_feats = sum(len(p) * 2 for p in self.ports.values()) if self.firewall else 0
        self.per_node = 6 if self.reimage_cooldown else 5  # + temps d'attente restant, seulement si la règle est active
        self.obs_size = len(self.nodes) * self.per_node + port_feats + 2
        self.reset(self.environment)

    # --- épisode ---------------------------------------------------------------------------------------------
    def reset(self, environment: model.Environment, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.environment = environment  # le simulateur recopie le réseau à chaque reset
        self.t = 0
        self.alert = {n: 0.0 for n in self.nodes}
        self.last_scan = {n: None for n in self.nodes}
        self.last_alert = {n: None for n in self.nodes}
        self.last_reimage = {n: None for n in self.nodes}
        self.events = {"tp": 0, "fp": 0, "reimages": 0, "scans": 0, "detections": 0}
        self.step_bonus = 0.0

    # --- masque et observation -------------------------------------------------------------------------------
    def action_mask(self) -> np.ndarray:
        env = self.environment
        mask = np.zeros(len(self.actions), dtype=bool)
        for i, a in enumerate(self.actions):
            kind = a[0]
            if kind == "noop":
                mask[i] = True
                continue
            node = env.get_node(a[1])
            running = node.status == model.MachineStatus.Running
            if kind == "scan":
                mask[i] = running
            elif kind == "reimage":
                mask[i] = running and self._cooldown_left(a[1]) == 0
            elif kind in ("block", "unblock"):
                blocked = _port_blocked(node, a[2])
                mask[i] = (not blocked) if kind == "block" else blocked
            else:
                svc = next(s for s in node.services if s.name == a[2])
                mask[i] = running and (svc.running if kind == "stop" else not svc.running)
        return mask

    def _cooldown_left(self, n: str) -> int:
        """Pas restants avant de pouvoir réimager n de nouveau (réimage : REIMAGE_STEPS pas, puis l'attente)."""
        if not self.reimage_cooldown or self.last_reimage[n] is None:
            return 0
        return max(0, self.last_reimage[n] + REIMAGE_STEPS + self.reimage_cooldown - self.t)

    def _age(self, t0: Optional[int]) -> float:
        return 1.0 if t0 is None else min(1.0, (self.t - t0) / self.max_steps)

    def observation(self) -> np.ndarray:
        env, obs = self.environment, []
        for n in self.nodes:
            node = env.get_node(n)
            obs += [float(node.status == model.MachineStatus.Running), self.alert[n],
                    self._age(self.last_scan[n]), self._age(self.last_alert[n]),
                    self._reimage_left(n)]
            if self.reimage_cooldown:
                obs.append(self._cooldown_left(n) / (REIMAGE_STEPS + self.reimage_cooldown))
        for n in (self.nodes if self.firewall else []):
            node = env.get_node(n)
            for p in self.ports[n]:
                svc = next(s for s in node.services if s.name == p)
                obs += [float(_port_blocked(node, p)), float(not svc.running)]
        obs += [effective_availability(env), min(1.0, self.t / self.max_steps)]
        return np.asarray(obs, dtype=np.float32)

    def _reimage_left(self, n: str) -> float:
        node = self.environment.get_node(n)
        if node.status == model.MachineStatus.Running or self._actuator is None:
            return 0.0
        return self._actuator.node_reimaging_progress.get(n, 0) / REIMAGE_STEPS

    # --- application d'une action (appelée depuis le crochet du simulateur) ------------------------------------
    def apply(self, index: int, environment: model.Environment, actuator: DefenderAgentActions, t: int) -> None:
        if t == 1 and self.t > 1:  # nouvel épisode vu par le simulateur (l'objet défenseur survit aux reset)
            self.reset(environment)
        self.environment, self._actuator, self.t = environment, actuator, t
        self.step_bonus = 0.0
        if not self.action_mask()[index]:
            index = 0  # sécurité : une action invalide devient « rien » (le masque l'interdit déjà)
        a = self.actions[index]
        kind = a[0]
        if kind == "scan":
            n = a[1]
            node = environment.get_node(n)
            self.events["scans"] += 1
            self.last_scan[n] = t
            detected = bool(node.agent_installed and self.rng.random() < self.detect_prob)
            self.alert[n] = float(detected)
            if detected:
                self.last_alert[n] = t
                self.events["detections"] += 1
        elif kind == "reimage":
            n = a[1]
            compromised = environment.get_node(n).agent_installed
            actuator.reimage_node(n)
            self.last_reimage[n] = t
            self.events["reimages"] += 1
            self.events["tp" if compromised else "fp"] += 1
            self.step_bonus = TP_REWARD if compromised else -FP_COST
            self.alert[n] = 0.0
        elif kind in ("block", "unblock"):
            (actuator.block_traffic if kind == "block" else actuator.allow_traffic)(a[1], a[2], incoming=True)
        elif kind in ("stop", "start"):
            (actuator.stop_service if kind == "stop" else actuator.start_service)(a[1], a[2])

    def reward(self, attacker_won: bool) -> float:
        env = self.environment
        r = -OWNED_COST * owned_count(env) - SLA_COST * (1.0 - effective_availability(env)) + self.step_bonus
        if attacker_won:
            r -= OWNED_COST * len(self.nodes) * max(0, self.max_steps - self.t)
        return float(r)

    def pop_reimage_events(self) -> int:
        """Compatibilité avec l'évaluation de l'attaquant (mesure des réimages)."""
        n, self.events["reimages"] = self.events["reimages"], 0
        return n


class PuppetDefender(DefenderAgent):
    """Applique l'action choisie de l'extérieur (par DefenderEnv) au moment où le simulateur appelle le défenseur."""

    def __init__(self):
        self.core: Optional[BlueCore] = None
        self.pending = 0

    def step(self, environment, actions, t: int):
        self.core.apply(self.pending, environment, actions, t)
        self.pending = 0

    def pop_reimage_events(self) -> int:
        return self.core.pop_reimage_events() if self.core else 0


class PolicyDefender(DefenderAgent):
    """Défenseur figé : `policy(obs, mask) -> indice` (politique apprise ou scriptée), pour l'entraînement ou
    l'évaluation de l'attaquant. Se réinitialise seul à chaque nouvel épisode (t == 1)."""

    def __init__(self, policy: Callable[[np.ndarray, np.ndarray], int], max_steps: int = 1000,
                 detect_prob: float = DETECT_PROB, seed: Optional[int] = None, firewall: bool = False,
                 reimage_cooldown: int = REIMAGE_COOLDOWN):
        self.policy, self.max_steps, self.detect_prob, self.seed = policy, max_steps, detect_prob, seed
        self.firewall, self.reimage_cooldown = firewall, reimage_cooldown
        self.core: Optional[BlueCore] = None

    def step(self, environment, actions, t: int):
        if self.core is None:
            self.core = BlueCore(environment, self.max_steps, self.detect_prob, self.seed, self.firewall,
                                 self.reimage_cooldown)
        if t == 1:
            self.core.reset(environment)
        self.core.environment, self.core._actuator, self.core.t = environment, actions, t
        index = self.policy(self.core.observation(), self.core.action_mask())
        self.core.apply(int(index), environment, actions, t)

    def pop_reimage_events(self) -> int:
        return self.core.pop_reimage_events() if self.core else 0


AttackerPolicy = Callable[[np.ndarray, np.ndarray], int]


class DefenderEnv(gym.Env):
    """Environnement d'entraînement du défenseur : l'attaquant est une politique FIGÉE."""

    metadata: Dict = {}

    def __init__(self, attacker: AttackerPolicy, preset: str = "chain-4", max_steps: int = 1000,
                 detect_prob: float = DETECT_PROB, firewall: bool = False, reimage_cooldown: int = REIMAGE_COOLDOWN):
        self.attacker, self.max_steps = attacker, max_steps
        self.puppet = PuppetDefender()
        self.att_env = make_env(preset, defender=self.puppet, max_steps=max_steps)
        cbs = self.att_env.unwrapped
        self.core = BlueCore(cbs.environment, max_steps, detect_prob, firewall=firewall, reimage_cooldown=reimage_cooldown)
        self.puppet.core = self.core
        self.action_space = spaces.Discrete(len(self.core.actions))
        self.observation_space = spaces.Box(0.0, 1.0, shape=(self.core.obs_size,), dtype=np.float32)
        self._att_obs = None

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if hasattr(self.attacker, "new_episode"):  # adversaire tiré dans un ensemble (co-entraînement)
            self.attacker.new_episode()
        self._att_obs, _ = self.att_env.reset(seed=seed)
        cbs = self.att_env.unwrapped
        self.core.reset(cbs.environment, seed=seed)
        self.core._actuator = cbs._defender_actuator
        return self.core.observation(), {}

    def action_masks(self) -> np.ndarray:
        return self.core.action_mask()

    def step(self, action):
        self.puppet.pending = int(action)
        att_a = self.attacker(self._att_obs, self.att_env.action_masks())
        self._att_obs, att_r, terminated, truncated, _ = self.att_env.step(att_a)
        cbs = self.att_env.unwrapped
        self.core.environment, self.core._actuator = cbs.environment, cbs._defender_actuator
        won = bool(terminated and att_r >= WIN_REWARD)
        reward = self.core.reward(won)
        info = {"attacker_won": won, "availability": effective_availability(cbs.environment), "raw_reward": reward,
                **self.core.events}
        return self.core.observation(), reward * REWARD_SCALE, terminated, truncated, info


# --- défenseurs de référence exprimés dans la même interface ---------------------------------------------------
def noop_policy(obs, mask) -> int:
    return 0


def make_random_policy(seed: int = 0):
    rng = np.random.default_rng(seed)
    return lambda obs, mask: int(rng.choice(np.flatnonzero(mask)))


def make_scan_reimage_policy(core_actions: List[Tuple], seed: int = 0, per_node: int = 5):
    """Référence scriptée dans NOTRE interface, au budget de M3 (un scan par pas, détection 0,5) : réimage dès qu'une
    alerte est levée, sinon scanne un nœud en marche tiré au hasard. Le défenseur appris doit faire mieux que ça.
    per_node = BlueCore.per_node (caractéristiques par nœud dans l'observation, 6 avec la règle d'attente)."""
    rng = np.random.default_rng(seed)
    nodes = [a[1] for a in core_actions if a[0] == "scan"]

    def policy(obs, mask) -> int:
        for k, n in enumerate(nodes):  # alerte = 2e caractéristique du nœud k
            i = core_actions.index(("reimage", n))
            if obs[k * per_node + 1] > 0.5 and mask[i]:
                return i
        scans = [i for i, a in enumerate(core_actions) if a[0] == "scan" and mask[i]]
        return int(rng.choice(scans)) if scans else 0

    return policy


def make_hold_entry_policy(core_actions: List[Tuple], node: str = "1_LinuxNode"):
    """Le raccourci trouvé par l'apprentissage (audit, section 9) : réimager le nœud d'entrée dès que c'est permis,
    sans aucun scan. Sert de test : si ce script arrête l'attaquant, le jeu est dégénéré."""
    i = core_actions.index(("reimage", node))
    return lambda obs, mask: i if mask[i] else 0


def make_block_all_policy(core_actions: List[Tuple]):
    """La défense triviale de l'audit : bloquer SSH et RDP en entrée partout, puis ne plus rien faire."""
    targets = [i for i, a in enumerate(core_actions) if a[0] == "block" and a[2] in ("SSH", "RDP")]

    def policy(obs, mask) -> int:
        for i in targets:
            if mask[i]:
                return i
        return 0

    return policy


def load_attacker(path: str, seed: int = 0) -> AttackerPolicy:
    """Attaquant MaskablePPO figé, évalué de façon STOCHASTIQUE comme dans tout le projet (voir train._policy)."""
    import torch
    from sb3_contrib import MaskablePPO

    model = MaskablePPO.load(path, device="cpu")
    torch.manual_seed(seed)

    def policy(obs, mask) -> int:
        action, _ = model.predict(obs, action_masks=mask, deterministic=False)
        return int(action)

    return policy
