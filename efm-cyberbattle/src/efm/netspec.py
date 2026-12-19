"""Format de réseau abstrait éditable + chargeur vers un Environment CyberBattleSim.

Tout est abstrait, comme dans CyberBattleSim : une « machine » est un nœud, un « service » un port avec un identifiant,
une « vulnérabilité » une étiquette dont le résultat est soit la découverte de voisins, soit la fuite d'identifiants.
Rien n'est connecté à un vrai système. L'intérêt : décrire un réseau dans un fichier qu'on modifie à la main, et
charger n'importe quel réseau dans le même espace d'observation et d'actions (bornes communes), pour qu'UN seul
attaquant appris puisse jouer sur plusieurs réseaux (phase 7).

Exemple de fichier (networks/exemple.yaml) :

    name: exemple
    start: m0                 # la machine déjà contrôlée par l'attaquant au départ
    machines:
      m0: {links: [m1, m2]}   # m0 révèle m1 et m2 (voisins + identifiants SSH)
      m1: {links: [m3]}
      m2: {links: [m3]}
      m3: {value: 1000}       # valeur plus élevée = cible intéressante (optionnel, défaut 100)

Sémantique d'une machine (fixe, pour que le jeu reste lisible et vérifiable) :
  - un service SSH avec un identifiant propre `pw_<machine>` ;
  - si elle a des `links`, deux vulnérabilités LOCALES (exploitables une fois la machine contr\u00f4lée) :
      * T1083_FileDiscovery   -> révèle l'IDENTITÉ des voisins (LeakedNodesId) ;
      * T1552_CredsInFiles    -> révèle les IDENTIFIANTS SSH des voisins (LeakedCredentials).
Les noms des vulnérabilités sont ceux des techniques MITRE ATT&CK qu'elles repr\u00e9sentent (voir efm/attack.py),
sans rien changer à leur effet dans le simulateur.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import yaml

from cyberbattle.simulation import model as m

from efm.attack import FILE_DISCOVERY, CREDS_IN_FILES, EFM_IDENTIFIERS

# Bornes communes à TOUS les réseaux chargés : un réseau plus petit est simplement rembourré. L'attaquant voit donc
# toujours le même espace, condition pour qu'un seul modèle serve sur plusieurs réseaux.
#
# RÈGLE DES BORNES (voir efm/envs/factory.py) : le simulateur veut une borne STRICTEMENT supérieure au nombre réel de
# machines et d'identifiants, sinon `discovered_node_count`, un Discrete(borne), déborde quand TOUT est découvert
# (vérifié : un réseau de 13 machines avec une borne de 13 lève IndexError au moment où la 13e est prise).
# Donc : MAX_* = plus grand réseau autorisé ; NODE_BOUND / CRED_BOUND = la borne passée au simulateur, un cran au-dessus.
MAX_NODES = 12
MAX_CREDENTIALS = 12
NODE_BOUND = MAX_NODES + 1
CRED_BOUND = MAX_CREDENTIALS + 1
_ALLOW = [m.FirewallRule("SSH", m.RulePermission.ALLOW), m.FirewallRule("HTTPS", m.RulePermission.ALLOW)]
_FIREWALL = m.FirewallConfiguration(incoming=_ALLOW, outgoing=_ALLOW)


@dataclass
class NetSpec:
    """Un réseau décrit à la main, indépendant du simulateur (facile à relire, comparer, générer, vérifier)."""

    name: str
    start: str
    machines: Dict[str, dict] = field(default_factory=dict)

    @staticmethod
    def from_yaml(path: str | Path) -> "NetSpec":
        data = yaml.safe_load(Path(path).read_text())
        return NetSpec(name=data["name"], start=data["start"], machines=data["machines"])

    def validate(self) -> None:
        """Rejette un fichier incohérent AVANT toute construction (chaque ligne du réseau a un sens)."""
        if self.start not in self.machines:
            raise ValueError(f"start={self.start!r} n'est pas une machine déclarée")
        if len(self.machines) > MAX_NODES:
            raise ValueError(f"{len(self.machines)} machines > borne {MAX_NODES} (augmenter MAX_NODES partout)")
        for name, info in self.machines.items():
            for nb in info.get("links", []):
                if nb not in self.machines:
                    raise ValueError(f"machine {name!r} relie {nb!r} qui n'existe pas")
                if nb == name:
                    raise ValueError(f"machine {name!r} se relie à elle-même")
        total_creds = sum(len(info.get("links", [])) for info in self.machines.values())
        if total_creds > MAX_CREDENTIALS:
            raise ValueError(f"{total_creds} identifiants > borne {MAX_CREDENTIALS}")

    def _node(self, name: str, info: dict) -> m.NodeInfo:
        links: List[str] = list(info.get("links", []))
        vulns: Dict[str, m.VulnerabilityInfo] = {}
        if links:
            vulns[FILE_DISCOVERY] = m.VulnerabilityInfo(
                description="Découverte des machines voisines (identité)", type=m.VulnerabilityType.LOCAL,
                outcome=m.LeakedNodesId(links), reward_string="voisins découverts", cost=1.0)
            vulns[CREDS_IN_FILES] = m.VulnerabilityInfo(
                description="Identifiants des voisins trouvés localement", type=m.VulnerabilityType.LOCAL,
                outcome=m.LeakedCredentials([m.CachedCredential(nb, "SSH", f"pw_{nb}") for nb in links]),
                reward_string="identifiants des voisins récupérés", cost=1.0)
        return m.NodeInfo(
            services=[m.ListeningService("SSH", allowedCredentials=[f"pw_{name}"])],
            firewall=_FIREWALL, value=float(info.get("value", 100)),
            vulnerabilities=vulns, agent_installed=(name == self.start),
            reimagable=(name != self.start), properties=["Ubuntu"])

    def to_environment(self) -> m.Environment:
        self.validate()
        nodes = {name: self._node(name, info) for name, info in self.machines.items()}
        return m.Environment(network=m.create_network(nodes), vulnerability_library={}, identifiers=EFM_IDENTIFIERS)


def make_spec_env(spec: "NetSpec", defender="none", max_steps: int = 2000, own_atleast: int | None = None,
                  flat: bool = True, obs: str = "flat"):
    """Environnement attaquant pour un réseau décrit (même interface que efm.envs.make_env).

    own_atleast : nombre de machines à contrôler pour gagner ; par défaut, TOUTES les machines atteignables
    (le vérificateur donne ce nombre), ce qui garantit un objectif réalisable.
    obs         : "flat" (vecteur one-hot des phases 1-7) ou "graph" (observation par machine + mémoire, phase 8).
    """
    if obs not in ("flat", "graph"):
        raise ValueError(f"obs doit valoir 'flat' ou 'graph', pas {obs!r}")
    import gymnasium as gym
    from gymnasium.wrappers import TimeLimit

    from cyberbattle._env.cyberbattle_env import CyberBattleEnv, AttackerGoal
    from efm.defenders import make_defender
    from efm.envs.wrappers import FlatMaskedActionWrapper, FlatObservationWrapper
    from efm.solver import reachable_from_start

    goal_n = own_atleast if own_atleast is not None else len(reachable_from_start(spec))
    agent = make_defender(defender) if isinstance(defender, str) else defender
    core = CyberBattleEnv(
        initial_environment=spec.to_environment(), maximum_node_count=NODE_BOUND, maximum_total_credentials=CRED_BOUND,
        # une machine peut révéler les identifiants de TOUS ses voisins en une action (T1552.001) : la borne par
        # défaut du simulateur (5) l'interdirait dès qu'une machine a plus de 5 voisins.
        maximum_discoverable_credentials_per_action=CRED_BOUND,
        defender_agent=agent, attacker_goal=AttackerGoal(own_atleast=goal_n, own_atleast_percent=0.0, low_availability=2.0),
        throws_on_invalid_actions=False, observation_padding=True)
    env: gym.Env = TimeLimit(core, max_episode_steps=max_steps)
    if not flat:
        return env
    if obs == "graph":
        from efm.envs.graphobs import GraphObservationWrapper
        return FlatMaskedActionWrapper(GraphObservationWrapper(env))
    return FlatMaskedActionWrapper(FlatObservationWrapper(env))
