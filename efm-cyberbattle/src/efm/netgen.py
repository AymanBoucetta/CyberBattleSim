"""Générateur de réseaux abstraits variés, pour entraîner un seul attaquant sur beaucoup de dispositions (phase 7).

Chaque réseau est un graphe dirigé connexe depuis `start` : on garantit qu'il est soluble (toutes les machines
atteignables) en construisant un arbre couvrant, puis on ajoute quelques liens de plus pour créer des chemins
multiples. La graine rend la génération reproductible. Rien d'abstrait n'est laissé au hasard non contrôlé : le
vérificateur (solver) confirme la solubilité après coup, en garde-fou.
"""
from __future__ import annotations

import numpy as np

from efm.netspec import MAX_CREDENTIALS, MAX_NODES, NetSpec
from efm.solver import reachable_from_start


def generate(seed: int, min_nodes: int = 4, max_nodes: int = 10, extra_link_prob: float = 0.3) -> NetSpec:
    """Un réseau soluble, reproductible pour une graine donnée."""
    if not 1 <= min_nodes <= max_nodes <= MAX_NODES:
        raise ValueError(f"tailles invalides : 1 <= {min_nodes} <= {max_nodes} <= {MAX_NODES} doit tenir")
    rng = np.random.default_rng(seed)
    n = int(rng.integers(min_nodes, max_nodes + 1))
    names = [f"m{i}" for i in range(n)]
    links: dict = {name: [] for name in names}
    # 1) arbre couvrant : chaque machine (sauf la racine) est reliée DEPUIS une machine déjà placée -> tout est atteignable
    for i in range(1, n):
        parent = names[int(rng.integers(0, i))]
        links[parent].append(names[i])
    # 2) quelques liens en plus (vers une machine d'index supérieur, pour éviter d'ajouter des identifiants au-delà de la borne)
    budget = MAX_CREDENTIALS - (n - 1)
    for i in range(n):
        for j in range(i + 1, n):
            if budget <= 0:
                break
            if names[j] not in links[names[i]] and rng.random() < extra_link_prob:
                links[names[i]].append(names[j])
                budget -= 1
    machines = {name: ({"links": lk} if lk else {}) for name, lk in links.items()}
    high = names[int(rng.integers(n // 2, n))]  # une cible de plus grande valeur, dans la seconde moitié
    machines[high] = {**machines[high], "value": 1000}
    spec = NetSpec(name=f"gen{seed}", start=names[0], machines=machines)
    spec.validate()
    assert len(reachable_from_start(spec)) == n, "le générateur doit produire un réseau entièrement soluble"
    assert n <= MAX_NODES
    return spec


def generate_cyclic(seed: int, min_nodes: int = 4, max_nodes: int = 8, extra_link_prob: float = 0.25) -> NetSpec:
    """Réseau soluble AVEC AU MOINS UN CYCLE (phase 7f), reproductible pour une graine donnée.

    Même arbre couvrant que `generate` (donc entièrement atteignable depuis `start`), mais :
      - un lien de RETOUR (vers une machine d'indice inférieur) est toujours ajouté : le réseau contient forcément un cycle ;
      - les liens supplémentaires peuvent aller dans les DEUX sens (avant et arrière) ;
      - le nombre de liens reste <= MAX_CREDENTIALS (un lien = un identifiant).
    Tailles par défaut <= 8 machines : on évite de mélanger l'effet « cycles » et le mur de taille (9-10 machines)."""
    if not 2 <= min_nodes <= max_nodes <= MAX_NODES:
        raise ValueError(f"tailles invalides : 2 <= {min_nodes} <= {max_nodes} <= {MAX_NODES} doit tenir")
    rng = np.random.default_rng(seed)
    n = int(rng.integers(min_nodes, max_nodes + 1))
    names = [f"m{i}" for i in range(n)]
    links: dict = {name: [] for name in names}
    parent = {}
    for i in range(1, n):  # arbre couvrant (liens vers l'avant) : tout est atteignable
        parent[i] = int(rng.integers(0, i))
        links[names[parent[i]]].append(names[i])
    # lien de retour OBLIGATOIRE vers un ANCÊTRE de j dans l'arbre : l'ancêtre atteint j par l'arbre, donc j -> ancêtre ferme un cycle
    j = int(rng.integers(1, n))
    ancestors, k = [], j
    while k in parent:
        k = parent[k]
        ancestors.append(k)
    back = ancestors[int(rng.integers(0, len(ancestors)))]
    if names[back] not in links[names[j]]:
        links[names[j]].append(names[back])
    budget = MAX_CREDENTIALS - sum(len(v) for v in links.values())
    for a in range(n):
        for b in range(n):
            if a == b or budget <= 0:
                continue
            if names[b] not in links[names[a]] and rng.random() < extra_link_prob:
                links[names[a]].append(names[b])
                budget -= 1
    machines = {name: ({"links": lk} if lk else {}) for name, lk in links.items()}
    high = names[int(rng.integers(n // 2, n))]
    machines[high] = {**machines[high], "value": 1000}
    spec = NetSpec(name=f"cyc{seed}", start=names[0], machines=machines)
    spec.validate()
    assert len(reachable_from_start(spec)) == n, "le générateur doit produire un réseau entièrement soluble"
    assert has_cycle(spec), "le générateur cyclique doit produire un cycle"
    return spec


def has_cycle(spec: NetSpec) -> bool:
    """Vrai si le graphe orienté des liens contient un cycle (parcours en profondeur, sans dépendance externe)."""
    state: dict = {}

    def visit(u) -> bool:
        state[u] = 1
        for v in spec.machines[u].get("links", []):
            if state.get(v) == 1 or (v not in state and visit(v)):
                return True
        state[u] = 2
        return False

    return any(u not in state and visit(u) for u in spec.machines)


def generate_many(seeds):
    return [generate(s) for s in seeds]
