"""Vocabulaire MITRE ATT&CK pour les actions abstraites du simulateur.

But : donner aux actions abstraites de CyberBattleSim le nom de la technique ATT&CK qu'elles représentent, pour que
le rapport et les sorties parlent le langage des professionnels de la sécurité. Rien d'opérationnel ici : ce sont des
étiquettes posées sur des actions de simulation (découvrir un voisin, lire un identifiant déjà présent dans le réseau
abstrait). Aucune technique réelle n'est décrite ni mise en œuvre.

Références (pages publiques de la base ATT&CK) :
  - T1083 File and Directory Discovery : https://attack.mitre.org/techniques/T1083/
  - T1552.001 Credentials In Files      : https://attack.mitre.org/techniques/T1552/001/
  - T1021.004 Remote Services: SSH      : https://attack.mitre.org/techniques/T1021/004/
"""
from __future__ import annotations

# Noms internes des vulnérabilités (utilisés comme clés dans le modèle CyberBattleSim).
FILE_DISCOVERY = "T1083_FileDiscovery"
CREDS_IN_FILES = "T1552_CredsInFiles"
LATERAL_SSH = "T1021_004_SSH"
SERVICE_SCAN = "T1046_ServiceScan"  # sonde distante : présente dans le vocabulaire pour satisfaire le simulateur

# Tactique ATT&CK de chaque étape, pour l'affichage et le rapport.
TECHNIQUES = {
    FILE_DISCOVERY: {"id": "T1083", "name": "File and Directory Discovery", "tactic": "Discovery"},
    CREDS_IN_FILES: {"id": "T1552.001", "name": "Credentials In Files", "tactic": "Credential Access"},
    LATERAL_SSH: {"id": "T1021.004", "name": "Remote Services: SSH", "tactic": "Lateral Movement"},
    SERVICE_SCAN: {"id": "T1046", "name": "Network Service Discovery", "tactic": "Discovery"},
}


def describe(internal_name: str) -> str:
    """'T1083_FileDiscovery' -> 'T1083 File and Directory Discovery (Discovery)'."""
    t = TECHNIQUES.get(internal_name)
    return f"{t['id']} {t['name']} ({t['tactic']})" if t else internal_name


# Vocabulaire FIXE partagé par tous les réseaux de la phase 7 : c'est ce qui donne à l'attaquant le même espace
# d'observation et d'actions quel que soit le réseau. Un nouveau type d'action devra être ajouté ici (et nulle part
# ailleurs). Construit à l'import pour éviter une dépendance circulaire avec le modèle.
def _identifiers():
    from cyberbattle.simulation import model as m

    return m.Identifiers(
        properties=["Ubuntu"],
        ports=["SSH", "HTTPS"],
        local_vulnerabilities=[FILE_DISCOVERY, CREDS_IN_FILES],
        remote_vulnerabilities=[SERVICE_SCAN],
    )


EFM_IDENTIFIERS = _identifiers()
