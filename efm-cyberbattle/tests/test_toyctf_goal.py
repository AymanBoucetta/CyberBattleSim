"""ToyCtf : le but à 100 % est impossible, le but officiel (6 machines) est le maximum atteignable."""

import copy

import cyberbattle.samples.toyctf.toy_ctf as ctf
import cyberbattle.simulation.commandcontrol as cc
import cyberbattle.simulation.model as model

from efm.envs.factory import goal_for


def _solve_toyctf():
    # deepcopy OBLIGATOIRE : rejouer la solution modifie les NodeInfo partagés du module `toy_ctf`
    # et fausserait les autres tests (observé : test_mask_is_tiny échoue selon l'ordre d'exécution).
    env = model.Environment(network=model.create_network(copy.deepcopy(ctf.nodes)), vulnerability_library={}, identifiers=ctf.ENV_IDENTIFIERS)
    c2 = cc.CommandControl(env)
    c2.run_attack("client", "SearchEdgeHistory")
    c2.run_remote_attack("client", "Website", "ScanPageContent")
    c2.run_remote_attack("client", "GitHubProject", "CredScanGitHistory")
    c2.connect_and_infect("client", "AzureStorage", "HTTPS", "SASTOKEN1")
    c2.run_remote_attack("client", "Website", "ScanPageSource")
    c2.run_remote_attack("client", "Website.Directory", "NavigateWebDirectoryFurther")
    c2.run_remote_attack("client", "Website.Directory", "NavigateWebDirectory")
    c2.run_remote_attack("client", "Sharepoint", "ScanSharepointParentDirectory")
    c2.connect_and_infect("client", "AzureResourceManager", "HTTPS", "ADPrincipalCreds")
    c2.run_remote_attack("client", "AzureResourceManager", "ListAzureResources")
    c2.connect_and_infect("client", "Website", "SSH", "ReusedMySqlCred-web")
    c2.run_attack("Website", "CredScanBashHistory")
    c2.connect_and_infect("Website", "Website[user=monitor]", "su", "monitorBashCreds")
    c2.run_attack("Website[user=monitor]", "CredScan-HomeDirectory")
    c2.connect_and_infect("client", "AzureResourceManager[user=monitor]", "HTTPS", "azuread_user_credentials")
    return env


def test_full_solution_owns_only_6_of_10():
    env = _solve_toyctf()
    nodes = env.network.nodes
    owned = [n for n in nodes if nodes[n]["data"].agent_installed]
    assert len(nodes) == 10
    assert len(owned) == 6


def test_toyctf_goal_is_the_attainable_maximum():
    goal = goal_for("toyctf-small")
    assert goal.own_atleast == 6
    assert goal.own_atleast_percent == 0.0
    assert goal_for("chain-4").own_atleast_percent == 1.0
