"""Garde-fou avant toute expérience avec un défenseur appris : le jeu est-il dégénéré ?

Leçon des phases 6a à 6c : l'apprentissage trouve les raccourcis que les règles permettent (pare-feu, nœud d'entrée en
réimage permanent). Avant d'entraîner, on fait donc jouer contre un attaquant figé des défenseurs SCRIPTÉS « tricheurs »
(sans scan) et un défenseur honnête (scan puis réimage sur alerte). Le jeu n'est acceptable que si :
  1. le raccourci connu (tenir le nœud d'entrée éteint) ne suffit plus : l'attaquant gagne au moins MIN_CHEAT_LOSS ;
  2. le défenseur honnête obtient un meilleur retour que chaque stratégie aveugle (sinon l'apprentissage les préférera).
Mesure de référence (18 décembre, attaquant réglé contre M1, 10 épisodes) : avec une attente de 16 pas, raccourci
100 % de victoires de l'attaquant, honnête -4 742 contre -6 298 (aléatoire) et -6 568 (tout réimager sans scan).

    uv run python -m efm.check_game --attacker results/models/attacker_hpM1_s0.zip --cooldown 16
Code de sortie 1 si le jeu est dégénéré : les scripts d'expérience s'arrêtent alors avant de lancer les calculs.
"""
from __future__ import annotations

import argparse
import logging
import sys

MIN_CHEAT_LOSS = 0.5  # le raccourci doit laisser gagner l'attaquant au moins une fois sur deux (choix non mesuré)


def check(attacker_path: str, cooldown: int, episodes: int = 10, seed: int = 0) -> bool:
    from efm.blue import (DefenderEnv, load_attacker, make_hold_entry_policy, make_random_policy,
                          make_scan_reimage_policy, noop_policy)
    from efm.run_blue import evaluate

    env = DefenderEnv(load_attacker(attacker_path, seed=seed), "chain-4", max_steps=1000, reimage_cooldown=cooldown)
    acts = env.core.actions
    reimages = [i for i, a in enumerate(acts) if a[0] == "reimage"]

    def all_blind(obs, mask) -> int:  # réimager le premier nœud permis, sans jamais scanner
        allowed = [i for i in reimages if mask[i]]
        return allowed[0] if allowed else 0

    res = {name: evaluate(env, pol, seed, episodes) for name, pol in [
        ("aucun", noop_policy),
        ("raccourci : nœud d'entrée", make_hold_entry_policy(acts)),
        ("aveugle : aléatoire", make_random_policy(seed)),
        ("aveugle : tout réimager", all_blind),
        ("honnête : scan puis réimage", make_scan_reimage_policy(acts, seed, env.core.per_node))]}
    for name, r in res.items():
        print(f"{name:30s} attaquant {r['attacker_win']:4.0%}  retour {r['return']:8.0f}  disponibilité {r['availability']:.2f}"
              f"  réimages {r['reimages']:5.1f}", flush=True)
    honest = res["honnête : scan puis réimage"]["return"]
    ok = True
    if res["aucun"]["attacker_win"] < 0.9:
        print("ATTENTION : l'attaquant ne gagne pas sans défenseur ; il est trop faible pour juger le jeu.")
        ok = False
    if res["raccourci : nœud d'entrée"]["attacker_win"] < MIN_CHEAT_LOSS:
        print("DÉGÉNÉRÉ : tenir le nœud d'entrée éteint suffit encore à arrêter l'attaquant.")
        ok = False
    for name in ("raccourci : nœud d'entrée", "aveugle : aléatoire", "aveugle : tout réimager"):
        if res[name]["return"] >= honest:
            print(f"DÉGÉNÉRÉ : « {name} » obtient un retour au moins aussi bon que la défense honnête.")
            ok = False
    print("jeu ACCEPTABLE" if ok else "jeu REFUSÉ : ne pas lancer l'expérience")
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--attacker", required=True)
    p.add_argument("--cooldown", type=int, required=True)
    p.add_argument("--episodes", type=int, default=10)
    a = p.parse_args()
    logging.disable(logging.WARNING)
    sys.exit(0 if check(a.attacker, a.cooldown, a.episodes) else 1)


if __name__ == "__main__":
    main()
