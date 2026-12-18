# Les phases du projet

| Phase | Dossier | Statut |
|---|---|---|
| 0 | [Préparation](phase-0-preparation/README.md) | terminée |
| 1 | [Socle d'architecture et tests](phase-1-socle-architecture/README.md) | terminée |
| 2 | [Baselines et validation du simulateur](phase-2-baselines/README.md) | terminée |
| 3 | [Comparaison des algorithmes](phase-3-comparaison-algorithmes/README.md) | terminée |
| 4 | [Échelle de défenseurs](phase-4-echelle-defenseurs/README.md) | terminée |
| 5 | [Innovations de l'attaquant](phase-5-innovations/README.md) | terminée : réglage 37 % → 84 % contre M1, sans transfert à M2/M3 |
| 6 | [Défenseur appris](phase-6-defenseur-appris/README.md) | en cours : 6a (défenseur appris moins coûteux) ; 6b (le co-entraînement fait désapprendre l'attaquant ; l'entraînement long contre M1 généralise, 12 % → 55 %) ; 6c (co-entraînement adaptatif : échec, la détection n'est pas le bon levier ; meilleur attaquant : 700 000 pas contre M1) ; correction : le défenseur appris exploitait une faille (nœud d'entrée en réimage permanent) ; règle corrigée et garde-fou ; 6a bis : le défenseur appris honnête égale le scripté ; 6b bis à lancer |
| 7 | [Généralisation réseaux](phase-7-generalisation-reseaux/README.md) | socle construit (format, générateur, vérificateur, vocabulaire ATT&CK) ; 7a à préparer |

Journal de bord : [`../docs/journal_de_bord.md`](../docs/journal_de_bord.md). Synthèse : [`../docs/compte_rendu_phases.md`](../docs/compte_rendu_phases.md).
