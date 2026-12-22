# Entrepôt 3D

Décompressez tout le projet. Dans le dossier de train.py, utilisez votre environnement Python avec les dépendances de requirements.txt.

## Après entraînement

    python train.py --method ctde --robots 4
    python train.py --method independent --robots 4

Chaque commande sauvegarde le modèle puis simule un épisode de test avec les nouveaux poids. Ouvrez le .html du même nom dans results ou dans le dossier indiqué par --output. L’épisode utilise les paramètres de l’entraînement et une graine de test réglable avec --preview-seed 1000. Utilisez --no-3d pour désactiver cet export.

## Comparer les nouveaux modèles à CBS

    python evaluate.py --checkpoints results --robots 4 --episodes 1 --output results/comparaison.csv --replay-3d results/Comparaison.html

Les deux modèles doivent être présents pour la taille choisie. Au besoin précisez --train-seed 42, --layout bottleneck, --static, --arrival-rate ou --horizon comme lors de l'entraînement. CBS calcule ses trajets sans entraînement. Pour les poids fournis utilisez --checkpoints results_integrated. Le CSV ajoute les lignes et le HTML remplace la lecture précédente. Pour de nombreuses répétitions le fichier HTML peut être volumineux. La capture ajoute du temps au temps total mais se fait hors chronométrage de décision.

## Lecture

Comparaison.html et comparaison.csv fournis proviennent des mêmes six épisodes (graine 1000). Changez de méthode dans le menu supérieur en pause pour comparer au même pas. Les déplacements entre deux cases sont interpolés. Le compteur de conflits correspond aux conflits détectés par l’environnement. Avec 8 robots, CBS a dépassé 154 fois son budget de 50 ms dans cet essai. Les résultats CBS dépendent du temps de calcul disponible. Pour tester un autre budget ajoutez --cbs-budget 0.2 à la commande d’évaluation et utilisez un autre nom de fichier.
