# DataLab Pro — version de travail optimisée

Cette version reprend l'application fournie et conserve ses pages et fonctionnalités principales.

## 1. Préparer l'environnement (Windows / Anaconda)

Ouvre le dossier dans VS Code, puis dans le terminal intégré exécute :

```powershell
conda create -n datalabpro python=3.11 -y
conda activate datalabpro
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si l'environnement `datalabpro` existe déjà, ne le recrée pas : active-le simplement.

## 2. Lancer l'application

Dans le terminal, depuis le dossier qui contient `app.py` :

```powershell
python -m streamlit run app.py
```

Streamlit ouvrira l'application dans ton navigateur. Pour arrêter : `Ctrl + C` dans le terminal.

## 3. Changements inclus dans cette livraison

- Conservation des avertissements Python au lieu de les masquer tous.
- Exécution des tâches parallèles scikit-learn limitée à un processus (`n_jobs=1`) pour éviter de saturer le processeur et la mémoire d'un ordinateur portable.
- Garde-fou sur la classification hiérarchique : elle est arrêtée au-delà de 3 000 observations, car son coût mémoire/temps peut devenir important.
- Suppression d'une ou plusieurs lignes dans la page **Données**, avec confirmation et annulation de la dernière suppression.
- Dépendances déclarées, dont scikit-learn >= 1.2 pour `OneHotEncoder(sparse_output=False)`.

## 4. Important

- La suppression de lignes concerne le jeu de données actif dans l'application. Elle ne modifie pas le fichier CSV/Excel d'origine sur le disque.
- Cette livraison est une première version de correction et de sécurisation des calculs, pas une garantie d'absence absolue de blocage pour toute taille de données.
- Le code a été contrôlé pour la syntaxe Python. L'exécution complète de l'interface Streamlit doit être testée sur ton ordinateur après installation des dépendances.
- Commence par tester avec les jeux d'exemple intégrés (Iris, Tips, Gapminder), puis avec une copie de tes propres fichiers.

## 5. En cas de problème

Copie le message d'erreur complet affiché dans le terminal VS Code et envoie-le-moi. Ne supprime pas les dernières lignes du message : elles indiquent généralement l'origine du problème.
