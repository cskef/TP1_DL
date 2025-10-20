TP1_DL - Travaux Pratiques Deep Learning

Fichiers principaux créés:
- train_model.py : Entraînement MNIST et sauvegarde du modèle
- app.py : API Flask pour /predict
- model_loader.py : utilitaire de chargement du modèle
- requirements.txt : dépendances

Usage rapide (depuis la racine du projet):

1) Créer et activer l'environnement virtuel (Windows PowerShell):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2) Installer les dépendances:

```powershell
C:\Users\carle\Documents\Po\TP1_DL\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

3) Entraîner rapidement (mode quick):

```powershell
C:\Users\carle\Documents\Po\TP1_DL\.venv\Scripts\python.exe train_model.py --quick
```

4) Lancer l'API Flask (après avoir créé `mnist_model.h5`):

```powershell
C:\Users\carle\Documents\Po\TP1_DL\.venv\Scripts\python.exe app.py
```

Tests rapides:
- `tests/run_tests.py` exécutera un entraînement rapide et un appel d'API en mode test.

Notes:
- L'installation de TensorFlow peut être longue. Le script `train_model.py` propose `--quick` pour des runs de validation rapides.
