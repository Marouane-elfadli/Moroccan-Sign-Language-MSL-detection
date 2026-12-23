import os
import pickle
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Ton dossier de fichiers .pkl
DATA_DIR = "pkl_files"

X = []
y = []

for file in os.listdir(DATA_DIR):
    if file.endswith(".pkl"):
        label = file.split(".")[0]  # Exemple : '53' → label = '53'
        file_path = os.path.join(DATA_DIR, file)

        with open(file_path, 'rb') as f:
            data = pickle.load(f)

            #  Si le fichier est un DataFrame, on convertit en numpy
            if hasattr(data, "values"):
                data = data.values

            #  Vérifie que c’est bien un tableau 2D ou 1D
            if len(data.shape) == 2:  # ex: (nombre d'images, 63)
                rows = data  # on garde toutes les images de la vidéo
            elif len(data.shape) == 1:
                rows = [data]
            else:
                continue  # on ignore les formats bizarres

            X.extend(rows)
            y.extend([label] * len(rows))

# Entraînement KNN
X = np.array(X)
y = np.array(y)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X, y)

# Sauvegarde du modèle entraîné
joblib.dump(knn, "knn_model.pkl")

print(" Modèle KNN entraîné et sauvegardé.")
