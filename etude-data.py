import pandas as pd
import matplotlib.pyplot as plt
import os
import glob

# Dossier contenant les fichiers CSV
input_folder = "hand_movements_data"  # Dossier avec les fichiers CSV
pkl_folder = "pkl_files"  # Dossier pour sauvegarder les fichiers .pkl
output_combined_pkl = "combined_movement.pkl"  # Fichier .pkl combiné

# Créer le dossier pour les fichiers .pkl si nécessaire
os.makedirs(pkl_folder, exist_ok=True)

# Convertir chaque fichier CSV en un fichier .pkl
def convert_csv_to_pkl(folder, output_folder):
    # Lister tous les fichiers CSV dans le dossier
    csv_files = glob.glob(os.path.join(folder, "*.csv"))

    # Vérifier si des fichiers ont été trouvés
    if not csv_files:
        raise ValueError(f"Aucun fichier CSV trouvé dans le dossier '{folder}'. Vérifiez le chemin du dossier.")

    # Convertir chaque fichier CSV en .pkl
    pkl_files = []
    for file in csv_files:
        df = pd.read_csv(file)
        pkl_file = os.path.join(output_folder, os.path.basename(file).replace(".csv", ".pkl"))
        df.to_pickle(pkl_file)
        pkl_files.append(pkl_file)
        print(f"Fichier '{file}' converti en '{pkl_file}'.")

    return pkl_files

# Combiner tous les fichiers .pkl en un seul DataFrame
def combine_pkl_files(pkl_files, output_file):
    combined_df = pd.concat((pd.read_pickle(file) for file in pkl_files), ignore_index=True)
    combined_df.to_pickle(output_file)
    print(f"Tous les fichiers .pkl ont été combinés dans '{output_file}'.")
    return combined_df

# Visualiser tous les mouvements des mains avec matplotlib
def visualize_all_movements(df):
    # Sélectionner les colonnes x, y, z pour un landmark spécifique (par exemple, le bout de l'index)
    landmark_index = 8  # Index du bout de l'index (HandLandmark.INDEX_FINGER_TIP)
    x_col = f"hand_{landmark_index}_x"
    y_col = f"hand_{landmark_index}_y"
    z_col = f"hand_{landmark_index}_z"

    # Vérifier si les colonnes existent dans le DataFrame
    if not all(col in df.columns for col in [x_col, y_col, z_col]):
        raise ValueError(f"Les colonnes {x_col}, {y_col}, ou {z_col} n'existent pas dans le DataFrame.")

    # Tracer les trajectoires en 2D (x et y)
    plt.figure(figsize=(10, 6))
    plt.scatter(df[x_col], df[y_col], c=df.index, cmap="viridis", alpha=0.5)
    plt.colorbar(label="Frame Index")
    plt.xlabel("Position X")
    plt.ylabel("Position Y")
    plt.title("Trajectoire du bout de l'index (X et Y) pour tous les mouvements")
    plt.show()  # Afficher le diagramme 2D

    # Tracer les trajectoires en 3D (x, y et z)
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(df[x_col], df[y_col], df[z_col], c=df.index, cmap="viridis", alpha=0.5)
    ax.set_xlabel("Position X")
    ax.set_ylabel("Position Y")
    ax.set_zlabel("Position Z")
    ax.set_title("Trajectoire du bout de l'index (X, Y et Z) pour tous les mouvements")
    plt.show()  # Afficher le diagramme 3D

# Fonction principale
def main():
    try:
        # Convertir les fichiers CSV en .pkl
        pkl_files = convert_csv_to_pkl(input_folder, pkl_folder)

        # Combiner tous les fichiers .pkl en un seul DataFrame
        combined_df = combine_pkl_files(pkl_files, output_combined_pkl)

        # Visualiser tous les mouvements
        visualize_all_movements(combined_df)

    except Exception as e:
        print(f"Une erreur s'est produite : {e}")

if __name__ == "__main__":
    main()