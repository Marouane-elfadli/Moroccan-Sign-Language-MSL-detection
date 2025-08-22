import cv2
import mediapipe as mp
import pandas as pd
import os

# Initialisation de Mediapipe pour la détection des mains
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)  # Détecter jusqu'à 2 mains

# Dossier contenant les vidéos
video_folder = "video"
output_folder = "hand_movements_data"

# Création du dossier de sortie s'il n'existe pas
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Création d'un DataFrame pour stocker les données des landmarks des mains
columns = [f"hand_{i}_{axis}" for i in range(21) for axis in ["x", "y", "z"]]

# Fonction pour traiter une vidéo et générer un fichier CSV
def process_video(video_path, output_csv_path):
    # Initialisation de la capture vidéo
    cap = cv2.VideoCapture(video_path)
    recorded_data = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Conversion de l'image en RGB pour Mediapipe
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False

        # Détection des mains
        results = hands.process(image)

        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Dessiner les landmarks des mains sur l'image
                mp.solutions.drawing_utils.draw_landmarks(
                    image, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

                # Extraire les coordonnées des landmarks
                landmarks = []
                for landmark in hand_landmarks.landmark:
                    landmarks.extend([landmark.x, landmark.y, landmark.z])

                # Enregistrer les données
                recorded_data.append(landmarks)

        # Afficher l'image en temps réel
        cv2.imshow("Sign Language Tracking", image)

        # Quitter avec la touche 'q'
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    # Libérer les ressources
    cap.release()
    cv2.destroyAllWindows()

    # Sauvegarder les données dans un fichier CSV
    if recorded_data:
        df = pd.DataFrame(recorded_data, columns=columns)
        df.to_csv(output_csv_path, index=False)
        print(f"Données sauvegardées dans '{output_csv_path}'.")

# Parcourir les fichiers vidéo dans le dossier
for video_file in os.listdir(video_folder):
    if video_file.endswith((".mp4", ".avi", ".mov")):  # Ajouter d'autres formats si nécessaire
        video_path = os.path.join(video_folder, video_file)
        output_csv_path = os.path.join(output_folder, f"{os.path.splitext(video_file)[0]}.csv")
        print(f"Traitement de la vidéo : {video_file}")
        process_video(video_path, output_csv_path)

print("Traitement de toutes les vidéos terminé.")