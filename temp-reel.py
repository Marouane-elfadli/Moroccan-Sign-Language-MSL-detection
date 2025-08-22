import cv2
import mediapipe as mp
import numpy as np
import joblib
# Importer notre module d'étiquettes de mouvements
from movement_labels import get_movement_name

# Chargement du modèle KNN
model = joblib.load("knn_model.pkl")

# Initialisation de MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=2,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Webcam,,,
cap = cv2.VideoCapture(0)
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Miroir
    frame = cv2.flip(frame, 1)
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Extraire les coordonnées x, y, z de chaque point de la main
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            # Convertir en array et prédire
            landmarks_np = np.array(landmarks).reshape(1, -1)
            prediction = model.predict(landmarks_np)[0]

            # Obtenir le nom descriptif du mouvement
            movement_name = get_movement_name(prediction)

            # Dessin des landmarks et affichage du nom du mouvement
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            cv2.putText(frame, f'Mouvement: {movement_name}', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Reconnaissance Gestuelle (KNN)', frame)
    if cv2.waitKey(1) & 0xFF == 27:  # Appuie sur ESC pour quitter
        break

cap.release()
cv2.destroyAllWindows()