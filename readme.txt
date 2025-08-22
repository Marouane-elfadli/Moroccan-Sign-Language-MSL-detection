This project is a final year project (PFE) focused on developing a real-time Moroccan Sign Language (MSL)
 detection and translation system. It aims to bridge the communication gap between deaf individuals and the wider
 community by converting hand gestures into readable text. The system is implemented in Python and uses MediaPipe
 for accurate hand landmark detection, combined with machine learning models including K-Nearest Neighbors (KNN)
 and Long Short-Term Memory (LSTM) networks to classify gestures and predict corresponding letters, words, 
or phrases. The project workflow involves collecting video data, 
extracting hand landmarks, preprocessing, generating CSV files, training models, and saving them as pickle 
files for later use. The system can process live video streams from a webcam, providing real-time gesture 
recognition and translation. All project files are organized into folders for better usability: scripts/ 
for Python scripts, data/video/ for raw input videos, data/csv/ for extracted landmarks in CSV format, data/pkl/
 for trained models, and assets/ for screenshots or visualization. This project demonstrates applications of 
computer vision, deep learning, and human-computer interaction, offering an interactive and accessible tool for
 communication. It also provides visualization tools to help users understand how the system interprets gestures,
 making it suitable for educational purposes as well. Overall, this Moroccan Sign Language Detection System is a 
complete and innovative solution showcasing the practical use of Python, MediaPipe, and advanced machine learning
 techniques to improve accessibility and communication for the deaf community.