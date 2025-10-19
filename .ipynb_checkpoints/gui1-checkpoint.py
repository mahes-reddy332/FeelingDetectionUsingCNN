import cv2
import numpy as np
import os
import random
from keras.models import load_model

# Load trained model
model = load_model("model.weights.h5")

# Load Haar cascade for face detection
face_haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Folder containing your emoji images
emoji_folder = "emojis"

# Load all emoji images
emojis = []
for file in os.listdir(emoji_folder):
    if file.endswith(('.png', '.jpg', '.jpeg')):
        path = os.path.join(emoji_folder, file)
        emoji = cv2.imread(path, -1)
        emojis.append(emoji)

if not emojis:
    print("⚠️ No emoji images found in the 'emojis' folder!")
    exit()

# Define expression classes (same as in training)
expressions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_haar_cascade.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        roi_gray = gray_frame[y:y + h, x:x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        img_pixels = np.expand_dims(roi_gray, axis=0)
        img_pixels = np.expand_dims(img_pixels, axis=-1)
        img_pixels = img_pixels / 255.0

        predictions = model.predict(img_pixels)
        max_index = np.argmax(predictions[0])
        emotion = expressions[max_index]

        # Draw rectangle and emotion text
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, emotion, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Randomly pick a funny emoji for every detection
        chosen_emoji = random.choice(emojis)

        # Resize emoji to match face size
        emoji_resized = cv2.resize(chosen_emoji, (w, h))

        # Overlay emoji beside face
        y1, y2 = y, y + h
        x1 = x + w + 10
        if x1 + w < frame.shape[1]:
            frame[y1:y2, x1:x1 + w] = emoji_resized[:, :, :3]

    cv2.imshow('Funny Emoji Expression Detector', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
