import tkinter as tk
from tkinter import *
import cv2
from PIL import Image, ImageTk
import numpy as np
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
import os
import random

# ----------------------------
# Build the emotion detection model
# ----------------------------
emotion_model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Dropout(0.25),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Dropout(0.25),
    Flatten(),
    Dense(1024, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')
])
emotion_model.load_weights('model.weights.h5')  # make sure model.h5 is in the same folder

cv2.ocl.setUseOpenCL(False)

# ----------------------------
# Emotion and emoji mappings
# ----------------------------
emotion_dict = {
    0: "Angry",
    1: "Disgusted",
    2: "Fearful",
    3: "Happy",
    4: "Neutral",
    5: "Sad",
    6: "Surprised"
}

emoji_dist = {
    0: "./emojis/angry",
    1: "./emojis/disgusted",
    2: "./emojis/fearful",
    3: "./emojis/happy",
    4: "./emojis/neutral",
    5: "./emojis/sad",
    6: "./emojis/surprised"
}

# ----------------------------
# Helper functions
# ----------------------------
def get_random_emoji(emotion_index):
    """Pick a random emoji/meme image from the folder for a given emotion."""
    folder = emoji_dist.get(emotion_index, "./emojis/neutral")
    if not os.path.exists(folder):
        return None
    images = [f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not images:
        return None
    img_path = os.path.join(folder, random.choice(images))
    return img_path


# ----------------------------
# Global variables
# ----------------------------
last_frame = np.zeros((480, 640, 3), dtype=np.uint8)
show_text = [4]  # Default Neutral
cap = cv2.VideoCapture(0)  # Open webcam

# ----------------------------
# Video capture and emotion detection
# ----------------------------
def show_vid():
    flag, frame = cap.read()
    if not flag:
        print("Error: Cannot read from webcam.")
        root.after(10, show_vid)
        return

    frame = cv2.resize(frame, (600, 500))
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bounding_box = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = bounding_box.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y-50), (x+w, y+h+10), (255, 0, 0), 2)
        roi_gray = gray_frame[y:y+h, x:x+w]
        cropped_img = cv2.resize(roi_gray, (48, 48))
        cropped_img = np.expand_dims(cropped_img, axis=-1)
        cropped_img = np.expand_dims(cropped_img, axis=0)
        cropped_img = cropped_img / 255.0
        prediction = emotion_model.predict(cropped_img, verbose=0)
        maxindex = int(np.argmax(prediction))
        show_text[0] = maxindex
        cv2.putText(frame, emotion_dict[maxindex], (x+20, y-60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

    global last_frame
    last_frame = frame.copy()
    pic = cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(pic)
    imgtk = ImageTk.PhotoImage(image=img)
    lmain.imgtk = imgtk
    lmain.configure(image=imgtk)
    lmain.after(10, show_vid)

# ----------------------------
# Emoji display
# ----------------------------
def show_emoji():
    try:
        random_emoji_path = get_random_emoji(show_text[0])
        if random_emoji_path:
            frame2 = cv2.imread(random_emoji_path)
            frame2 = cv2.resize(frame2, (250, 250))
            frame2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)
            img2 = Image.fromarray(frame2)
            imgtk2 = ImageTk.PhotoImage(image=img2)
            lmain2.imgtk2 = imgtk2
            lmain2.configure(image=imgtk2)
            lmain3.configure(text=emotion_dict[show_text[0]], font=('arial', 45, 'bold'))
    except Exception as e:
        print("Error in show_emoji:", e)
    lmain2.after(2000, show_emoji)  # Update emoji every 2 seconds

# ----------------------------
# GUI Setup
# ----------------------------
root = tk.Tk()
root.title("Photo To Emoji")
root.geometry("1400x900+100+10")
root.configure(bg='black')

heading = Label(root, text="Photo to Emoji", pady=20,
                font=('arial', 45, 'bold'), bg='black', fg='#CDCDCD')
heading.pack()

lmain = tk.Label(master=root, padx=50, bd=10)
lmain.place(x=50, y=250)

lmain3 = tk.Label(master=root, bd=10, fg="#CDCDCD", bg='black')
lmain3.place(x=960, y=250)

lmain2 = tk.Label(master=root, bd=10)
lmain2.place(x=900, y=350)

exitbutton = Button(root, text='Quit', fg="red", command=root.destroy,
                    font=('arial', 25, 'bold'))
exitbutton.pack(side=BOTTOM)

# ----------------------------
# Start video and emoji loops
# ----------------------------
show_vid()
show_emoji()
root.mainloop()

# ----------------------------
# Release camera on exit
# ----------------------------
cap.release()
