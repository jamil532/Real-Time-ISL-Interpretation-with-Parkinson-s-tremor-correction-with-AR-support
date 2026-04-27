import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pyttsx3
import threading

# --- 1. INITIALIZATION ---
print("READY")  # ✅ Important for Unity to know script started

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) 
engine = pyttsx3.init()

# Hand Tracking Setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)

# Word Building Variables
current_word = ""
last_detected_letter = ""
stable_counter = 0
STABLE_THRESHOLD = 20

CATEGORIES = ["A","B","C","D","E","F","G","H","I","J","K","L","M",
              "N","O","P","Q","R","S","T","U","V","W","X","Y","Z"]

model = None

def speak(text):
    def run_speech():
        local_engine = pyttsx3.init()
        local_engine.say(text)
        local_engine.runAndWait()
    threading.Thread(target=run_speech, daemon=True).start()

# --- 2. MAIN LOOP ---
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    
    skeleton_canvas = np.zeros((h, w, 3), dtype=np.uint8)

    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(skeleton_canvas, hand_lms, mp_hands.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

        if model is not None:
            try:
                img_input = cv2.resize(skeleton_canvas, (128, 128)) / 255.0
                img_input = np.expand_dims(img_input, axis=0)

                prediction = model.predict(img_input, verbose=0)
                class_idx = np.argmax(prediction)
                confidence = prediction[0][class_idx]
                detected_letter = CATEGORIES[class_idx]

                if confidence > 0.85:
                    if detected_letter == last_detected_letter:
                        stable_counter += 1
                    else:
                        stable_counter = 0
                        last_detected_letter = detected_letter

                    if stable_counter == STABLE_THRESHOLD:
                        current_word += detected_letter

                        print(current_word, flush=True)  # ✅ SEND TO UNITY

                        speak(detected_letter)
                        stable_counter = 0

                cv2.putText(frame, f"Sign: {detected_letter} ({int(confidence*100)}%)",
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            except Exception as e:
                print(f"ERROR", flush=True)

    cv2.putText(frame, f"WORD: {current_word}", (10, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 3)

    if model is None:
        cv2.putText(frame, "PRESS 'L' TO LOAD MODEL", (150, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("ISL Interpreter", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('l') and model is None:
        try:
            model = tf.keras.models.load_model("isl_model.h5")
            print("MODEL_LOADED", flush=True)  # ✅ UNITY SIGNAL
            speak("System ready")
        except:
            print("MODEL_ERROR", flush=True)

    elif key == ord(' '):
        current_word = ""

    elif key == 13:
        if current_word:
            speak(f"The word is {current_word}")

    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()