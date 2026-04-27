import cv2
import mediapipe as mp
import numpy as np
import os
import time

# --- 1. THE STABILIZER (Tremor Correction) ---
class PointStabilizer:
    def __init__(self):
        self.kalman = cv2.KalmanFilter(4, 2)
        self.kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kalman.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], 
                                                 [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.01 

    def update(self, x, y):
        self.kalman.correct(np.array([[np.float32(x)], [np.float32(y)]]))
        prediction = self.kalman.predict()
        return int(prediction[0]), int(prediction[1])

# Initialize stabilizers for 2 hands (21 points each)
stabilizers = {"Left": [PointStabilizer() for _ in range(21)],
               "Right": [PointStabilizer() for _ in range(21)]}

# --- 2. MEDIAPIPE SETUP ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands_engine = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)

# --- 3. THE MISSING FUNCTION (The one causing your error) ---
def get_stabilized_skeleton(frame):
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands_engine.process(img_rgb)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    if results.multi_hand_landmarks:
        hand_depth_list = []
        for i, landmarks in enumerate(results.multi_hand_landmarks):
            avg_z = sum([lm.z for lm in landmarks.landmark]) / 21
            label = results.multi_handedness[i].classification[0].label
            hand_depth_list.append({'z': avg_z, 'label': label, 'lm': landmarks})

        hand_depth_list.sort(key=lambda x: x['z'], reverse=True)

        for hand in hand_depth_list:
            label = hand['label']
            lms = hand['lm']
            for i, lm in enumerate(lms.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                stable_x, stable_y = stabilizers[label][i].update(cx, cy)
                lm.x, lm.y = stable_x / w, stable_y / h

            color = (255, 255, 255) if label == "Right" else (160, 160, 160)
            mp_drawing.draw_landmarks(canvas, lms, mp_hands.HAND_CONNECTIONS,
                                     mp_drawing.DrawingSpec(color=color, thickness=3))
    return canvas

# --- 4. DATA COLLECTION SETTINGS ---
TARGET_LETTER = "Z"  # <--- CHANGE THIS FOR EACH LETTER
SAVE_PATH = f"ISL_Data/{TARGET_LETTER}"
if not os.path.exists(SAVE_PATH): os.makedirs(SAVE_PATH)

cap = cv2.VideoCapture(0)
img_count = 0
collecting = False

print(f"Ready! Press 'S' to Start Saving, 'Q' to Quit.")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    skeleton_canvas = get_stabilized_skeleton(frame)
    
    # UI Overlay
    status_text = f"SAVING: {img_count}" if collecting else "PAUSED"
    cv2.putText(frame, status_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow("Webcam Feed", frame)
    cv2.imshow("Skeletal Output", skeleton_canvas)

    key = cv2.waitKey(1)
    if key == ord('s'): collecting = not collecting
    if key == ord('q'): break
    
    if collecting and img_count < 500:
        img_count += 1
        cv2.imwrite(f"{SAVE_PATH}/{TARGET_LETTER}_{time.time()}.jpg", skeleton_canvas)
        time.sleep(0.05) # Collects roughly 20 images per second

cap.release()
cv2.destroyAllWindows()