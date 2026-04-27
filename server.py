from flask import Flask, request, jsonify
import numpy as np
import cv2
import tensorflow as tf
import mediapipe as mp
import os

app = Flask(__name__)

# ✅ Load model
model = tf.keras.models.load_model("isl_model.h5")

# ✅ MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ✅ Labels
CATEGORIES = ["A","B","C","D","E","F","G","H","I","J","K","L","M",
              "N","O","P","Q","R","S","T","U","V","W","X","Y","Z"]

@app.route('/predict', methods=['POST'])
def predict():
    try:
        print("\n--- API HIT ---")

        # ✅ Check image
        if 'image' not in request.files:
            print("❌ No image received")
            return jsonify({"letter": ""})

        file = request.files['image']
        img_bytes = file.read()

        # Convert bytes → OpenCV image
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            print("❌ Image decode failed")
            return jsonify({"letter": ""})

        # ✅ Save ORIGINAL image
        original_path = os.path.join(os.getcwd(), "original.jpg")
        cv2.imwrite(original_path, frame)
        print("✔ Saved original:", original_path)

        # Flip (important)
        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape
        skeleton = np.zeros((h, w, 3), dtype=np.uint8)

        # Process with MediaPipe
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        if results.multi_hand_landmarks:
            print("✔ Hand detected")
            for hand_lms in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    skeleton, hand_lms, mp_hands.HAND_CONNECTIONS
                )
        else:
            print("❌ No hand detected")

        # ✅ Save skeleton image
        skeleton_path = os.path.join(os.getcwd(), "debug.jpg")
        success = cv2.imwrite(skeleton_path, skeleton)
        print("✔ Saved skeleton:", success, "|", skeleton_path)

        # ✅ Prepare input for model
        img_input = cv2.resize(skeleton, (128, 128)) / 255.0
        img_input = np.expand_dims(img_input, axis=0)

        # Prediction
        prediction = model.predict(img_input, verbose=0)
        class_idx = np.argmax(prediction)
        confidence = prediction[0][class_idx]

        print("Confidence:", confidence)

        if confidence > 0.5:
            letter = CATEGORIES[class_idx]
            print("Predicted:", letter)
            return jsonify({"letter": letter})

        return jsonify({"letter": ""})

    except Exception as e:
        print("❌ ERROR:", e)
        return jsonify({"letter": ""})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)