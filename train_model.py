import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# 1. LOAD DATA
DATA_DIR = "ISL_Data"
CATEGORIES = sorted(os.listdir(DATA_DIR)) # A, B, C...
IMG_SIZE = 128 # We resize to 128x128 to speed up training

data = []
labels = []

print("Loading images... this may take a minute.")
for category in CATEGORIES:
    path = os.path.join(DATA_DIR, category)
    class_num = CATEGORIES.index(category)
    for img in os.listdir(path):
        try:
            img_array = cv2.imread(os.path.join(path, img))
            new_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
            data.append(new_array)
            labels.append(class_num)
        except Exception as e:
            pass

# Normalize data (converts pixel values 0-255 to 0-1 for faster math)
X = np.array(data) / 255.0
y = np.array(labels)

# Split into Training (80%) and Testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
y_train = to_categorical(y_train, num_classes=len(CATEGORIES))
y_test = to_categorical(y_test, num_classes=len(CATEGORIES))

# 2. DESIGN THE BRAIN (CNN)
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5), # Prevents the model from "cheating" by memorizing noise
    Dense(len(CATEGORIES), activation='softmax') # The final decision layer
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 3. START TRAINING
print("Training started...")
model.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test))

# 4. SAVE THE BRAIN
model.save("isl_model.h5")
print("Model saved as isl_model.h5!")