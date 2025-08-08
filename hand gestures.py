import cv2
import numpy as np
import os
from PIL import Image
from matplotlib import pyplot as plt




if not os.path.exists("data"):
    os.makedirs("data/train")
    os.makedirs("data/train/01_palm")
    os.makedirs("data/train/02_fist")
    os.makedirs("data/train/03_thumbs-up")
    os.makedirs("data/train/04_thumbs-down")
    os.makedirs("data/train/05_index-right")
    os.makedirs("data/train/06_index-left")
    os.makedirs("data/train/07_no-gesture")
    os.makedirs("data/test")
    os.makedirs("data/test/01_palm")
    os.makedirs("data/test/02_fist")
    os.makedirs("data/test/03_thumbs-up")
    os.makedirs("data/test/04_thumbs-down")
    os.makedirs("data/test/05_index-right")
    os.makedirs("data/test/06_index-left")
    os.makedirs("data/test/07_no-gesture")

os.listdir('data')


os.listdir('data/train')

os.listdir('data/test')

os.listdir('data/test')

print('Enter mode:')
mode = input()

if mode == 'train':
    directory = 'data/'+mode+'/'
else:
    directory = 'data/'+mode+'/'


import cv2
import os

# Define base directory to save gesture images
directory = "gesture_data/"
mode = "Capture Mode"

# Define gesture labels and folder structure
gesture_classes = [
    "01_palm", "02_fist", "03_thumbs-up", "04_thumbs-down",
    "05_index-right", "06_index-left", "07_no-gesture"
]

# Create gesture directories if not exist
for gesture in gesture_classes:
    os.makedirs(os.path.join(directory, gesture), exist_ok=True)

# Try to open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Could not access webcam.")
    exit()

print("✅ Webcam started. Press keys 0–6 to capture gesture images, ESC to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Failed to grab frame from webcam.")
        break

    # Mirror the image for natural user experience
    frame = cv2.flip(frame, 1)

    # Count number of images already saved for each gesture
    count = {
        gesture: len(os.listdir(os.path.join(directory, gesture)))
        for gesture in gesture_classes
    }

    # Draw information on screen
    cv2.putText(frame, f"MODE: {mode}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # Show count of saved images
    y_offset = 80
    for idx, gesture in enumerate(gesture_classes):
        label = gesture.replace('-', ' ').replace('_', ' ').title()
        cv2.putText(frame, f"{label} ({idx}): {count[gesture]}", (10, y_offset + idx * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)

    # Define Region Of Interest (ROI) box for gesture
    x1 = int(0.5 * frame.shape[1])
    y1 = 10
    x2 = frame.shape[1] - 10
    y2 = int(0.5 * frame.shape[1])
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

    roi = frame[y1:y2, x1:x2]
    roi = cv2.resize(roi, (120, 120))

    # Preprocess ROI: grayscale + threshold
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, roi_thresh = cv2.threshold(roi_gray, 130, 255, cv2.THRESH_BINARY)

    # Display webcam feed and ROI
    cv2.imshow("Collecting Data", frame)
    cv2.imshow("ROI", roi_thresh)

    key = cv2.waitKey(10) & 0xFF

    if key == 27:  # ESC key to exit
        print("🚪 Exiting...")
        break
    elif ord('0') <= key <= ord('6'):
        gesture_folder = gesture_classes[key - ord('0')]
        image_path = os.path.join(directory, gesture_folder, f"{count[gesture_folder]}.jpg")
        cv2.imwrite(image_path, roi_thresh)
        print(f"📸 Saved to {image_path}")

# Release camera and destroy windows
cap.release()
cv2.destroyAllWindows()

import os
import shutil
import random

# Set seed for reproducibility
random.seed(42)

# Define source and target directories
src_root = "gesture_data"
train_root = "data/train"
test_root = "data/test"

# Create train and test directories
for category in os.listdir(src_root):
    src_folder = os.path.join(src_root, category)
    train_folder = os.path.join(train_root, category)
    test_folder = os.path.join(test_root, category)

    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(test_folder, exist_ok=True)

    images = os.listdir(src_folder)
    random.shuffle(images)

    split_idx = int(0.8 * len(images))
    train_images = images[:split_idx]
    test_images = images[split_idx:]

    # Move images to respective folders
    for img in train_images:
        shutil.copy(os.path.join(src_folder, img), os.path.join(train_folder, img))
    for img in test_images:
        shutil.copy(os.path.join(src_folder, img), os.path.join(test_folder, img))

print("✅ Data split complete: 80% training, 20% testing.")


img = Image.open('data\\train\\01_palm\\0.jpg')
plt.imshow(img)


from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D
from keras.layers import Dense, Flatten
# Step 1 - Building the CNN

# Initializing the CNN
model = Sequential()

# First convolution layer and pooling
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(120, 120, 1)))
model.add(MaxPooling2D((2, 2)))

# Second convolution layer and pooling
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))

# Third convolution layer
model.add(Conv2D(128, (3, 3), activation='relu'))

# input_shape is going to be the pooled feature maps from the previous convolution layer
model.add(MaxPooling2D((2, 2)))
# Flattening the layers
model.add(Flatten())

# Adding a fully connected layer
model.add(Dense(256, activation='relu'))
model.add(Dense(7, activation='softmax'))


# Compiling the CNN
model.compile(optimizer='adam', # Optimization routine, which tells the computer how to adjust the parameter values to minimize the loss function.
              loss='categorical_crossentropy', # Loss function, which tells us how bad our predictions are.
              metrics=['accuracy'])

from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Data generators with basic augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=False
)

# No augmentation for test set
test_datagen = ImageDataGenerator(rescale=1./255)

# Load training data
training_set = train_datagen.flow_from_directory(
    'data/train',
    target_size=(120, 120),
    batch_size=7,
    color_mode='grayscale',
    class_mode='categorical'
)

# Load testing data
test_set = test_datagen.flow_from_directory(
    'data/test',
    target_size=(120, 120),
    batch_size=7,
    color_mode='grayscale',
    class_mode='categorical'
)


history=model.fit(
        training_set,
        steps_per_epoch=125, # No of images in training set
        epochs=7,
        validation_data=test_set,
        validation_steps=50)

train_loss, train_acc = model.evaluate(training_set)


test_loss, test_acc = model.evaluate(test_set)

model.save('handrecognition_model.hdf5')
model.summary()



import matplotlib.pyplot as plt
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs = range(len(acc))

plt.plot(epochs, acc, 'r', label='Training accuracy')
plt.plot(epochs, val_acc, 'b', label='Validation accuracy')
plt.title('Training and validation accuracy')
plt.legend(loc=0)
plt.figure()
plt.show()


plt.plot(epochs, loss, 'r', label='Training loss')
plt.plot(epochs, val_loss, 'b', label='Validationloss')
plt.title('Training and validation loss')
plt.legend(loc=0)
plt.figure()



model_json = model.to_json()
with open("gesture-model.json", "w") as json_file:
    json_file.write(model_json)
model.save_weights('gesture-model.weights.h5')



import numpy as np
from keras.models import model_from_json
import operator
import cv2
import sys, os
import pyautogui
import time



json_file = open("gesture-model.json", "r")
model_json = json_file.read()
json_file.close()
loaded_model = model_from_json(model_json)
# load weights into new model
loaded_model.load_weights("gesture-model.weights.h5")
print("Loaded model from disk")



final_label = ""
action=""

vid = cv2.VideoCapture(0)
while (vid.isOpened()):

    ret, frame = vid.read()
    if ret:
        frame = cv2.flip(frame, 1)

        # Got this from collect-data.py
        # Coordinates of the ROI
        x1 = int(0.5 * frame.shape[1])
        y1 = 10
        x2 = frame.shape[1] - 10
        y2 = int(0.5 * frame.shape[1])
        # Drawing the ROI
        # The increment/decrement by 1 is to compensate for the bounding box
        cv2.rectangle(frame, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), (255, 0, 0), 3)
        # Extracting the ROI
        roi = frame[y1:y2, x1:x2]

        # Resizing the ROI so it can be fed to the model for prediction
        roi = cv2.resize(roi, (120, 120))
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, test_image = cv2.threshold(roi, 130, 255, cv2.THRESH_BINARY)
        cv2.imshow("Test Image", test_image)
        result = loaded_model.predict(test_image.reshape(1, 120, 120, 1))
        prediction = {'palm': result[0][0],
                      'fist': result[0][1],
                      'thumbs-up': result[0][2],
                      'thumbs-down': result[0][3],
                      'index-right': result[0][4],
                      'index-left': result[0][5],
                      'no-gesture': result[0][6]}
        # Sorting based on top prediction
        prediction = sorted(prediction.items(), key=operator.itemgetter(1), reverse=True)

        if (prediction[0][0] == 'palm'):
            final_label = 'palm'
            action = "PLAY/PAUSE"
            pyautogui.press('playpause', presses=1)
        elif (prediction[0][0] == 'fist'):
            final_label = 'fist'
            action = "MUTE"
            pyautogui.press('volumemute', presses=1)
        elif (prediction[0][0] == 'thumbs-up'):
            final_label = "thumbs-up"
            action = "VOLUME UP"
            pyautogui.press('volumeup', presses=1)
        elif (prediction[0][0] == "thumbs-down"):
            final_label = "thumbs-down"
            action = "VOLUME DOWN"
            pyautogui.press('volumedown', presses=1)
        elif (prediction[0][0] == "index-right"):
            final_label = "index-right"
            action = "FORWARD"
            pyautogui.press('nexttrack', presses=1)
        elif (prediction[0][0] == "index-left"):
            final_label = "index-left"
            action = "REWIND"
            pyautogui.press('prevtrack', presses=1)
        elif (prediction[0][0] == "no-gesture"):
            final_label = "no-gesture"
            action = "NO-ACTION"
        text1 = "Gesture: {}".format(final_label)
        text2 = "Action:{}".format(action)

        cv2.putText(frame, text1, (10, 120), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (255, 0, 0), 1)
        cv2.putText(frame, text2, (10, 220), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (255, 0, 0), 1)
        cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

vid.release()
cv2.destroyAllWindows()


