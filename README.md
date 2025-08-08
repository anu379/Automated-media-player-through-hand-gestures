# Hand Gesture Recognition Web App 🎯

A real-time **hand gesture recognition** application that allows users to control a media player using just hand gestures. Built with **OpenCV**, **Keras**, **Streamlit**, and **PyAutoGUI**, this project provides a touch-free, remote-free way to interact with your system using your webcam.

---

## 📌 Features

* 🎥 **Real-Time Gesture Detection** using your device camera
* ✋ **Gesture-to-Action Mapping** for media control:

  * ✋ Palm → Play/Pause
  * ✊ Fist → Mute
  * 👍 Thumbs Up → Volume Up
  * 👎 Thumbs Down → Volume Down
  * 👉 Index Right → Next Track / Forward
  * 👈 Index Left → Previous Track / Rewind
* 🖥 **Interactive Streamlit Web Interface**
* ⚡ Fast & Efficient with immediate response time
* 📂 Trained on custom dataset using **CNN**

---

## 🛠️ Tech Stack

* **Python**
* **OpenCV** – Image processing & real-time video capture
* **Keras** – CNN model training & prediction
* **Streamlit** – Web-based interface
* **PyAutoGUI** – Simulates keyboard controls
* **NumPy** – Array operations


---

## 🚀 Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/hand-gesture-recognition.git
cd hand-gesture-recognition
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

**requirements.txt** should include:

```
opencv-python
numpy
streamlit
pyautogui
tensorflow
keras
```

### 3️⃣ Run the Web App

```bash
streamlit run app.py
```

### 4️⃣ Train the Model (Optional)

If you want to retrain the model with your own dataset:

```bash
python train_model.py
```

---

## 🎮 How It Works

1. Open the **Gesture Control Page** in the Streamlit app
2. Click **Start Web Camera**
3. Perform one of the supported gestures in the **ROI box** shown on screen
4. The app detects the gesture → maps it to a media control action → executes the command

---

## 📊 Model Details

* Architecture: **3 Convolutional Layers + MaxPooling**
* Activation: **ReLU** for hidden layers, **Softmax** for output
* Loss: **Categorical Crossentropy**
* Optimizer: **Adam**
* Trained for **7 epochs** on grayscale hand gesture images

---

📬 Contact
If you have any queries, suggestions, or feedback regarding this project, feel free to reach out:
Github: https://github.com/anu379
