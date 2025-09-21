import sys
from PyQt6.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QLabel, QFileDialog, QHBoxLayout
from PyQt6.QtGui import QPixmap, QImage
from PyQt6.QtCore import Qt
import os

import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load the pre-trained model (assuming it's saved as skin_cancer_model.h5)
# If the model is not available, this will raise an error, but we are assuming it is.
try:
    model = tf.keras.models.load_model('skin_cancer_model.h5')
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}. Using dummy prediction.")
    model = None

# Class names (must match the order during training)
CLASS_NAMES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
IMG_HEIGHT = 224
IMG_WIDTH = 224

def predict_image(image_path):
    if model is None:
        # Fallback to dummy prediction if model failed to load
        dummy_classes = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
        import random
        predicted_class = random.choice(dummy_classes)
        return f"Predicted Class: {predicted_class} (Dummy Prediction - Model not loaded)"

    img = image.load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions[0])
    predicted_class_name = CLASS_NAMES[predicted_class_index]
    confidence = predictions[0][predicted_class_index] * 100

    return f"Predicted Class: {predicted_class_name} (Confidence: {confidence:.2f}%)"
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Skin Cancer Classification - Eng. Ayman Qais")
        self.setGeometry(100, 100, 800, 600)
        self.init_ui()

    def init_ui(self):
        main_layout = QVBoxLayout()

        # Title
        title_label = QLabel("<h1>Skin Cancer Classification</h1>")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(title_label)

        # Image display area
        self.image_label = QLabel("Select an image to classify")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setFixedSize(400, 400)
        self.image_label.setStyleSheet("border: 2px solid gray; background-color: lightgray;")
        main_layout.addWidget(self.image_label)

        # Prediction result area
        self.prediction_label = QLabel("Prediction will appear here.")
        self.prediction_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.prediction_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        main_layout.addWidget(self.prediction_label)

        # Buttons layout
        buttons_layout = QHBoxLayout()
        self.select_button = QPushButton("Select Image")
        self.select_button.clicked.connect(self.select_image)
        buttons_layout.addWidget(self.select_button)

        main_layout.addLayout(buttons_layout)

        self.setLayout(main_layout)

    def select_image(self):
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(self, "Select Image", "", "Image Files (*.png *.jpg *.jpeg)")

        if file_path:
            pixmap = QPixmap(file_path)
            if not pixmap.isNull():
                # Scale image to fit the label while maintaining aspect ratio
                scaled_pixmap = pixmap.scaled(self.image_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                self.image_label.setPixmap(scaled_pixmap)
                self.image_label.setText("") # Clear text if image is loaded

                # Get prediction (dummy for now)
                prediction = predict_image(file_path) # استخدام دالة التنبؤ الحقيقية
                self.prediction_label.setText(prediction)
            else:
                self.image_label.setText("Could not load image.")
                self.prediction_label.setText("Error: Invalid image file.")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
