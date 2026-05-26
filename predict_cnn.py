import tensorflow as tf
import numpy as np
import cv2

# ---------------- LOAD MODEL ----------------

model = tf.keras.models.load_model("currency_cnn.h5")

# ---------------- PREDICTION FUNCTION ----------------

def predict_currency(img_path):

    img = cv2.imread(img_path)

    if img is None:
        return "Image not found"

    img = cv2.resize(img, (224,224))

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)[0][0]

    if prediction >= 0.5:
        return "REAL NOTE"
    else:
        return "FAKE NOTE"


# ---------------- TEST ----------------

print(predict_currency(
r"C:\Users\Tanisha\OneDrive\Desktop\NEW COUNTERFEIT CURRENCY\dataset\test\real\100__415.jpg"
))