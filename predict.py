import cv2
import joblib
from features import *

model = joblib.load("currency_model.pkl")

def predict(img_path):

    img = cv2.imread(img_path)

    if img is None:
        return "ERROR: Image not found or invalid path"

    features = [[
        gandhi_feature(img),
        emblem_feature(img),
        denomination_feature(img),
        thread_feature(img),
        bleed_feature(img)
    ]]

    result = model.predict(features)[0]

    return "REAL" if result == 1 else "FAKE"


print(predict("dataset/real/fake_2.jpg"))