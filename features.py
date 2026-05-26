import cv2
import numpy as np
import pytesseract

# 1. Portrait Feature (Gandhi region)
def gandhi_feature(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    roi = gray[50:250, 50:250]
    return np.mean(roi) / 255


# 2. Emblem Feature
def emblem_feature(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return np.sum(edges) / edges.size


# 3. Denomination Feature
def denomination_feature(img):
    text = pytesseract.image_to_string(img)
    if "500" in text:
        return 1.0
    elif "200" in text:
        return 0.8
    elif "100" in text:
        return 0.6
    return 0.0


# 4. Security Thread Feature
def thread_feature(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return min(np.sum(edges) / 10000, 1)


# 5. Bleed Line Feature
def bleed_feature(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 100)
    return np.mean(edges) / 255