import cv2
import numpy as np

# Load reference Gandhi image (IMPORTANT)
ref = cv2.imread("reference/gandhi.jpg", 0)

if ref is None:
    print("ERROR: Gandhi reference image missing!")

orb = cv2.ORB_create()

kp1, des1 = orb.detectAndCompute(ref, None)

bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def gandhi_feature(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    kp2, des2 = orb.detectAndCompute(gray, None)

    if des2 is None:
        return 0.0

    matches = bf.match(des1, des2)

    matches = sorted(matches, key=lambda x: x.distance)

    # similarity score
    score = len(matches) / 50.0

    if score > 1:
        score = 1.0

    return round(score, 2)