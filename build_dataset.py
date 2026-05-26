import os
import cv2
import numpy as np
from features import *

X = []
y = []

print("Starting dataset build...")

def process_folder(folder, label):

    print("Checking folder:", folder)

    if not os.path.exists(folder):
        print("❌ Folder missing:", folder)
        return

    files = os.listdir(folder)
    print("Total files:", len(files))

    for file in files:

        print("Processing:", file)

        if not file.lower().endswith((".jpg", ".png", ".jpeg")):
            print("Skipping non-image:", file)
            continue

        path = os.path.join(folder, file)
        img = cv2.imread(path)

        if img is None:
            print("Cannot read image:", file)
            continue

        features = [
            gandhi_feature(img),
            emblem_feature(img),
            denomination_feature(img),
            thread_feature(img),
            bleed_feature(img)
        ]

        X.append(features)
        y.append(label)


process_folder("dataset/real", 1)
process_folder("dataset/fake", 0)

print("Final samples:", len(X))

if len(X) == 0:
    print("❌ No data collected! Check dataset.")
else:
    np.save("X.npy", X)
    np.save("y.npy", y)
    print("Dataset saved ✔")