import cv2
import numpy as np
import os

input_folder = "dataset/real"
output_folder = "dataset/fake"

os.makedirs(output_folder, exist_ok=True)

def degrade_image(img):

    # 1. Blur (fake printing quality)
    img = cv2.GaussianBlur(img, (5,5), 0)

    # 2. Add noise (scanner distortion)
    noise = np.random.normal(0, 15, img.shape).astype(np.uint8)
    img = cv2.add(img, noise)

    # 3. Reduce contrast (fake ink)
    img = cv2.convertScaleAbs(img, alpha=0.7, beta=10)

    # 4. Slight rotation (misalignment)
    rows, cols, _ = img.shape
    M = cv2.getRotationMatrix2D((cols/2, rows/2), 2, 1)
    img = cv2.warpAffine(img, M, (cols, rows))

    return img


count = 0

for file in os.listdir(input_folder):
    path = os.path.join(input_folder, file)
    img = cv2.imread(path)

    if img is None:
        continue

    fake = degrade_image(img)

    cv2.imwrite(os.path.join(output_folder, f"fake_{count}.jpg"), fake)
    count += 1

print("Fake dataset generated successfully ✔")