#demo.py - the quickest thing to run (no trained model, no PyTorch needed)
#   pip install opencv-python numpy
#   python demo.py [image]      (default: handwrittenequations.png)
#shows the signal-processing front end of the project:
#   2D FFT spectrum -> Gaussian low-pass illumination flattening -> Otsu threshold -> symbol boxes
import sys
import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "handwrittenequations.png"
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if img is None:
    sys.exit(f"cannot read {path}")

spec = 20 * np.log(np.abs(np.fft.fftshift(np.fft.fft2(img))) + 1)
cv2.imwrite("demo_fft_spectrum.png", cv2.normalize(spec, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U))

bg = cv2.GaussianBlur(img, (0, 0), 25)             #low-pass filter = estimate of the lighting
flat = cv2.divide(img, bg, scale=255)              #divide it out
_, bw = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
cv2.imwrite("demo_binarized.png", bw)

cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
out, n = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 0
for c in cnts:
    x, y, w, h = cv2.boundingRect(c)
    if w * h >= 15:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 1)
        n += 1
cv2.imwrite("demo_boxes.png", out)
print(f"found {n} symbol boxes. wrote demo_fft_spectrum.png, demo_binarized.png, demo_boxes.png")