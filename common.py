#common.py
#everything training.py and segmentation.py BOTH need lives here so the two files can never drift apart
#(a mismatched crop function between training and inference was silently wrecking predictions)

import random
import numpy as np
import cv2
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from skimage.morphology import skeletonize


#EMNIST mapping(classes 0 to 46)
EMNIST_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"

#EMNIST "balanced" merges upper/lowercase for these letters, so the label is always the uppercase one.
#in math these are almost always lowercase variables (x, y, z, ...) so we display them lowercase
MERGED_CASE = set("CIJKLMOPSUVWXYZ")


def emnist_latex_map():
    return {idx: (c.lower() if c in MERGED_CASE else c) for idx, c in enumerate(EMNIST_CHARS)}


class CNN(nn.Module):
    def __init__(self, num_classes):
        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


CANON_SIZE = 80     #glyphs are skeletonized at this size so thin details survive
CANON_STROKE = 9    #pen width (out of those 80px) every glyph gets redrawn with, about 2px once shrunk to 28x28


def to_mnist_style(pil_img):
    #input: white stroke on black background (any size, any pen thickness)
    #output: 28x28, glyph fit inside a 20x20 box (aspect ratio kept) and centered
    #the stroke is reduced to its centerline and redrawn with ONE fixed pen width, so EMNIST (thick pencil),
    #HASY (thin line) and your own pen all look the same to the CNN (it can't use thickness as a shortcut anymore)
    arr = np.array(pil_img.convert('L'))
    ys, xs = np.where(arr > 30)
    if len(xs) == 0:
        return Image.new('L', (28, 28))
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = arr.shape

    s = CANON_SIZE/max(h, w)
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    big = cv2.resize(arr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)
    big = np.pad(big, 8)    #room so the skeleton/thickening never touches the border
    skel = skeletonize(big > 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CANON_STROKE, CANON_STROKE))
    thick = cv2.dilate(skel.astype(np.uint8) * 255, kernel)

    ys, xs = np.where(thick > 0)
    if len(xs) == 0:
        return Image.new('L', (28, 28))
    thick = thick[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = thick.shape
    s = 20/max(h, w)
    small = cv2.resize(thick, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), np.uint8)
    h, w = small.shape
    y0, x0 = (28 - h) // 2, (28 - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = small
    return Image.fromarray(canvas)


class RandomThickness:
    #randomly thickens or thins the strokes, real pens/markers/photos are never the same width as EMNIST
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        arr = np.array(img)
        k = np.ones((2, 2), np.uint8)
        arr = cv2.dilate(arr, k) if random.random() < 0.5 else cv2.erode(arr, k)
        return Image.fromarray(arr)


to_tensor_norm = transforms.Compose([transforms.ToTensor(),
                                     transforms.Normalize((0.5,), (0.5,))])