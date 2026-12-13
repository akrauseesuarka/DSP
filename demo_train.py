#demo_train.py - a TINY training run (about a minute on CPU) so you can see the training loop work
#without downloading EMNIST / the full HASYv2.     python demo_train.py
#it trains the same CNN (common.py) on the labeled crops of my own handwriting in samples/ plus one HASYv2 image
#per class from data_sample/. this is NOT the real model (training.py trains on ~230k images, see README),
#it only demonstrates data prep -> CNN -> loss going down -> accuracy on held-out samples.

#What to paste into your command line:
#
#   pip install opencv-python numpy
#   python demo.py [image]      (default: handwrittenequations.png)
###demo_train.py - a TINY training run (about a minute on CPU) so you can see the training loop work
#without downloading EMNIST / the full HASYv2.     python demo_train.py
#it trains the same CNN (common.py) on the labeled crops of my own handwriting in samples/ plus one HASYv2 image
#per class from data_sample/. this is NOT the real model (training.py trains on ~230k images, see README),
#it only demonstrates data prep -> CNN -> loss going down -> accuracy on held-out samples.
import os
import json
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

from common import CNN, to_mnist_style

EPOCHS = 15
REPEAT_MINE, REPEAT_HASY = 10, 3      #small data, so each image is shown several times per epoch

latex_map = {int(k): v for k, v in json.load(open("classes.json")).items()}
name_to_id = {}
for k, v in latex_map.items():
    name_to_id.setdefault(v, k)

mine_x, mine_y = [], []
for folder in sorted(os.listdir(".")):                     #samples/, samplesp/, samplesi/ ...
    lf = os.path.join(folder, "labels.json")
    if folder.startswith("samples") and os.path.isfile(lf):
        for fname, name in sorted(json.load(open(lf)).items()):
            if name in name_to_id:
                mine_x.append(np.array(to_mnist_style(Image.open(os.path.join(folder, fname)).convert("L"))))
                mine_y.append(name_to_id[name])

hasy_x, hasy_y = [], []
csv = "data_sample/HASYv2/hasy-data-labels.csv"
if os.path.exists(csv):
    import pandas as pd
    for _, r in pd.read_csv(csv, dtype={"latex": str}).iterrows():
        if r["latex"] in name_to_id:        #(alphanumeric HASY classes are skipped, EMNIST covers those)
            im = Image.open(os.path.join("data_sample", "HASYv2", r["path"])).convert("L")
            hasy_x.append(np.array(to_mnist_style(ImageOps.invert(im))))
            hasy_y.append(name_to_id[r["latex"]])

hold = [i for i in range(len(mine_x)) if i % 5 == 4]       #every 5th of my samples is held out for the accuracy check
train_idx = [i for i in range(len(mine_x)) if i % 5 != 4]
Xtr = [mine_x[i] for i in train_idx] * REPEAT_MINE + hasy_x * REPEAT_HASY
Ytr = [mine_y[i] for i in train_idx] * REPEAT_MINE + hasy_y * REPEAT_HASY
print(f"training images: {len(Xtr)} ({len(train_idx)} of mine, {len(hasy_x)} HASY) | held out: {len(hold)}")


def to_tensor(arrs):
    return (torch.from_numpy(np.stack(arrs)).float().div(255).unsqueeze(1) - 0.5) / 0.5


X, Y = to_tensor(Xtr), torch.tensor(Ytr)
model = CNN(num_classes=len(latex_map))
opt = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(EPOCHS):
    model.train()
    order = torch.randperm(len(X))
    total = 0.0
    for s in range(0, len(X), 32):
        idx = order[s:s + 32]
        xb = X[idx]
        dx, dy = np.random.randint(-2, 3, 2)                 #tiny random shift as augmentation
        xb = torch.roll(xb, shifts=(int(dy), int(dx)), dims=(2, 3))
        opt.zero_grad()
        loss = loss_fn(model(xb), Y[idx])
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    msg = f"epoch {epoch + 1:2d}  loss {total / len(X):.3f}"
    if hold:
        model.eval()
        with torch.no_grad():
            pred = model(to_tensor([mine_x[i] for i in hold])).argmax(1)
        acc = (pred == torch.tensor([mine_y[i] for i in hold])).float().mean().item()
        msg += f"   held-out accuracy on my handwriting {100 * acc:.0f}%"
    print(msg)

torch.save(model.state_dict(), "demo_cnn.pth")
print("saved demo_cnn.pth (a toy model, the real one is cnn_model.pth)")

import os
import json
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

from common import CNN, to_mnist_style

EPOCHS = 15
REPEAT_MINE, REPEAT_HASY = 10, 3      #small data, so each image is shown several times per epoch

latex_map = {int(k): v for k, v in json.load(open("classes.json")).items()}
name_to_id = {}
for k, v in latex_map.items():
    name_to_id.setdefault(v, k)

mine_x, mine_y = [], []
labels = json.load(open("samples/labels.json"))
for fname, name in sorted(labels.items()):
    if name in name_to_id:
        mine_x.append(np.array(to_mnist_style(Image.open(os.path.join("samples", fname)).convert("L"))))
        mine_y.append(name_to_id[name])

hasy_x, hasy_y = [], []
csv = "data_sample/HASYv2/hasy-data-labels.csv"
if os.path.exists(csv):
    import pandas as pd
    for _, r in pd.read_csv(csv, dtype={"latex": str}).iterrows():
        if r["latex"] in name_to_id:        #(alphanumeric HASY classes are skipped, EMNIST covers those)
            im = Image.open(os.path.join("data_sample", "HASYv2", r["path"])).convert("L")
            hasy_x.append(np.array(to_mnist_style(ImageOps.invert(im))))
            hasy_y.append(name_to_id[r["latex"]])

hold = [i for i in range(len(mine_x)) if i % 5 == 4]       #every 5th of my samples is held out for the accuracy check
train_idx = [i for i in range(len(mine_x)) if i % 5 != 4]
Xtr = [mine_x[i] for i in train_idx] * REPEAT_MINE + hasy_x * REPEAT_HASY
Ytr = [mine_y[i] for i in train_idx] * REPEAT_MINE + hasy_y * REPEAT_HASY
print(f"training images: {len(Xtr)} ({len(train_idx)} of mine, {len(hasy_x)} HASY) | held out: {len(hold)}")


def to_tensor(arrs):
    return (torch.from_numpy(np.stack(arrs)).float().div(255).unsqueeze(1) - 0.5) / 0.5


X, Y = to_tensor(Xtr), torch.tensor(Ytr)
model = CNN(num_classes=len(latex_map))
opt = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(EPOCHS):
    model.train()
    order = torch.randperm(len(X))
    total = 0.0
    for s in range(0, len(X), 32):
        idx = order[s:s + 32]
        xb = X[idx]
        dx, dy = np.random.randint(-2, 3, 2)                 #tiny random shift as augmentation
        xb = torch.roll(xb, shifts=(int(dy), int(dx)), dims=(2, 3))
        opt.zero_grad()
        loss = loss_fn(model(xb), Y[idx])
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    msg = f"epoch {epoch + 1:2d}  loss {total / len(X):.3f}"
    if hold:
        model.eval()
        with torch.no_grad():
            pred = model(to_tensor([mine_x[i] for i in hold])).argmax(1)
        acc = (pred == torch.tensor([mine_y[i] for i in hold])).float().mean().item()
        msg += f"   held-out accuracy on my handwriting {100 * acc:.0f}%"
    print(msg)

torch.save(model.state_dict(), "demo_cnn.pth")
print("saved demo_cnn.pth (a toy model, the real one is cnn_model.pth)")