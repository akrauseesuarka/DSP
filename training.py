#training.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
#(we used to use ConcatDataset + DataLoader to combine EMNIST and HASYv2, now we just concatenate the
# preprocessed arrays ourselves, it is way faster since nothing is decoded/transformed per image anymore)

import os
import re
import math
import time
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from common import CNN, to_mnist_style, emnist_latex_map


import ssl
ssl._create_default_https_context = ssl._create_unverified_context


EPOCHS= 10
BATCH_SIZE= 128
VAL_FRACTION= 0.1
CACHE= 'cache.npz'   #DELETE this file if you ever change the HASY filtering or to_mnist_style
#your own labeled handwriting (made by samples.py / samplesp.py / samplesi.py), optional: every folder called samples*/ that has a labels.json is used
MY_REPEAT= 40        #you only have a few of these vs 200k from the datasets, so each one is shown this many times per epoch


#HASYv2 has digits/letters that EMNIST already covers (the model would have to pick between
#two labels for the same glyph) plus decorative junk, so we throw those out
JUNK= re.compile(r'female|male|blacktriangle|mathds|mathcal|mathbb|mathfrak|mathscr|mathbf')

def keep_symbol(latex):
    latex= str(latex)
    if re.fullmatch(r'[A-Za-z0-9]', latex):
        return False
    if JUNK.search(latex):
        return False
    return True


class HASYv2(Dataset):
    def __init__(self, csv_file, img_dir, transform= None, min_samples= 30):
        self.annotations= pd.read_csv(csv_file, dtype= {'latex': str})
        print("hasyv2 csv columns", self.annotations.columns.tolist())

        #drop alphanumerics + junk
        keep= self.annotations['latex'].apply(keep_symbol)
        self.annotations= self.annotations[keep]

        #drop super rare classes, there isn't enough data to learn them anyway
        counts= self.annotations['symbol_id'].value_counts()
        common_ids= counts[counts >= min_samples].index
        self.annotations= self.annotations[self.annotations['symbol_id'].isin(common_ids)].reset_index(drop= True)

        mapped_ids, unique_symbols= pd.factorize(self.annotations['symbol_id'])
        self.annotations['mappedd_label']= mapped_ids+47
        self.num_classes= len(unique_symbols)

        #label -> latex string, this gets saved to classes.json so inference uses the EXACT same mapping
        self.class_latex= self.annotations.groupby('mappedd_label')['latex'].first().to_dict()

        self.paths= self.annotations['path'].tolist()
        self.labels= self.annotations['mappedd_label'].astype(int).tolist()
        self.img_dir= img_dir
        self.transform= transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_path= os.path.join(self.img_dir, self.paths[idx])
        image= Image.open(img_path).convert('L')

        label= self.labels[idx]

        if self.transform:
            image= self.transform(image)

        return image, label


#transforms and dataset setup
#every glyph (EMNIST, HASY and the crops at inference time) ends up white-on-black, 28x28, glyph in a centered 20x20 box
def emnist_prep(im):
    #torchvision's EMNIST is stored transposed, flip it upright first
    return to_mnist_style(im.transpose(Image.Transpose.TRANSPOSE))

def hasy_prep(im):
    #HASY is black-on-white, EMNIST and our segmented crops are white-on-black
    return to_mnist_style(ImageOps.invert(im))


#the slow part (decoding ~100k pngs + centering every image) only happens ONCE, then it is cached in cache.npz
if os.path.exists(CACHE):
    print(f"loading preprocessed data from {CACHE}")
    d= np.load(CACHE)
    x_all, y_all= d['x'], d['y']
    latex_map= {int(k): v for k, v in json.loads(str(d['latex_json'])).items()}
else:
    print("first run: preprocessing everything (a few minutes, only happens once)")

    #need to use the specifiedd names for these^v
    traindata= torchvision.datasets.EMNIST(
        root= "./data",
        split= "balanced",
        train= True,
        download= True
    )
    x_e= []
    for i, a in enumerate(traindata.data.numpy()):
        x_e.append(np.array(emnist_prep(Image.fromarray(a))))
        if i % 20000 == 0:
            print(f"  emnist {i}/{len(traindata)}")
    x_e= np.stack(x_e)
    y_e= traindata.targets.numpy()

    hasy= HASYv2(
         csv_file= 'HASYv2/hasy-data-labels.csv',
         img_dir= 'HASYv2/',
         transform= hasy_prep
    )
    x_h, y_h= [], []
    for i in range(len(hasy)):
        im, lab= hasy[i]
        x_h.append(np.array(im))
        y_h.append(lab)
        if i % 20000 == 0:
            print(f"  hasy {i}/{len(hasy)}")
    x_h= np.stack(x_h)
    y_h= np.array(y_h)

    x_all= np.concatenate([x_e, x_h])
    y_all= np.concatenate([y_e, y_h])

    latex_map= emnist_latex_map()
    latex_map.update(hasy.class_latex)
    np.savez(CACHE, x= x_all, y= y_all,
             latex_json= json.dumps({str(k): v for k, v in latex_map.items()}))
    print(f"saved {CACHE}")

#classes that only exist in YOUR samples get created here (HASY has no plain ( ) or , so you teach it yours)
my_labels= {}   #image path -> label
for d in sorted(os.listdir('.')):
    labels_file= os.path.join(d, 'labels.json')
    if d.startswith('samples') and os.path.isfile(labels_file):
        with open(labels_file) as f:
            found= json.load(f)
        print(f"  {d}/: {len(found)} labeled samples")
        for fname, name in found.items():
            my_labels[os.path.join(d, fname)]= name
for name in sorted(set(my_labels.values()) - set(latex_map.values())):
    latex_map[len(latex_map)]= name
    print(f"  new class from your samples: {name}")

total_classes= len(latex_map)
print(f'Total Unified Classes: {total_classes} (47 EMNIST + {total_classes-47} HASYv2 / yours)')
print(f"Loaded these samples! {len(x_all)}")
assert sorted(latex_map.keys()) == list(range(total_classes)), "class ids are not contiguous!"


#save label -> latex so segmentation.py never has to guess/recompute the class order
with open('classes.json', 'w') as f:
    json.dump({str(k): v for k, v in latex_map.items()}, f)
print("saved classes.json")


device= torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"training on {device}")

#hold out 10% so the numbers actually mean something
X= torch.from_numpy(x_all).unsqueeze(1)        #uint8, (N, 1, 28, 28)
Y= torch.from_numpy(y_all).long()
perm= torch.randperm(len(X), generator= torch.Generator().manual_seed(0))
n_val= int(len(X) * VAL_FRACTION)
X_val, Y_val= X[perm[:n_val]].to(device), Y[perm[:n_val]].to(device)
X_train, Y_train= X[perm[n_val:]].to(device), Y[perm[n_val:]].to(device)
print(f"train {len(X_train)} | val {len(X_val)}")

#your own handwriting: this is the part that makes it work on YOUR pen. (20% is held out so we can measure it)
X_my_val, Y_my_val= None, None
if my_labels:
    name_to_id= {}
    for k, v in latex_map.items():
        name_to_id.setdefault(v, k)
    x_my, y_my= [], []
    for fname, name in sorted(my_labels.items()):
        if name not in name_to_id:
            print(f"  skipping {fname}: '{name}' is not a known class")
            continue
        im= Image.open(fname).convert('L')
        x_my.append(np.array(to_mnist_style(im)))
        y_my.append(name_to_id[name])
    if x_my:
        xm= torch.from_numpy(np.stack(x_my)).unsqueeze(1)
        ym= torch.tensor(y_my).long()
        #hold out every 5th sample, but never from a class that has fewer than 5 (it needs every example it has)
        counts= torch.bincount(ym, minlength= total_classes)
        hold= ((torch.arange(len(xm)) % 5) == 4) & (counts[ym] >= 5)
        if hold.sum() > 0:
            X_my_val, Y_my_val= xm[hold].to(device), ym[hold].to(device)
        X_train= torch.cat([X_train, xm[~hold].to(device).repeat(MY_REPEAT, 1, 1, 1)])
        Y_train= torch.cat([Y_train, ym[~hold].to(device).repeat(MY_REPEAT)])
        print(f"your samples: {int((~hold).sum())} train x{MY_REPEAT}, {int(hold.sum())} held out")


def to_input(xb):
    #uint8 -> float in [0,1]
    return xb.float().div(255)

def normalize(x):
    return (x - 0.5) / 0.5

def augment_batch(x):
    #cheap augmentation for the whole batch at once (rotate +-10deg, shift +-8%, scale 0.85-1.15,
    #and randomly thicken/thin the strokes). helps with the real handwriting domain gap
    B= x.size(0)
    dev= x.device
    ang= (torch.rand(B, device= dev) * 2 - 1) * (10 * math.pi / 180)
    sc= 0.85 + torch.rand(B, device= dev) * 0.3
    tx= (torch.rand(B, device= dev) * 2 - 1) * 0.16     #affine_grid coords span 2, so 0.16 = 8% of the image
    ty= (torch.rand(B, device= dev) * 2 - 1) * 0.16
    cos, sin= torch.cos(ang) / sc, torch.sin(ang) / sc
    theta= torch.stack([torch.stack([cos, -sin, tx], 1),
                        torch.stack([sin, cos, ty], 1)], 1)
    grid= F.affine_grid(theta, list(x.size()), align_corners= False)
    x= F.grid_sample(x, grid, padding_mode= 'zeros', align_corners= False)

    padded= F.pad(x, (0, 1, 0, 1))
    dilated= F.max_pool2d(padded, 2, stride= 1)         #thicker strokes
    eroded= -F.max_pool2d(-padded, 2, stride= 1)        #thinner strokes
    r= torch.rand(B, 1, 1, 1, device= dev)
    return torch.where(r < 0.25, dilated, torch.where(r < 0.5, eroded, x))


#we are creating the model, initializing it and specifying what 
# constitutes a loss(when the model makes a mistake we give a 
# certain pentaly based if it is wrong- .CrossEntropyLoss())
#(label_smoothing stops the model from being 100% sure about everything, makes the confidence scores more honest)

#and how we expect it to optimize (lr is learning rate, 0.001 is
# standard for starting since we don't want to let the moddel 
# chnage its mindd too quickly for now)

#adam is Adaptive Moment Estimation, it is poplur for optimization 
# algos used in neural networks training since it uses adapts the 
# learning rate for every individual parameter based on how frequently 
# it is updatedd. tracks the momentum of past gradients(direction algo 
# is going in) as well, which helps since sometimes we move in the 
# right direction but face a little challenge for sometime but we 
# were right all along in the end

#low tuning reqs so it is good for us starting out with the defaults
#(the cosine scheduler slowly shrinks the lr over the epochs so the last epochs settle in nicely)

model= CNN(num_classes= total_classes).to(device)
criterion= nn.CrossEntropyLoss(label_smoothing= 0.05)
optimizer= torch.optim.Adam(model.parameters(), lr= 0.001)
scheduler= torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max= EPOCHS)

print(f"Loaded {len(X_train)} samples. Next step is training")


def evaluate(model, X, Y):
    #accuracy on the held out set, split by dataset (labels < 47 are EMNIST, the rest are HASY)
    model.eval()
    correct= {'emnist': 0, 'hasy': 0}
    total= {'emnist': 0, 'hasy': 0}
    with torch.no_grad():
        for start in range(0, len(X), 1024):
            images= normalize(to_input(X[start:start+1024]))
            labels= Y[start:start+1024]
            hit= (model(images).argmax(1) == labels)
            is_e= labels < 47
            correct['emnist']+= hit[is_e].sum().item()
            total['emnist']+= is_e.sum().item()
            correct['hasy']+= hit[~is_e].sum().item()
            total['hasy']+= (~is_e).sum().item()
    acc_e= correct['emnist'] / max(total['emnist'], 1)
    acc_h= correct['hasy'] / max(total['hasy'], 1)
    acc_all= (correct['emnist'] + correct['hasy']) / max(total['emnist'] + total['hasy'], 1)
    return acc_e, acc_h, acc_all


def accuracy(model, X, Y):
    model.eval()
    with torch.no_grad():
        hit= (model(normalize(to_input(X))).argmax(1) == Y)
    return hit.float().mean().item()


#simple training loop
best_acc= -1.0

#cc!
for epoch in range(EPOCHS):
    t0= time.time()
    model.train()
    order= torch.randperm(len(X_train), device= device)
    for batchinddex, start in enumerate(range(0, len(X_train), BATCH_SIZE)):
        idx= order[start:start+BATCH_SIZE]
        images= normalize(augment_batch(to_input(X_train[idx])))
        labels= Y_train[idx]

        optimizer.zero_grad()
        outputs= model(images)
        loss= criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        if(batchinddex % 200==0):
            print(f"Epoch [{epoch}], Batch [{batchinddex}], Loss [{loss.item():.4f}]")

    scheduler.step()

    acc_e, acc_h, acc_all= evaluate(model, X_val, Y_val)
    score= acc_all
    mine_txt= ""
    if X_my_val is not None:
        acc_my= accuracy(model, X_my_val, Y_my_val)
        mine_txt= f" | YOURS {acc_my:.3f}"
        score= (acc_all + acc_my) / 2
    print(f"Epoch [{epoch}] val acc: EMNIST {acc_e:.3f} | HASY {acc_h:.3f} | overall {acc_all:.3f}{mine_txt}  ({time.time()-t0:.0f}s)")

    #saving the trained weights (only when they get better on the held out data)
    if score > best_acc:
        best_acc= score
        torch.save(model.state_dict(), 'cnn_model.pth')
        print("  new best, saved cnn_model.pth")

print(f"model savedd as cnn_model.pth (best val acc {best_acc:.3f})")