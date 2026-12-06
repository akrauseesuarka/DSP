#training.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, ConcatDataset
#just a note concatdataset lets us combine EMNIST and HASYv2 into one dataset

import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, ConcatDataset



import ssl
ssl._create_default_https_context = ssl._create_unverified_context


class CNN(nn.Module):
    def __init__(self, num_classes):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 14 * 14, num_classes) 
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = x.view(-1, 32 * 14 * 14)
        x = self.fc1(x)
        return x


class HASYv2(Dataset):
    def __init__(self, csv_file, img_dir, transform= None):
        self.annotations= pd.read_csv(csv_file)
        print("hasyv2 csv columns", self.annotations.columns.tolist())
        mapped_ids, unique_symbols= pd.factorize(self.annotations['symbol_id'])
        self.annotations['mappedd_label']= mapped_ids+47
        self.num_classes= len(unique_symbols)
        self.img_dir= img_dir
        self.transform= transform

    def __len__(self):
                return len(self.annotations)

    def __getitem__(self, idx):
        img_path= os.path.join(self.img_dir, self.annotations.iloc[idx]['path'])
        image= Image.open(img_path).convert('L')


        label= int(self.annotations.iloc[idx]['mappedd_label'])

        if self.transform:
            image= self.transform(image)

        return image, label

#transforms and dataset setup
transform= transforms.Compose([transforms.Resize((28, 28)),
                               transforms.ToTensor(), 
                               transforms.Normalize((0.5,), (0.5,))])

traindata= torchvision.datasets.EMNIST(
    root= "./data",
    split= "balanced",
    train= True,
    download= True,
    transform= transform
)
#need to use the specifiedd names for these^v
# trainedbatchloads= DataLoader(
#     dataset= traindata,
#     batch_size= 64,
#     shuffle= True
# )

hasy= HASYv2(
     csv_file= 'HASYv2/hasy-data-labels.csv',
     img_dir= 'HASYv2/',
     transform= transform
)

combineddataset= ConcatDataset([traindata, hasy])

trainedbatchloads= DataLoader(
     dataset= combineddataset,
     batch_size= 64,
     shuffle= True
)
total_classes= 47+ hasy.num_classes
print(f'Total Unified Classes: {total_classes} (47 EMNIST + {hasy.num_classes} HASYv2)')

print(f"Loaded these samples! {len(traindata)}")

    
#we are creating the model, initializing it and specifying what 
# constitutes a loss(when the model makes a mistake we give a 
# certain pentaly based if it is wrong- .CrossEntropyLoss())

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


model= CNN(num_classes= total_classes)
criterion= nn.CrossEntropyLoss()
optimizer= torch.optim.Adam(model.parameters(), lr= 00.001)

print(f"Loaded {len(traindata)} samples. Next step is training")

#simple training loop
model.train()

#cc!
for epoch in range(10):
    for batchinddex, (images, labels) in enumerate(trainedbatchloads):
        optimizer.zero_grad()
        outputs= model(images)
        loss= criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        if(batchinddex % 200==0):
            print(f"Epoch [{epoch}], Batch [{batchinddex}], Loss [{loss.item():.4f}]")


#saving the trained weights
torch.save(model.state_dict(), 'cnn_model.pth')

print("model savedd as cnn_model.pth")