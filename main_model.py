import os
import json
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.utils.data as data
import torch.optim as optim
import torchvision.transforms.v2 as tfs

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class GameDataset(data.Dataset):
    def __init__(self, path, train=True, test=False, transform=None):
        self.path = (os.path.join(path, "train_cls" if train else "train_reg")) if not(test) else (os.path.join(path, "test_cls" if train else "test_reg"))
        self.transform = transform

        with open(os.path.join(self.path, "format.json"), "r") as fp:
            self.format = json.load(fp)

        self.lenght = len(self.format)
        self.files = tuple(self.format.keys())
        self.target = tuple(self.format.values())

    def __getitem__(self, index):
        path_file = os.path.join(self.path, self.files[index])
        img = Image.open(path_file).convert('RGB')

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(self.target[index], dtype=torch.float32)

    def __len__(self):
        return self.lenght

model_cls = nn.Sequential(
    nn.Conv2d(3, 16, 3, stride=2, padding=1),
    nn.ReLU(),
    nn.Conv2d(16, 32, 3, stride=2, padding=1),
    nn.ReLU(),
    nn.Conv2d(32, 64, 3, stride=2, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d((1, 1)),
    nn.Flatten(),
    nn.Linear(64, 2)
).to(device)

model_reg = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(64, 128, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(128, 256, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.AdaptiveAvgPool2d((8, 8)),
    nn.Flatten(),

    nn.Linear(256*8*8, 128),
    nn.ReLU(),
    nn.Linear(128, 2)
).to(device)

transform = tfs.Compose([tfs.ToImage(), tfs.ToDtype(torch.float32, scale=True)])

data_set_cls = GameDataset("dataset", transform=transform)
data_cls, data_val_cls = data.random_split(data_set_cls, [0.7, 0.3])
train_data_cls = data.DataLoader(data_cls, batch_size=48, shuffle=True)
train_data_val_cls = data.DataLoader(data_val_cls, batch_size=16, shuffle=False)
data_set_reg = GameDataset("dataset", train=False, transform=transform)
data_reg, data_val_reg = data.random_split(data_set_reg, [0.7, 0.3])
train_data_reg = data.DataLoader(data_reg, batch_size=12, shuffle=True)
train_data_val_reg = data.DataLoader(data_val_reg, batch_size=12, shuffle=False)

optimizer_cls = optim.Adam(params=model_cls.parameters(), lr=0.001, weight_decay=0.001)
loss_cls = nn.CrossEntropyLoss() # cls
loss_reg = nn.MSELoss()
optimizer_reg = optim.Adam(params=model_reg.parameters(), lr=0.001, weight_decay=0.001)


epochs_cls = 4

loss_lst_cls = []
loss_lst_val_cls = []

model_cls.train()

for _cls in range(epochs_cls):
    loss_mean = 0
    lm_count = 0

    train_tqdm_cls = tqdm(train_data_cls, leave=False)
    for x_cls, y_cls in train_tqdm_cls:
        x_cls = x_cls.to(device)
        y_cls = y_cls.long().to(device)
        predict_c = model_cls(x_cls)
        loss_c = loss_cls(predict_c, y_cls)
        
        optimizer_cls.zero_grad()
        loss_c.backward()
        optimizer_cls.step()

        lm_count += 1
        loss_mean = 1 / lm_count * loss_c.item() + (1 - 1 / lm_count) * loss_mean
        train_tqdm_cls.set_description(f"Epoch [{_cls+1}/{epochs_cls}], loss_mean={loss_mean:.3f}")
    
    model_cls.eval()
    Q_val = 0.0
    val_count = 0
    for x_val, y_val in train_data_val_cls:
        with torch.no_grad():
            x_val = x_val.to(device)
            y_val = y_val.long().to(device)

            coords = model_cls(x_val)
            loss = loss_cls(coords, y_val)

            Q_val += loss.item()
            val_count += 1

    Q_val /= max(val_count, 1)

    loss_lst_cls.append(loss_mean)
    loss_lst_val_cls.append(Q_val)

st = model_cls.state_dict()
torch.save(st, 'model_cls.pth')

epochs_reg = 5

loss_lst_reg = []
loss_lst_val_reg = []

model_reg.train()

for _reg in range(epochs_reg):
    loss_mean = 0
    lm_count = 0

    train_tqdm_reg = tqdm(train_data_reg, leave=False)
    for x_reg, y_reg in train_tqdm_reg:
        x_reg = x_reg.to(device)
        y_reg = y_reg.to(device)
        predict_r = model_reg(x_reg)
        loss_r = loss_reg(predict_r.view(-1, 2), y_reg)
        
        optimizer_reg.zero_grad()
        loss_r.backward()
        optimizer_reg.step()

        lm_count += 1
        loss_mean = 1 / lm_count * loss_r.item() + (1 - 1 / lm_count) * loss_mean
        train_tqdm_reg.set_description(f"Epoch [{_reg+1}/{epochs_reg}], loss_mean={loss_mean:.3f}")
    
    model_reg.eval()
    Q_val = 0.0
    val_count = 0
    for x_val, y_val in train_data_val_reg:
        with torch.no_grad():
            x_val = x_val.to(device)
            y_val = y_val.to(device)
            coords = model_reg(x_val)
            loss = loss_reg(coords.view(-1, 2), y_val)

            Q_val += loss.mean().item()
            val_count += 1

    Q_val /= max(val_count, 1)

    loss_lst_reg.append(loss_mean)
    loss_lst_val_reg.append(Q_val)

st = model_reg.state_dict()
torch.save(st, 'model_reg.pth')

data_test_cls = GameDataset("dataset", train=True, test=True, transform=transform)
test_cls = data.DataLoader(data_test_cls, batch_size=48, shuffle=False)
data_test_reg = GameDataset("dataset", train=False, test=True, transform=transform)
test_reg = data.DataLoader(data_test_reg, batch_size=10, shuffle=True)

model_cls.eval()
Qc = 0
cls_tqdm = tqdm(test_cls, leave=False)
for x_test, y_test in cls_tqdm:
    with torch.no_grad():
        x_test = x_test.to(device)
        y_test = y_test.long().to(device)
        pc = model_cls(x_test)
        pred = pc.argmax(dim=1)
        Qc += (pred == y_test).sum().item()
print(f"test_cls = {Qc/len(data_test_cls)}")

model_reg.eval()
Qr = 0.0
val_count = 0
reg_tqdm = tqdm(test_reg, leave=False)
for xr_test, yr_test in reg_tqdm:
    with torch.no_grad():
        xr_test = xr_test.to(device)
        yr_test = yr_test.to(device)
        pr = model_reg(xr_test)
        Qr += loss_reg(pr.view(-1, 2), yr_test).item()
        val_count += 1
print(f"test_reg = {Qr/max(val_count, 1)}")

plt.plot(loss_lst_cls)
plt.plot(loss_lst_val_cls)
plt.grid()
plt.show()

plt.plot(loss_lst_reg)
plt.plot(loss_lst_val_reg)
plt.grid()
plt.show()
