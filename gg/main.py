import os
import json
from PIL import Image

import torch
import torch.utils.data as data
import torch.optim as optim
import torchvision.transforms.v2 as tfs
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


import torch.nn.functional as F


def unordered_mse_vec(pred, target):
    p1, p2 = pred[:, 0:2], pred[:, 2:4]
    t1, t2 = target[:, 0:2], target[:, 2:4]

    l1 = F.mse_loss(p1, t1, reduction="none").sum(dim=1) + F.mse_loss(p2, t2, reduction="none").sum(dim=1)
    l2 = F.mse_loss(p1, t2, reduction="none").sum(dim=1) + F.mse_loss(p2, t1, reduction="none").sum(dim=1)

    return torch.min(l1, l2)  # (B,)



class GameDataset(data.Dataset):
    def __init__(self, path, train=True, transform=None):
        self.path = os.path.join(path, "train" if train else "test")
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



class Brain(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten()
        ).to(device)

        self.layer2 = nn.Sequential(
            nn.Linear(256 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 4)
        ).to(device)

        self.layer3 = nn.Sequential(
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4),
            nn.Sigmoid()
        ).to(device)

    def forward(self, x):
        x = self.layer1(x)
        logits = self.layer2(x)
        coords = self.layer3(x)
        return coords, logits


model = Brain().to(device)

transform = tfs.Compose([tfs.ToImage(), tfs.ToDtype(torch.float32, scale=True)])

train_reg = GameDataset("dataset", transform=transform)


data_reg, data_val = data.random_split(train_reg, [0.7, 0.3])

data_reg = data.DataLoader(data_reg, batch_size=32, shuffle=True)
data_val = data.DataLoader(data_val, batch_size=32, shuffle=False)

optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9, nesterov=True, weight_decay=0.001)
loss_func = nn.CrossEntropyLoss()

epochs = 1

loss_lst = []
loss_lst_val_1 = []

# weights_path = "model_1.pth"
# st = torch.load(weights_path, map_location=device)
# model.load_state_dict(st)


model.train()

for _e in range(epochs):
    model.train()
    loss_mean = 0
    lm_count = 0

    train_tqdm = tqdm(data_reg, leave=False, desc=f"Эпоха: {_e+1}/{epochs}")
    for x_train, y_train in train_tqdm:
        x_train = x_train.to(device)
        y_train = y_train.to(device)

        coords, logits = model(x_train)

        y_reg = y_train[:, :2, :].reshape(y_train.size(0), 4).float()
        y_cls = y_train[:, 2, :].argmax(dim=1).long()   # background должен быть 0

        loss_cls = loss_func(logits, y_cls)

        mask = (y_cls != 0).float()                     # 1 где есть квадрат, 0 где нет
        reg_vec = unordered_mse_vec(coords, y_reg)      # (B,)

        den = mask.sum().clamp(min=1.0)                 # чтобы не делить на 0
        loss_reg = (reg_vec * mask).sum() / den

        loss = loss_cls + loss_reg


        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        lm_count += 1
        loss_mean = 1 / lm_count * loss.item() + (1 - 1 / lm_count) * loss_mean
        train_tqdm.set_description(f"Epoch [{_e+1}/{epochs}], loss_mean={1000000*loss_mean:.3f}")


    model.eval()
    Q_val = 0.0
    val_count = 0
    for x_val, y_val in data_val:
        with torch.no_grad():
            x_val = x_val.to(device)
            y_val = y_val.to(device)

            if y_val.dim() == 3:
                y = y_val[:, :2, :].reshape(y_val.size(0), 4).float()
            else:
                y = y_val[:, :4].float()

            coords, logits = model(x_val)
            loss = unordered_mse_vec(coords, y)

            Q_val += loss.mean().item()
            val_count += 1

    Q_val /= max(val_count, 1)

    loss_lst.append(loss_mean)
    loss_lst_val_1.append(Q_val)

st = model.state_dict()
torch.save(st, 'model_3.pth')

test_reg = GameDataset("dataset", train=False, transform=transform)
t_reg = data.DataLoader(test_reg, batch_size=12, shuffle=True)

Q = 0.0
count = 0
model.eval()

test_tqdm = tqdm(t_reg, leave=True)
for x_test, y_test in test_tqdm:
    with torch.no_grad():
        x_test = x_test.to(device)
        y_test = y_test.to(device)

        if y_test.dim() == 3:
            y = y_test[:, :2, :].reshape(y_test.size(0), 4).float()
        else:
            y = y_test[:, :4].float()

        coords, logits = model(x_test)
        loss = unordered_mse_vec(coords, y)

        Q += loss.mean().item()

        count += 1

Q /= max(count, 1)
print(Q)

plt.plot(loss_lst)
plt.plot(loss_lst_val_1)
plt.grid()
plt.show()
