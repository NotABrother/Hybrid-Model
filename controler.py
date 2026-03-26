import time

import torch
import torch.nn as nn
import torchvision.transforms.v2 as tfs


class NeuralController:
    def __init__(
        self,
        get_photo,
        move_circle,
        cls_weights="model_cls.pth",
        reg_weights="model_reg.pth",
        threshold=0.5,
        reg_samples=3,
        interval=1.0,
    ):
        self.get_photo = get_photo
        self.move_circle = move_circle
        self.threshold = threshold
        self.reg_samples = reg_samples
        self.interval = interval
        self._next_time = 0.0
        self._target_coords = None

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model_cls = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 2),
        ).to(self.device)

        self.model_reg = nn.Sequential(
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
            nn.Linear(256 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        ).to(self.device)

        self.model_cls.load_state_dict(torch.load(cls_weights, map_location=self.device))
        self.model_reg.load_state_dict(torch.load(reg_weights, map_location=self.device))
        self.model_cls.eval()
        self.model_reg.eval()

        self.transform = tfs.Compose([tfs.ToImage(), tfs.ToDtype(torch.float32, scale=True)])

    def _prepare_photo(self, photo):
        if isinstance(photo, torch.Tensor):
            if photo.dim() == 3:
                photo = photo.unsqueeze(0)
            return photo.to(self.device)
        img = self.transform(photo).unsqueeze(0)
        return img.to(self.device)

    def _predict(self, photo):
        img_t = self._prepare_photo(photo)
        with torch.no_grad():
            logits = self.model_cls(img_t)
            probs = torch.softmax(logits, dim=1)
            cube_score = float(probs[0, 1].item())
            pred_cls = int(torch.argmax(probs, dim=1).item())
            result_cls = 1 if (pred_cls == 1 and cube_score >= self.threshold) else 0

        coords = None
        if result_cls == 1:
            preds = []
            for _ in range(self.reg_samples):
                with torch.no_grad():
                    result_reg = self.model_reg(img_t).squeeze(0)
                preds.append(result_reg)
            coords = torch.stack(preds, dim=0).mean(dim=0).tolist()
            # как в neuro_net_29_view: нормализованные -> пиксели 800x800
            coords = [coords[0] * 800.0, coords[1] * 800.0]

        return result_cls, coords, cube_score

    def step(self):
        now = time.time()
        if now < self._next_time:
            if self._target_coords:
                self.move_circle(self._target_coords)
            return None, self._target_coords, None

        photo = self.get_photo()  # загрузка фото
        if photo is None:
            self._next_time = now + self.interval
            return None, self._target_coords, None

        result_cls, coords, cube_score = self._predict(photo)
        if result_cls == 1 and coords:
            self._target_coords = coords
        elif result_cls == 0:
            self._target_coords = None

        if self._target_coords:
            self.move_circle(self._target_coords)

        self._next_time = now + self.interval

        return result_cls, self._target_coords, cube_score
