import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

import config

try:
    from scipy import ndimage
except ImportError:
    ndimage = None

RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
RESAMPLE_NEAREST = getattr(Image, "Resampling", Image).NEAREST

PET = 1
BACKGROUND = 2
BORDER = 3
IGNORE = 255


def collect_image_ids(image_dir, mask_dir):
    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    ids = []
    min_dim = getattr(config, "MIN_IMAGE_DIM", 0)
    max_dim = getattr(config, "MAX_IMAGE_DIM", 10**9)
    for path in sorted(image_dir.glob("*.*")):
        if path.suffix.lower() not in {".jpg", ".jpeg"} or path.name.startswith("."):
            continue
        if not (mask_dir / f"{path.stem}.png").exists():
            continue
        try:
            with Image.open(path) as image:
                width, height = image.size
        except OSError:
            continue
        if min_dim <= width <= max_dim and min_dim <= height <= max_dim:
            ids.append(path.stem)
    return ids


def trimap_to_target(mask_arr):
    target = np.full(mask_arr.shape, IGNORE, dtype=np.int64)
    target[mask_arr == PET] = 1
    target[mask_arr == BACKGROUND] = 0
    return target


def compute_weight_map(target, w0, sigma):
    """w(x) = w_c(x) + w0 * exp(-(d1 + d2)^2 / (2 sigma^2)) из статьи U-Net."""
    valid = target != IGNORE
    weights = np.zeros(target.shape, dtype=np.float32)
    n_valid = int(valid.sum())
    for class_id in (0, 1):
        count = int((target == class_id).sum())
        if count > 0:
            weights[target == class_id] = n_valid / (2.0 * count)

    if ndimage is not None:
        labels, n_objects = ndimage.label(target == 1)
        if n_objects >= 2:
            distances = np.stack(
                [ndimage.distance_transform_edt(labels != index) for index in range(1, n_objects + 1)]
            )
            distances.sort(axis=0)
            d1, d2 = distances[0], distances[1]
            border_term = w0 * np.exp(-((d1 + d2) ** 2) / (2 * sigma ** 2))
            weights[target == 0] += border_term[target == 0]

    weights[~valid] = 0.0
    return weights


def augment(image, target, border):
    """Поворот, сдвиг, упругая деформация, яркость и контраст — как в train_ures."""
    _, height, width = image.shape

    angle = math.radians(random.uniform(-config.AUG_ROTATION_DEG, config.AUG_ROTATION_DEG))
    tx = random.uniform(-config.AUG_SHIFT, config.AUG_SHIFT) * 2
    ty = random.uniform(-config.AUG_SHIFT, config.AUG_SHIFT) * 2
    theta = torch.tensor(
        [[
            [math.cos(angle), -math.sin(angle), tx],
            [math.sin(angle), math.cos(angle), ty],
        ]],
        dtype=torch.float32,
    )
    grid = F.affine_grid(theta, (1, 1, height, width), align_corners=True)

    coarse = torch.randn(1, 2, config.ELASTIC_GRID, config.ELASTIC_GRID) * config.ELASTIC_SIGMA
    displacement = F.interpolate(coarse, size=(height, width), mode="bicubic", align_corners=True)
    displacement[:, 0] *= 2.0 / (width - 1)
    displacement[:, 1] *= 2.0 / (height - 1)
    grid = grid + displacement.permute(0, 2, 3, 1)

    image = F.grid_sample(
        image.unsqueeze(0),
        grid,
        mode="bicubic",
        padding_mode="reflection",
        align_corners=True,
    )[0].clamp(0.0, 1.0)

    target = np.pad(target, border, mode="reflect")
    target = torch.from_numpy(target).float()[None, None]
    target = F.grid_sample(
        target,
        grid,
        mode="nearest",
        padding_mode="reflection",
        align_corners=True,
    )[0, 0].long()
    target = target[border:-border, border:-border].numpy()

    contrast = 1.0 + random.uniform(-config.AUG_CONTRAST, config.AUG_CONTRAST)
    brightness = random.uniform(-config.AUG_BRIGHTNESS, config.AUG_BRIGHTNESS)
    mean = image.mean()
    image = ((image - mean) * contrast + mean + brightness).clamp(0.0, 1.0)
    return image, target


class PetDataset(Dataset):
    def __init__(
        self,
        image_dir,
        mask_dir,
        image_size=None,
        output_size=None,
        augment=False,
        image_ids=None,
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.input_size = int(image_size or config.IMAGE_SIZE)
        self.output_size = int(output_size or config.OUTPUT_SIZE)
        self.border = (self.input_size - self.output_size) // 2
        self.augment = augment
        self.image_size = self.input_size

        if image_ids is None:
            self.image_ids = collect_image_ids(self.image_dir, self.mask_dir)
        else:
            self.image_ids = [Path(item).stem for item in image_ids]

        if not self.image_ids:
            raise FileNotFoundError(
                f"Нет пар image/mask в {self.image_dir} и {self.mask_dir}"
            )

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        size = (self.output_size, self.output_size)

        with Image.open(self.image_dir / f"{image_id}.jpg") as image_file:
            image = image_file.convert("RGB").resize(size, resample=RESAMPLE_BILINEAR)
        with Image.open(self.mask_dir / f"{image_id}.png") as mask_file:
            mask = np.array(mask_file.resize(size, resample=RESAMPLE_NEAREST), dtype=np.int64)

        if mask.ndim == 3:
            mask = mask[:, :, 0]

        image_arr = np.array(image, dtype=np.float32) / 255.0
        image_arr = np.pad(
            image_arr,
            ((self.border, self.border), (self.border, self.border), (0, 0)),
            mode="reflect",
        )
        image_tensor = torch.from_numpy(image_arr).permute(2, 0, 1).contiguous()
        target = trimap_to_target(mask)

        if self.augment:
            image_tensor, target = augment(image_tensor, target, self.border)

        weights = compute_weight_map(target, config.WEIGHT_W0, config.WEIGHT_SIGMA)
        return image_tensor, torch.from_numpy(target), torch.from_numpy(weights)
