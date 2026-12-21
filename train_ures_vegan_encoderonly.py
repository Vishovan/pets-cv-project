
import os
import math
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torch.utils.data import Dataset, DataLoader
import config_vegan as config

# Поддержка разных версий Pillow для констант ресемплинга
RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
RESAMPLE_NEAREST = getattr(Image, "Resampling", Image).NEAREST

IGNORE_INDEX = 255


# =====================================================================
# 1. АРХИТЕКТУРА МОДЕЛИ (ResNetUNet)
# =====================================================================

class BasicBlock(nn.Module):
    """Residual-блок: две свёртки 3×3, BN и короткая связь.

    Последний BN инициализируется нулём, поэтому на старте блок
    ведёт себя как тождественное отображение.
    """

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, stride=stride, padding=1, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1, stride=stride, bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

        self.relu = nn.ReLU(inplace=True)
        nn.init.zeros_(self.layers[-1].weight)

    def forward(self, x):
        return self.relu(self.layers(x) + self.shortcut(x))


def center_crop(skip, target):
    _, _, h, w = skip.shape
    _, _, th, tw = target.shape
    dh = (h - th) // 2
    dw = (w - tw) // 2
    if dh < 0 or dw < 0:
        return F.interpolate(skip, size=(th, tw), mode="bilinear", align_corners=False)
    return skip[:, :, dh:dh + th, dw:dw + tw]


def align_skip(skip, tensor):
    if skip.shape[-2:] != tensor.shape[-2:]:
        skip = center_crop(skip, tensor)
        if skip.shape[-2:] != tensor.shape[-2:]:
            tensor = F.interpolate(
                tensor, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
    return skip, tensor


class DecoderBlock(nn.Module):
    """Подъём ×2, склейка skip и residual-блок с padding=1."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        self.fuse = BasicBlock(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        skip, x = align_skip(skip, x)
        return self.fuse(torch.cat([skip, x], dim=1))


class ResNetUNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        # Полное разрешение. При IMAGE_SIZE=512 это skip 512×512.
        self.enc0 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            BasicBlock(64, 64),
        )

        self.stem_conv = nn.Sequential(
            nn.Conv2d(
                64, 64, kernel_size=7, stride=2, padding=3, bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = nn.Sequential(
            BasicBlock(64, 64, stride=1),
            BasicBlock(64, 64),
            BasicBlock(64, 64),
        )
        self.layer2 = nn.Sequential(
            BasicBlock(64, 128, stride=2),
            BasicBlock(128, 128),
            BasicBlock(128, 128),
            BasicBlock(128, 128),
        )
        self.layer3 = nn.Sequential(
            BasicBlock(128, 256, stride=2),
            BasicBlock(256, 256),
            BasicBlock(256, 256),
            BasicBlock(256, 256),
            BasicBlock(256, 256),
            BasicBlock(256, 256),
        )
        self.layer4 = nn.Sequential(
            BasicBlock(256, 512, stride=2),
            BasicBlock(512, 512),
            BasicBlock(512, 512),
        )

        self.dec1 = DecoderBlock(512, 256, 256)
        self.dec2 = DecoderBlock(256, 128, 128)
        self.dec3 = DecoderBlock(128, 64, 64)
        self.dec4 = DecoderBlock(64, 64, 64)
        self.final_up = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.dec_full = BasicBlock(128, 64)

        # Без паддинга: выход меньше входа, border > 0, augment не трогаем.
        self.head = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=0, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=0, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d(64, num_classes, kernel_size=1)

        self.initialize_weights()

    def initialize_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                fan_in = (
                    module.in_channels
                    * module.kernel_size[0]
                    * module.kernel_size[1]
                )
                std = math.sqrt(2.0 / fan_in)
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, BasicBlock):
                nn.init.zeros_(module.layers[-1].weight)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.stem_conv(e0)
        p1 = self.pool(e1)

        e2 = self.layer1(p1)
        e3 = self.layer2(e2)
        e4 = self.layer3(e3)
        b = self.layer4(e4)

        d1 = self.dec1(b, e4)
        d2 = self.dec2(d1, e3)
        d3 = self.dec3(d2, e2)
        d4 = self.dec4(d3, e1)

        d5 = self.final_up(d4)
        # Skip на полном разрешении входа: при 512×512 это склейка 512×512.
        d5 = F.interpolate(d5, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        d6 = self.dec_full(torch.cat([e0, d5], dim=1))
        return self.out(self.head(d6))


# =====================================================================
# 2. ПОДГОТОВКА ДАННЫХ И ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =====================================================================

def collect_image_ids(image_dir, mask_dir):
    """Отбор картинок: есть соответствующая маска и размеры в пределах."""
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir)
    ids = []

    for p in sorted(image_dir.glob("*.*")):
        if p.suffix.lower() not in [".jpg", ".jpeg", ".png"] or p.name.startswith("."):
            continue

        mask_path = mask_dir / p.name
        if not mask_path.exists():
            mask_path = mask_dir / f"{p.stem}.png"
        if not mask_path.exists():
            continue

        try:
            with Image.open(p) as img:
                w, h = img.size
        except Exception:
            continue

        if (
            config.MIN_IMAGE_DIM <= w <= config.MAX_IMAGE_DIM
            and config.MIN_IMAGE_DIM <= h <= config.MAX_IMAGE_DIM
        ):
            ids.append(p.name)

    return ids


def trimap_to_target(mask_arr):
    # Маска: 0 - фон, 255 - объект.
    # Преобразуем в классы 0 и 1.
    target = np.zeros(mask_arr.shape, dtype=np.int64)
    target[mask_arr == 255] = 1
    return target


def compute_weight_map(target, w0, sigma):
    """w(x) = w_c(x) + w0 * exp(-(d1 + d2)^2 / (2 sigma^2))."""
    valid = target != IGNORE_INDEX
    weights = np.zeros(target.shape, dtype=np.float32)

    # w_c: балансировка частот классов
    n_valid = valid.sum()
    for c in (0, 1):
        count = (target == c).sum()
        if count > 0:
            weights[target == c] = n_valid / (2.0 * count)

    # Разделяющий член для близких объектов
    labels, n_objects = ndimage.label(target == 1)
    if n_objects >= 2:
        distances = np.stack([
            ndimage.distance_transform_edt(labels != i)
            for i in range(1, n_objects + 1)
        ])
        distances.sort(axis=0)
        d1, d2 = distances[0], distances[1]
        border_term = w0 * np.exp(
            -((d1 + d2) ** 2) / (2 * sigma ** 2)
        )
        background = target == 0
        weights[background] += border_term[background]

    weights[~valid] = 0.0
    return weights


def augment(image, target, border):
    """Аугментация из статьи U-Net (трансформации, деформации, контраст)."""
    _, h, w = image.shape

    # Сдвиг + поворот
    angle = math.radians(
        random.uniform(-config.AUG_ROTATION_DEG, config.AUG_ROTATION_DEG)
    )
    tx = random.uniform(-config.AUG_SHIFT, config.AUG_SHIFT) * 2
    ty = random.uniform(-config.AUG_SHIFT, config.AUG_SHIFT) * 2
    theta = torch.tensor([[
        [math.cos(angle), -math.sin(angle), tx],
        [math.sin(angle), math.cos(angle), ty],
    ]], dtype=torch.float32)
    grid = F.affine_grid(
        theta, (1, 1, h, w), align_corners=True
    )

    # Упругая деформация
    coarse = (
        torch.randn(
            1, 2, config.ELASTIC_GRID, config.ELASTIC_GRID
        ) * config.ELASTIC_SIGMA
    )
    displacement = F.interpolate(
        coarse, size=(h, w), mode="bicubic", align_corners=True
    )
    displacement[:, 0] *= 2.0 / (w - 1)
    displacement[:, 1] *= 2.0 / (h - 1)
    grid = grid + displacement.permute(0, 2, 3, 1)

    image = F.grid_sample(
        image.unsqueeze(0),
        grid,
        mode="bicubic",
        padding_mode="reflection",
        align_corners=True,
    )[0].clamp(0.0, 1.0)

    # Обработка маски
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

    # Вариации яркости и контраста
    contrast = 1.0 + random.uniform(
        -config.AUG_CONTRAST, config.AUG_CONTRAST
    )
    brightness = random.uniform(
        -config.AUG_BRIGHTNESS, config.AUG_BRIGHTNESS
    )
    mean = image.mean()
    image = (
        (image - mean) * contrast + mean + brightness
    ).clamp(0.0, 1.0)

    return image, target


class PetSegmentationDataset(Dataset):
    def __init__(
        self,
        image_dir,
        mask_dir,
        image_ids,
        input_size,
        output_size,
        augment=False,
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_ids = image_ids
        self.output_size = output_size
        self.border = (input_size - output_size) // 2
        self.augment = augment

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        size = (self.output_size, self.output_size)

        image_path = self.image_dir / image_id
        if not image_path.exists():
            for ext in (".jpg", ".jpeg", ".png"):
                cand = self.image_dir / f"{Path(image_id).stem}{ext}"
                if cand.exists():
                    image_path = cand
                    break
        mask_path = self.mask_dir / image_id
        if not mask_path.exists():
            for ext in (".png", ".jpg"):
                cand = self.mask_dir / f"{Path(image_id).stem}{ext}"
                if cand.exists():
                    mask_path = cand
                    break
        with Image.open(image_path) as f_img:
            image = f_img.convert("RGB").resize(
                size, resample=RESAMPLE_BILINEAR
            )

        with Image.open(mask_path) as f_mask:
            mask_arr = np.array(
                f_mask.resize(size, resample=RESAMPLE_NEAREST),
                dtype=np.int64,
            )

        image_arr = np.array(image, dtype=np.float32) / 255.0
        image_arr = np.pad(
            image_arr,
            (
                (self.border, self.border),
                (self.border, self.border),
                (0, 0),
            ),
            mode="reflect",
        )
        image_tensor = torch.from_numpy(
            image_arr
        ).permute(2, 0, 1).contiguous()

        target = trimap_to_target(mask_arr)

        if self.augment:
            image_tensor, target = augment(
                image_tensor, target, self.border
            )

        weights = compute_weight_map(
            target, config.WEIGHT_W0, config.WEIGHT_SIGMA
        )

        return (
            image_tensor,
            torch.from_numpy(target),
            torch.from_numpy(weights),
        )


# =====================================================================
# 3. ФУНКЦИИ ОЦЕНКИ И ВАЛИДАЦИИ
# =====================================================================

def weighted_cross_entropy(
    logits, targets, weights, ignore_index=IGNORE_INDEX
):
    loss = F.cross_entropy(
        logits,
        targets,
        reduction="none",
        ignore_index=ignore_index,
    )
    loss = loss * weights
    valid_mask = (targets != ignore_index).float()
    return (loss * valid_mask).sum() / (valid_mask.sum() + 1e-8)


def validate(model, loader, device):
    model.eval()
    total_loss = 0.0
    intersection, union = 0, 0

    with torch.no_grad():
        for images, targets, weights in loader:
            images = images.to(device)
            targets = targets.to(device)
            weights = weights.to(device)

            logits = model(images)
            loss = weighted_cross_entropy(logits, targets, weights)
            total_loss += loss.item()

            prediction = logits.argmax(dim=1)
            valid = targets != IGNORE_INDEX

            prediction = prediction[valid]
            targets_valid = targets[valid]

            prediction_fg = prediction == 1
            target_fg = targets_valid == 1

            intersection += (
                prediction_fg & target_fg
            ).sum().item()
            union += (
                prediction_fg | target_fg
            ).sum().item()

    iou = intersection / union if union > 0 else 0.0
    dice = (
        (2.0 * intersection) / (intersection + union)
        if (intersection + union) > 0
        else 0.0
    )

    return total_loss / len(loader), iou, dice


def get_output_size(model, input_size):
    model.eval()
    with torch.no_grad():
        out = model(
            torch.zeros(1, config.IN_CHANNELS, input_size, input_size)
        )
    return out.shape[-1]


# =====================================================================
# 4. ОСНОВНОЙ ЦИКЛ ОБУЧЕНИЯ
# =====================================================================

def main():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("Device:", device)

    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)

    model = ResNetUNet(num_classes=config.NUM_CLASSES)
    output_size = get_output_size(model, config.IMAGE_SIZE)
    if output_size != config.OUTPUT_SIZE:
        print(
            f"config.OUTPUT_SIZE={config.OUTPUT_SIZE}, "
            f"но сеть выдаёт {output_size} — используем {output_size}"
        )
    print(
        f"Input: {config.IMAGE_SIZE}x{config.IMAGE_SIZE} "
        f"-> Output: {output_size}x{output_size}"
    )
    model = model.to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.LEARNING_RATE,
        momentum=config.MOMENTUM,
    )

    image_ids = collect_image_ids(
        config.IMAGE_DIR, config.MASK_DIR
    )
    print("Total images:", len(image_ids))

    shuffled = image_ids[:]
    random.Random(config.SEED).shuffle(shuffled)

    train_size = int(config.TRAIN_SPLIT * len(shuffled))
    val_size = int(config.VAL_SPLIT * len(shuffled))

    train_ids = shuffled[:train_size]
    val_ids = shuffled[train_size:train_size + val_size]
    test_ids = shuffled[train_size + val_size:]

    train_dataset = PetSegmentationDataset(
        config.IMAGE_DIR,
        config.MASK_DIR,
        train_ids,
        config.IMAGE_SIZE,
        output_size,
        augment=config.APPLY_AUGMENTATION,
    )
    val_dataset = PetSegmentationDataset(
        config.IMAGE_DIR,
        config.MASK_DIR,
        val_ids,
        config.IMAGE_SIZE,
        output_size,
        augment=False,
    )
    test_dataset = PetSegmentationDataset(
        config.IMAGE_DIR,
        config.MASK_DIR,
        test_ids,
        config.IMAGE_SIZE,
        output_size,
        augment=False,
    )

    print(
        f"Train: {len(train_dataset)} | "
        f"Val: {len(val_dataset)} | "
        f"Test: {len(test_dataset)}"
    )

    pin_mem = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=pin_mem,
    )

    best_iou = 0.0
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_iou": [],
        "val_dice": [],
    }

    for epoch in range(config.NUM_EPOCHS):
        model.train()
        total_loss = 0.0
        print(f"\nEpoch {epoch + 1}/{config.NUM_EPOCHS}")

        for step, (images, targets, weights) in enumerate(
            train_loader, start=1
        ):
            images = images.to(device)
            targets = targets.to(device)
            weights = weights.to(device)

            optimizer.zero_grad()
            logits = model(images)

            loss = weighted_cross_entropy(logits, targets, weights)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if step % 100 == 0:
                print(
                    f"Step {step}/{len(train_loader)} | "
                    f"Loss: {total_loss / step:.4f}"
                )

        train_loss = total_loss / len(train_loader)
        val_loss, val_iou, val_dice = validate(
            model, val_loader, device
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_iou"].append(val_iou)
        history["val_dice"].append(val_dice)

        print(
            f"\nTrain Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val IoU: {val_iou:.4f} | "
            f"Val Dice: {val_dice:.4f}"
        )

        torch.save(
            model.state_dict(),
            f"{config.CHECKPOINT_DIR}/res_unet_epoch_{epoch + 1}.pth",
        )
        torch.save(
            model.state_dict(),
            f"{config.CHECKPOINT_DIR}/res_unet_last.pth",
        )

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(
                model.state_dict(),
                f"{config.CHECKPOINT_DIR}/res_unet_best.pth",
            )
            print("Best model saved.")

    print("\nTraining finished. Best IoU:", best_iou)

    best_path = Path(config.CHECKPOINT_DIR) / "res_unet_best.pth"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
        print("Loaded best checkpoint for test.")

    test_loss, test_iou, test_dice = validate(
        model, test_loader, device
    )
    print(
        f"Test Loss: {test_loss:.4f} | "
        f"Test IoU: {test_iou:.4f} | "
        f"Test Dice: {test_dice:.4f}"
    )

    return history


if __name__ == "__main__":
    history = main()
