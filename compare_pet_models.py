import csv
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


INPUT = Path("/workspace/pet_custom_eval/input")
OUTPUT = Path("/workspace/pet_custom_eval/output")
OUTPUT.mkdir(parents=True, exist_ok=True)

PAIRS = {
    "cat": (INPUT / "photo_1.jpg", INPUT / "mask_4.jpg"),
    "dog": (INPUT / "photo_2.jpg", INPUT / "mask_3.jpg"),
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def preprocess(photo_path, output_size, input_size):
    image = Image.open(photo_path).convert("RGB").resize(
        (output_size, output_size), Image.Resampling.BILINEAR
    )
    content = np.asarray(image, dtype=np.float32) / 255.0
    border = (input_size - output_size) // 2
    padded = np.pad(content, ((border, border), (border, border), (0, 0)), mode="reflect")
    tensor = torch.from_numpy(padded).permute(2, 0, 1).contiguous()[None]
    return content, tensor


def read_visual_mask(mask_path, output_size):
    # Supplied masks are JPEG visualizations: yellow foreground on purple background.
    rgb = np.asarray(Image.open(mask_path).convert("RGB"))
    foreground = rgb[..., 1] > 100
    mask = Image.fromarray(foreground.astype(np.uint8) * 255).resize(
        (output_size, output_size), Image.Resampling.NEAREST
    )
    return np.asarray(mask) > 127


def scores(prediction, target):
    tp = int(np.logical_and(prediction, target).sum())
    fp = int(np.logical_and(prediction, ~target).sum())
    fn = int(np.logical_and(~prediction, target).sum())
    tn = int(np.logical_and(~prediction, ~target).sum())
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
    bg_iou = tn / (tn + fp + fn) if tn + fp + fn else 1.0
    return {
        "iou": iou,
        "dice": dice,
        "miou": (iou + bg_iou) / 2,
        "pixel_accuracy": (tp + tn) / (tp + fp + fn + tn),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def render(name, model_name, content, target, prediction, probability, metrics):
    folder = OUTPUT / name / model_name
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(prediction.astype(np.uint8) * 255).save(folder / "prediction.png")
    Image.fromarray(target.astype(np.uint8) * 255).save(folder / "ground_truth.png")
    np.save(folder / "foreground_probability.npy", probability, allow_pickle=False)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    overlay = (content * 255).round().astype(np.uint8)
    overlay = overlay.copy()
    overlay[prediction] = (
        0.55 * overlay[prediction] + 0.45 * np.array([0, 210, 120])
    ).astype(np.uint8)
    Image.fromarray(overlay).save(folder / "overlay.png")

    error = np.zeros_like(overlay)
    error[np.logical_and(prediction, target)] = [0, 180, 90]
    error[np.logical_and(prediction, ~target)] = [255, 130, 0]
    error[np.logical_and(~prediction, target)] = [0, 110, 255]
    Image.fromarray(error).save(folder / "errors.png")

    fig, axes = plt.subplots(1, 5, figsize=(19, 4.5), layout="constrained")
    items = (
        (content, "Photo"),
        (target, "Ground truth"),
        (prediction, "Prediction"),
        (overlay, "Overlay"),
        (error, "Errors"),
    )
    for axis, (array, title) in zip(axes, items):
        axis.imshow(array, cmap="gray" if array.ndim == 2 else None)
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(
        f"{name} — {model_name} | IoU {metrics['iou']:.4f} | Dice {metrics['dice']:.4f}",
        fontsize=16,
    )
    fig.savefig(folder / "panel.png", dpi=200)
    fig.savefig(folder / "panel.pdf")
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base = load_module("base_unet_eval", "/workspace/base_unet_latest/base_unet_pets.py")
    base_model = base.UNet("baseline", 64, 42)
    base_state = torch.load(
        "/workspace/results/base_unet_latest/base_unet_pets_seed42/best.pt",
        map_location="cpu",
        weights_only=False,
    )
    base_model.load_state_dict(base_state["model"])

    sys.path.insert(0, "/workspace/resunet_encoder_decoder")
    res = load_module("resunet_eval", "/workspace/resunet_encoder_decoder/train.py")
    res_model = res.ResNetUNet(num_classes=2)
    res_model.load_state_dict(
        torch.load(
            "/workspace/results/resnetunet_encoder_decoder/checkpoints/res_unet_best.pth",
            map_location="cpu",
            weights_only=True,
        )
    )

    models = {
        "baseline_unet": (base_model, 572, 388),
        "resnet_unet_encoder_decoder": (res_model, 512, 508),
    }
    rows = []
    predictions = {}
    for model_name, (model, input_size, output_size) in models.items():
        model = model.to(device).eval()
        for name, (photo_path, mask_path) in PAIRS.items():
            content, tensor = preprocess(photo_path, output_size, input_size)
            target = read_visual_mask(mask_path, output_size)
            with torch.inference_mode():
                logits = model(tensor.to(device))
                probability = logits.softmax(1)[0, 1].cpu().numpy()
                prediction = logits.argmax(1)[0].cpu().numpy().astype(bool)
            metric = scores(prediction, target)
            row = {"image": name, "model": model_name, **metric}
            rows.append(row)
            predictions[(name, model_name)] = (content, target, prediction)
            render(name, model_name, content, target, prediction, probability, metric)
        del model
        torch.cuda.empty_cache()

    with (OUTPUT / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    for name in PAIRS:
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), layout="constrained")
        base_content, target, base_pred = predictions[(name, "baseline_unet")]
        _, _, res_pred = predictions[(name, "resnet_unet_encoder_decoder")]
        for axis, array, title in zip(
            axes,
            (base_content, target, base_pred, res_pred),
            ("Photo", "Ground truth", "Baseline U-Net", "ResNetUNet"),
        ):
            axis.imshow(array, cmap="gray" if array.ndim == 2 else None)
            axis.set_title(title)
            axis.axis("off")
        fig.savefig(OUTPUT / f"{name}_comparison.png", dpi=220)
        fig.savefig(OUTPUT / f"{name}_comparison.pdf")
        plt.close(fig)

    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
