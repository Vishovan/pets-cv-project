import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import IGNORE
from model import architecture_markdown, architecture_rows

INK = "#1b1b1b"
MUTED = "#6b6b66"
GRID = "#e6e6e1"
TRAIN = "#3d5a80"
VAL = "#c44900"
IOU = "#c44900"
DICE = "#2a6f4e"
FILL = "#c44900"

T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 9: 2.262}


def set_poster_style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _style(axis):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(True, axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def save_figure(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png, pdf


def mean_ci(values, confidence=0.95):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return {"mean": None, "std": None, "low": None, "high": None, "n": 0}
    mean = float(values.mean())
    if n == 1:
        return {"mean": mean, "std": 0.0, "low": mean, "high": mean, "n": 1}
    std = float(values.std(ddof=1))
    se = std / np.sqrt(n)
    t_crit = T_CRIT.get(n - 1, 1.96)
    half = t_crit * se
    return {
        "mean": float(mean),
        "std": float(std),
        "low": float(mean - half),
        "high": float(mean + half),
        "n": n,
        "confidence": confidence,
    }


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return path
    fieldnames = fieldnames or list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def history_to_rows(history):
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    rows = []
    for epoch in epochs:
        index = epoch - 1
        row = {"epoch": epoch}
        for key, values in history.items():
            if isinstance(values, list) and len(values) > index:
                row[key] = values[index]
        rows.append(row)
    return rows


def save_run_tables(history, test_metrics, output_dir, run_name, seed):
    output_dir = Path(output_dir)
    csv_path = write_csv(output_dir / "metrics.csv", history_to_rows(history))
    history_path = output_dir / "history.json"
    history_path.write_text(json.dumps(history, indent=2))
    test_payload = {"run": run_name, "seed": seed, **test_metrics}
    (output_dir / "test_metrics.json").write_text(json.dumps(test_payload, indent=2))
    return csv_path, history_path


def save_run_curves(history, output_dir):
    set_poster_style()
    output_dir = Path(output_dir)
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, axis = plt.subplots(figsize=(7.2, 4.4))
    axis.plot(epochs, history["train_loss"], color=TRAIN, linewidth=2.0, label="Обучение")
    axis.plot(epochs, history["val_loss"], color=VAL, linewidth=2.0, label="Проверка")
    axis.set_title("Кросс-энтропия")
    axis.set_xlabel("Эпоха")
    axis.set_ylabel("Потеря")
    axis.legend(frameon=False)
    _style(axis)
    save_figure(fig, output_dir / "curve_loss")

    fig, axis = plt.subplots(figsize=(7.2, 4.4))
    axis.plot(epochs, history["val_iou_pet"], color=IOU, linewidth=2.0, label="IoU питомца")
    axis.plot(epochs, history["val_dice_pet"], color=DICE, linewidth=2.0, label="Dice питомца")
    axis.set_ylim(0, 1)
    axis.set_title("Пересечение с маской на проверке")
    axis.set_xlabel("Эпоха")
    axis.set_ylabel("Доля")
    axis.legend(frameon=False)
    _style(axis)
    return save_figure(fig, output_dir / "curve_iou_dice")


def _stack_metric(histories, key):
    length = min(len(history[key]) for history in histories)
    return np.array([history[key][:length] for history in histories], dtype=float)


def save_confidence_tables(histories, test_rows, output_dir):
    """Цифры ДИ отдельно от графиков: CSV и JSON, чтобы перерисовать и проверить."""
    output_dir = Path(output_dir)
    curve_keys = [
        "train_loss",
        "val_loss",
        "val_iou_pet",
        "val_dice_pet",
        "val_miou",
        "val_pixel_acc",
        "val_precision_pet",
        "val_recall_pet",
    ]
    usable_keys = [key for key in curve_keys if all(key in history and history[key] for history in histories)]
    epoch_rows = []
    epoch_payload = []
    if histories and usable_keys:
        length = min(len(history[usable_keys[0]]) for history in histories)
        for index in range(length):
            row = {"epoch": index + 1, "n": len(histories)}
            item = {"epoch": index + 1, "n": len(histories)}
            for key in usable_keys:
                stats = mean_ci([history[key][index] for history in histories])
                row[f"{key}_mean"] = stats["mean"]
                row[f"{key}_std"] = stats["std"]
                row[f"{key}_low"] = stats["low"]
                row[f"{key}_high"] = stats["high"]
                item[key] = stats
            epoch_rows.append(row)
            epoch_payload.append(item)
        write_csv(output_dir / "val_confidence_intervals.csv", epoch_rows)

    test_keys = ["loss", "iou_pet", "dice_pet", "precision_pet", "recall_pet", "miou", "pixel_acc"]
    test_stats = {}
    test_rows_ci = []
    if test_rows:
        for key in test_keys:
            if all(key in row for row in test_rows):
                stats = mean_ci([row[key] for row in test_rows])
                test_stats[key] = stats
                test_rows_ci.append(
                    {
                        "metric": key,
                        "n": stats["n"],
                        "mean": stats["mean"],
                        "std": stats["std"],
                        "low": stats["low"],
                        "high": stats["high"],
                        "confidence": 0.95,
                    }
                )
        write_csv(output_dir / "test_confidence_intervals.csv", test_rows_ci)

    payload = {
        "confidence": 0.95,
        "method": "Student t, two-sided",
        "n_runs": len(histories),
        "val_by_epoch": epoch_payload,
        "test": test_stats,
    }
    (output_dir / "confidence_intervals.json").write_text(json.dumps(payload, indent=2))
    (output_dir / "test_summary.json").write_text(json.dumps(test_stats, indent=2))
    return payload


def save_ci_curves(histories, output_dir, caption=""):
    set_poster_style()
    output_dir = Path(output_dir)
    if not histories:
        return None

    loss = _stack_metric(histories, "val_loss")
    iou = _stack_metric(histories, "val_iou_pet")
    dice = _stack_metric(histories, "val_dice_pet")
    epochs = np.arange(1, loss.shape[1] + 1)
    n_runs = loss.shape[0]

    def band(axis, values, color, label):
        mean = values.mean(axis=0)
        if values.shape[0] == 1:
            axis.plot(epochs, mean, color=color, linewidth=2.2, label=label)
            return
        stats = [mean_ci(values[:, epoch]) for epoch in range(values.shape[1])]
        low = np.array([item["low"] for item in stats])
        high = np.array([item["high"] for item in stats])
        axis.plot(epochs, mean, color=color, linewidth=2.2, label=label)
        axis.fill_between(epochs, low, high, color=color, alpha=0.18, linewidth=0)

    fig, axis = plt.subplots(figsize=(7.6, 4.6))
    band(axis, loss, VAL, "Val loss, среднее")
    axis.set_title("Потеря на проверке")
    axis.set_xlabel("Эпоха")
    axis.set_ylabel("Кросс-энтропия")
    axis.legend(frameon=False)
    if caption:
        axis.set_xlabel(f"Эпоха\n{caption}")
    _style(axis)
    save_figure(fig, output_dir / "poster_val_loss")

    fig, axis = plt.subplots(figsize=(7.6, 4.6))
    band(axis, iou, IOU, "IoU питомца")
    band(axis, dice, DICE, "Dice питомца")
    axis.set_ylim(0, 1)
    axis.set_title("IoU и Dice на проверке")
    axis.set_xlabel("Эпоха")
    axis.set_ylabel("Доля")
    axis.legend(frameon=False, loc="lower right")
    if caption:
        axis.set_xlabel(f"Эпоха\n{caption}")
    _style(axis)
    return save_figure(fig, output_dir / "poster_val_iou_dice")


def save_test_ci(test_rows, output_dir, caption=""):
    set_poster_style()
    output_dir = Path(output_dir)
    keys = [
        ("iou_pet", "IoU"),
        ("dice_pet", "Dice"),
        ("precision_pet", "Precision"),
        ("recall_pet", "Recall"),
        ("miou", "mIoU"),
        ("pixel_acc", "Pixel acc."),
    ]
    stats = {key: mean_ci([row[key] for row in test_rows]) for key, _ in keys}

    fig, axis = plt.subplots(figsize=(8.2, 4.6))
    xs = np.arange(len(keys))
    means = [stats[key]["mean"] for key, _ in keys]
    lows = [stats[key]["low"] for key, _ in keys]
    highs = [stats[key]["high"] for key, _ in keys]
    yerr = np.vstack([np.array(means) - np.array(lows), np.array(highs) - np.array(means)])
    axis.bar(xs, means, color="#d9e2ea", edgecolor=TRAIN, linewidth=1.2, width=0.62)
    axis.errorbar(xs, means, yerr=yerr, fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
    axis.set_xticks(xs)
    axis.set_xticklabels([label for _, label in keys])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Доля")
    axis.set_title("Финальные метрики на тесте")
    if caption:
        axis.set_xlabel(caption)
    _style(axis)
    for x, mean in zip(xs, means):
        axis.text(x, min(mean + 0.03, 0.97), f"{mean:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
    save_figure(fig, output_dir / "poster_test_metrics")
    return stats


def paint_mask(mask):
    canvas = np.full((*mask.shape, 3), 0.93, dtype=np.float32)
    canvas[mask == 0] = (0.86, 0.87, 0.84)
    canvas[mask == 1] = (0.16, 0.55, 0.38)
    canvas[mask == IGNORE] = (0.90, 0.62, 0.28)
    return canvas


def overlay_pet(image, prediction):
    overlay = np.clip(image.copy(), 0, 1)
    pet = prediction == 1
    overlay[pet] = overlay[pet] * 0.45 + np.array([0.16, 0.55, 0.38], dtype=np.float32) * 0.55
    return overlay


def crop_like(tensor, output_h, output_w):
    height, width = tensor.shape[-2:]
    top = (height - output_h) // 2
    left = (width - output_w) // 2
    if tensor.ndim == 2:
        return tensor[top:top + output_h, left:left + output_w]
    if tensor.ndim == 3:
        return tensor[:, top:top + output_h, left:left + output_w]
    return tensor[:, :, top:top + output_h, left:left + output_w]


def save_qualitative(model, dataset, device, output_dir, count=6):
    set_poster_style()
    output_dir = Path(output_dir)
    example_dir = output_dir / "examples"
    example_dir.mkdir(parents=True, exist_ok=True)
    count = min(count, len(dataset))
    step = max(len(dataset) // count, 1)
    indices = [min(index * step, len(dataset) - 1) for index in range(count)]

    fig, axes = plt.subplots(count, 4, figsize=(10.8, 2.35 * count))
    if count == 1:
        axes = np.array([axes])

    model.eval()
    with torch.no_grad():
        for row, index in enumerate(indices):
            sample = dataset[index]
            image, target = sample[0], sample[1]
            logits = model(image.unsqueeze(0).to(device))
            _, _, out_h, out_w = logits.shape
            prediction = logits.argmax(dim=1)[0].cpu().numpy()
            photo = crop_like(image, out_h, out_w).permute(1, 2, 0).numpy().clip(0, 1)
            target = crop_like(target, out_h, out_w).numpy()
            panels = (
                photo,
                paint_mask(target),
                paint_mask(prediction),
                overlay_pet(photo, prediction),
            )
            titles = ("Фото", "Маска", "Предсказание", "Наложение")
            for column, (panel, title) in enumerate(zip(panels, titles)):
                axes[row, column].imshow(panel)
                axes[row, column].axis("off")
                if row == 0:
                    axes[row, column].set_title(title, fontsize=11)
            panel_fig, panel_axes = plt.subplots(1, 4, figsize=(10.8, 2.7))
            for column, (panel, title) in enumerate(zip(panels, titles)):
                panel_axes[column].imshow(panel)
                panel_axes[column].axis("off")
                panel_axes[column].set_title(title, fontsize=11)
            panel_fig.tight_layout()
            save_figure(panel_fig, example_dir / f"example_{row + 1:02d}")

    fig.tight_layout()
    return save_figure(fig, output_dir / "poster_qualitative")


def save_architecture(output_dir):
    set_poster_style()
    output_dir = Path(output_dir)
    markdown, rows, total = architecture_markdown()
    write_csv(output_dir / "architecture.csv", rows)
    (output_dir / "architecture.md").write_text(markdown, encoding="utf-8")
    (output_dir / "architecture.json").write_text(
        json.dumps({"total_params": total, "layers": rows}, indent=2, ensure_ascii=False)
    )

    fig, axis = plt.subplots(figsize=(10.8, 6.8))
    axis.axis("off")
    axis.set_title(f"U-Net, {total:,} параметров".replace(",", " "), loc="left", pad=12)
    table = axis.table(
        cellText=[
            [
                row["name"],
                row["op"],
                row["kernel"],
                row["stride"],
                row["padding"],
                str(row["channels"]),
                row["spatial"],
                f"{row['params']:,}".replace(",", " "),
            ]
            for row in rows
        ],
        colLabels=["Блок", "Операция", "Ядро", "Шаг", "Pad", "Каналы", "Размер", "Параметры"],
        loc="upper left",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.35)
    table.auto_set_column_width(list(range(8)))
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#ddddd8")
        if row == 0:
            cell.set_facecolor("#eef2f5")
            cell.set_text_props(weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f7f7f4")
        else:
            cell.set_facecolor("white")
    return save_figure(fig, output_dir / "poster_architecture")


def redraw_experiment(output_dir):
    output_dir = Path(output_dir)
    run_dirs = sorted(path for path in output_dir.glob("run_*") if path.is_dir())
    histories = []
    test_rows = []
    for run_dir in run_dirs:
        history_path = run_dir / "history.json"
        test_path = run_dir / "test_metrics.json"
        if history_path.exists():
            histories.append(json.loads(history_path.read_text()))
            save_run_curves(histories[-1], run_dir)
        if test_path.exists():
            test_rows.append(json.loads(test_path.read_text()))
    payload = save_confidence_tables(histories, test_rows, output_dir)
    if histories:
        save_ci_curves(
            histories,
            output_dir,
            caption=f"Среднее и 95% ДИ по {len(histories)} прогонам. Источник: val_confidence_intervals.csv",
        )
    stats = payload.get("test", {})
    if test_rows:
        stats = save_test_ci(
            test_rows,
            output_dir,
            caption=f"n = {len(test_rows)}, 95% ДИ Стьюдента. Цифры: test_confidence_intervals.csv",
        )
    save_architecture(output_dir)
    return stats
