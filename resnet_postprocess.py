import csv
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("/workspace/results/resnetunet_encoder_decoder")
SOURCE = Path("/workspace/resunet_encoder_decoder")
EXPORT = ROOT / "export"

text = (ROOT / "train.log").read_text(encoding="utf-8", errors="replace")
pattern = re.compile(
    r"Epoch\s+(\d+)/25.*?"
    r"Train Loss:\s*([0-9.]+)\s*\|\s*"
    r"Val Loss:\s*([0-9.]+)\s*\|\s*"
    r"Val IoU:\s*([0-9.]+)\s*\|\s*"
    r"Val Dice:\s*([0-9.]+)",
    re.DOTALL,
)
rows = [
    {
        "epoch": int(epoch),
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "val_iou": float(val_iou),
        "val_dice": float(val_dice),
    }
    for epoch, train_loss, val_loss, val_iou, val_dice in pattern.findall(text)
]
if len(rows) != 25:
    raise RuntimeError(f"Expected 25 completed epochs, parsed {len(rows)}")

test_match = re.search(
    r"Test Loss:\s*([0-9.]+)\s*\|\s*"
    r"Test IoU:\s*([0-9.]+)\s*\|\s*"
    r"Test Dice:\s*([0-9.]+)",
    text,
)
if not test_match:
    raise RuntimeError("Test metrics not found in log")
test = {
    "loss": float(test_match.group(1)),
    "iou": float(test_match.group(2)),
    "dice": float(test_match.group(3)),
}
best_row = max(rows, key=lambda row: row["val_iou"])
summary = {
    "model": "ResNetUNet encoder-decoder",
    "dataset": "Oxford-IIIT Pet",
    "epochs": 25,
    "seed": 42,
    "split": {"train": 3311, "val": 369, "test": 3669},
    "best_epoch": best_row["epoch"],
    "best_validation": best_row,
    "test": test,
}

if EXPORT.exists():
    shutil.rmtree(EXPORT)
(EXPORT / "figures").mkdir(parents=True)
(EXPORT / "checkpoints").mkdir()

with (EXPORT / "history.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(EXPORT / "history.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
with (EXPORT / "test_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(test))
    writer.writeheader()
    writer.writerow(test)
(EXPORT / "test_metrics.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
(EXPORT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

epochs = [row["epoch"] for row in rows]
for filename, keys, ylabel in (
    ("loss", ("train_loss", "val_loss"), "Loss"),
    ("validation_iou_dice", ("val_iou", "val_dice"), "Score"),
):
    fig, axis = plt.subplots(figsize=(9, 5.5), layout="constrained")
    for key in keys:
        axis.plot(epochs, [row[key] for row in rows], linewidth=2.2, label=key)
    axis.axvline(best_row["epoch"], color="0.4", linestyle="--", label=f"best epoch {best_row['epoch']}")
    axis.set(xlabel="Epoch", ylabel=ylabel)
    if ylabel == "Score":
        axis.set_ylim(0, 1)
    axis.grid(alpha=0.2)
    axis.legend()
    for extension in ("png", "pdf", "svg"):
        fig.savefig(EXPORT / "figures" / f"{filename}.{extension}", dpi=300)
    plt.close(fig)

fig, axis = plt.subplots(figsize=(7, 5), layout="constrained")
bars = axis.bar(["IoU", "Dice"], [test["iou"], test["dice"]], color=["#0072B2", "#009E73"])
axis.bar_label(bars, fmt="%.4f")
axis.set(ylabel="Test score", ylim=(0, 1))
axis.grid(axis="y", alpha=0.2)
for extension in ("png", "pdf", "svg"):
    fig.savefig(EXPORT / "figures" / f"test_metrics.{extension}", dpi=300)
plt.close(fig)

shutil.copy2(ROOT / "train.log", EXPORT / "train.log")
shutil.copy2(SOURCE / "train.py", EXPORT / "train.py")
shutil.copy2(SOURCE / "config.py", EXPORT / "config.py")
shutil.copy2(ROOT / "checkpoints" / "res_unet_best.pth", EXPORT / "checkpoints" / "res_unet_best.pth")
shutil.copy2(ROOT / "checkpoints" / "res_unet_last.pth", EXPORT / "checkpoints" / "res_unet_last.pth")
(EXPORT / "README.txt").write_text(
    "Complete metric tables and plots for the finished 25-epoch run.\n"
    "best/last weights are included. Per-epoch weights remain on the server and are omitted "
    "from this export because they total about 2.5 GB.\n",
    encoding="utf-8",
)
print(json.dumps(summary, indent=2))
