"""Перерисовать постер из уже сохранённых CSV/JSON, без обучения."""

import sys
from pathlib import Path

UNET_DIR = Path(__file__).resolve().parent
if str(UNET_DIR) not in sys.path:
    sys.path.insert(0, str(UNET_DIR))

import config
import figures
from train import experiment_name


def main():
    output_dir = config.OUTPUT_DIR / experiment_name()
    print("Рисую из", output_dir)
    stats = figures.redraw_experiment(output_dir)
    print("Готово.")
    if stats.get("iou_pet"):
        iou = stats["iou_pet"]
        print(f"Тест IoU pet: {iou['mean']:.3f} [{iou['low']:.3f}, {iou['high']:.3f}]")
    print("PNG/PDF:", output_dir / "poster_val_iou_dice.png")
    print("Цифры:", output_dir / "metrics_all_runs.csv")
    print("ДИ:", output_dir / "confidence_intervals.json")
    print("Сплиты:", output_dir / "splits.json")


if __name__ == "__main__":
    main()
