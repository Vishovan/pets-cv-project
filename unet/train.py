import json
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

UNET_DIR = Path(__file__).resolve().parent
if str(UNET_DIR) not in sys.path:
    sys.path.insert(0, str(UNET_DIR))

import config
import figures
from dataset import IGNORE, PetDataset, collect_image_ids
from model import UNet, count_parameters


def experiment_name():
    name = getattr(config, "EXPERIMENT_NAME", "") or ""
    if name:
        return name
    return "full" if not config.SUBSET_SIZE else f"subset_{config.SUBSET_SIZE}"


def run_seeds():
    seeds = tuple(getattr(config, "RUN_SEEDS", (42, 21, 7)))
    n_runs = max(int(getattr(config, "NUM_RUNS", len(seeds))), 1)
    return seeds[:n_runs]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _cpu_byte_tensor(value):
    if not isinstance(value, torch.Tensor):
        return None
    return value.detach().cpu().contiguous().byte()


def restore_rng(state):
    """RNG из чекпоинта необязателен: веса и Adam важнее. Ошибка не должна ронять resume."""
    if not isinstance(state, dict):
        return
    try:
        random.setstate(state["python"])
    except Exception:
        pass
    try:
        np.random.set_state(state["numpy"])
    except Exception:
        pass
    try:
        torch_state = _cpu_byte_tensor(state.get("torch"))
        if torch_state is not None and torch_state.numel() > 0:
            torch.set_rng_state(torch_state)
    except Exception as error:
        print(f"RNG PyTorch пропущен: {error}", flush=True)
    try:
        if torch.cuda.is_available() and state.get("cuda") is not None:
            cuda_state = state["cuda"]
            if isinstance(cuda_state, (list, tuple)):
                converted = [_cpu_byte_tensor(item) for item in cuda_state]
                if all(item is not None for item in converted):
                    torch.cuda.set_rng_state_all(converted)
    except Exception:
        pass


def move_optimizer_to_device(optimizer, device):
    for param_state in optimizer.state.values():
        for key, value in param_state.items():
            if torch.is_tensor(value):
                param_state[key] = value.to(device)


def save_training_state(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_training_state(path, device):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "model" in payload:
        return payload
    return payload


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_ids(image_ids, seed=None):
    ids = list(image_ids)
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    if config.SUBSET_SIZE and config.SUBSET_SIZE < len(ids):
        ids = rng.choice(ids, size=config.SUBSET_SIZE, replace=False).tolist()
    rng.shuffle(ids)
    n_total = len(ids)
    if n_total < 3:
        raise ValueError("Нужно хотя бы 3 изображения для train/val/test")

    train_frac = float(getattr(config, "TRAIN_SPLIT", 0.7))
    val_frac = float(getattr(config, "VAL_SPLIT", 0.15))
    n_train = int(round(n_total * train_frac))
    n_val = int(round(n_total * val_frac))
    n_train = min(max(n_train, 1), n_total - 2)
    n_val = min(max(n_val, 1), n_total - n_train - 1)
    n_test = n_total - n_train - n_val
    return ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]


def crop_like(tensor, output_h, output_w):
    height, width = tensor.shape[-2:]
    if height == output_h and width == output_w:
        return tensor
    top = (height - output_h) // 2
    left = (width - output_w) // 2
    if tensor.ndim == 2:
        return tensor[top:top + output_h, left:left + output_w]
    if tensor.ndim == 3:
        return tensor[:, top:top + output_h, left:left + output_w]
    return tensor[:, :, top:top + output_h, left:left + output_w]


def weighted_cross_entropy(logits, targets, weights):
    loss = F.cross_entropy(logits, targets, reduction="none", ignore_index=IGNORE)
    valid = (targets != IGNORE).float()
    loss = loss * weights * valid
    return loss.sum() / (valid.sum() + 1e-8)


def empty_stats():
    return {
        "loss": 0.0,
        "batches": 0,
        "correct": 0,
        "valid": 0,
        "inter": [0, 0],
        "union": [0, 0],
        "pred": [0, 0],
        "gt": [0, 0],
    }


def update_stats(stats, logits, targets, loss):
    prediction = logits.argmax(dim=1)
    valid = targets != IGNORE
    prediction = prediction[valid]
    targets = targets[valid]

    stats["loss"] += loss.item()
    stats["batches"] += 1
    stats["correct"] += (prediction == targets).sum().item()
    stats["valid"] += prediction.numel()
    for class_id in (0, 1):
        predicted_class = prediction == class_id
        target_class = targets == class_id
        stats["inter"][class_id] += (predicted_class & target_class).sum().item()
        stats["union"][class_id] += (predicted_class | target_class).sum().item()
        stats["pred"][class_id] += predicted_class.sum().item()
        stats["gt"][class_id] += target_class.sum().item()


def metrics_from_stats(stats):
    pixel_acc = stats["correct"] / max(stats["valid"], 1)
    ious = []
    dices = []
    for class_id in (0, 1):
        ious.append(stats["inter"][class_id] / max(stats["union"][class_id], 1))
        dices.append(
            2 * stats["inter"][class_id] / max(stats["pred"][class_id] + stats["gt"][class_id], 1)
        )
    precision = stats["inter"][1] / max(stats["pred"][1], 1)
    recall = stats["inter"][1] / max(stats["gt"][1], 1)
    return {
        "loss": stats["loss"] / max(stats["batches"], 1),
        "pixel_acc": pixel_acc,
        "iou_pet": ious[1],
        "dice_pet": dices[1],
        "miou": sum(ious) / 2,
        "precision_pet": precision,
        "recall_pet": recall,
    }


def make_loader(dataset, shuffle, device, seed=0):
    generator = torch.Generator()
    generator.manual_seed(int(seed))

    def worker_init_fn(worker_id):
        worker_seed = int(seed) + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=getattr(config, "NUM_WORKERS", 0),
        pin_memory=device.type == "cuda",
        generator=generator,
        worker_init_fn=worker_init_fn,
    )


def run_epoch(model, loader, optimizer, device, train):
    model.train(train)
    stats = empty_stats()
    phase = "train" if train else "val"

    for step, (images, targets, weights) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        weights = weights.to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            with nullcontext():
                logits = model(images)
                _, _, out_h, out_w = logits.shape
                targets = crop_like(targets, out_h, out_w)
                weights = crop_like(weights, out_h, out_w)
                loss = weighted_cross_entropy(logits, targets, weights)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        update_stats(stats, logits.detach(), targets, loss.detach())
        if step % config.LOG_EVERY == 0 or step == len(loader):
            seen = metrics_from_stats(stats)
            print(
                f"  {phase} {step}/{len(loader)} | "
                f"loss {seen['loss']:.4f} | IoU {seen['iou_pet']:.3f} | "
                f"Dice {seen['dice_pet']:.3f} | P {seen['precision_pet']:.3f} | "
                f"R {seen['recall_pet']:.3f}",
                flush=True,
            )

    return metrics_from_stats(stats)


def empty_history():
    return {
        "train_loss": [],
        "val_loss": [],
        "val_iou_pet": [],
        "val_dice_pet": [],
        "val_miou": [],
        "val_pixel_acc": [],
        "val_precision_pet": [],
        "val_recall_pet": [],
    }


def append_history(history, train_metrics, val_metrics):
    history["train_loss"].append(train_metrics["loss"])
    history["val_loss"].append(val_metrics["loss"])
    history["val_iou_pet"].append(val_metrics["iou_pet"])
    history["val_dice_pet"].append(val_metrics["dice_pet"])
    history["val_miou"].append(val_metrics["miou"])
    history["val_pixel_acc"].append(val_metrics["pixel_acc"])
    history["val_precision_pet"].append(val_metrics["precision_pet"])
    history["val_recall_pet"].append(val_metrics["recall_pet"])


def evaluate_split(model, loader, device):
    return run_epoch(model, loader, optimizer=None, device=device, train=False)


def write_status(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def dump_split(output_dir, seed, train_ids, val_ids, test_ids):
    payload = {
        "seed": seed,
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "n_test": len(test_ids),
        "train_head": train_ids[:10],
        "val_head": val_ids[:10],
        "test_head": test_ids[:10],
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
    }
    (output_dir / "split.json").write_text(json.dumps(payload, indent=2))
    split_rows = []
    for name, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        for image_id in ids:
            split_rows.append({"seed": seed, "split": name, "image_id": image_id})
    figures.write_csv(output_dir / "split.csv", split_rows)
    return payload


def pack_state(epoch, model, optimizer, scheduler, history, best_iou, seed, run_name, split):
    return {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "history": history,
        "best_iou": best_iou,
        "seed": seed,
        "run_name": run_name,
        "split": split,
        "rng": capture_rng(),
        "num_epochs": config.NUM_EPOCHS,
        "learning_rate": config.LEARNING_RATE,
    }


def train_one_run(device, train_ids, val_ids, test_ids, seed, run_name, output_dir, checkpoint_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = checkpoint_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    split_payload = dump_split(output_dir, seed, train_ids, val_ids, test_ids)
    dump_split(checkpoint_dir, seed, train_ids, val_ids, test_ids)
    print(
        f"{run_name} | seed {seed} | train {len(train_ids)} | val {len(val_ids)} | "
        f"test {len(test_ids)} | head train: {', '.join(train_ids[:5])}",
        flush=True,
    )

    set_seed(seed)
    train_dataset = PetDataset(
        config.IMAGE_DIR,
        config.MASK_DIR,
        image_size=config.IMAGE_SIZE,
        output_size=config.OUTPUT_SIZE,
        augment=config.APPLY_AUGMENTATION,
        image_ids=train_ids,
    )
    val_dataset = PetDataset(
        config.IMAGE_DIR,
        config.MASK_DIR,
        image_size=config.IMAGE_SIZE,
        output_size=config.OUTPUT_SIZE,
        augment=False,
        image_ids=val_ids,
    )
    test_dataset = PetDataset(
        config.IMAGE_DIR,
        config.MASK_DIR,
        image_size=config.IMAGE_SIZE,
        output_size=config.OUTPUT_SIZE,
        augment=False,
        image_ids=test_ids,
    )

    train_loader = make_loader(train_dataset, shuffle=True, device=device, seed=seed)
    val_loader = make_loader(val_dataset, shuffle=False, device=device, seed=seed)
    test_loader = make_loader(test_dataset, shuffle=False, device=device, seed=seed)

    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(config.NUM_EPOCHS, 1)
    )

    history = empty_history()
    best_iou = -1.0
    start_epoch = 1
    best_path = checkpoint_dir / "unet_best.pth"
    last_path = checkpoint_dir / "unet_last.pth"
    last_bundle = checkpoint_dir / "checkpoint_last.pt"
    best_bundle = checkpoint_dir / "checkpoint_best.pt"
    history_path = output_dir / "history.json"
    status_path = output_dir / "status.json"

    print(f"Ищу продолжение в {checkpoint_dir}", flush=True)
    for marker in (last_bundle, last_path, best_path, history_path, status_path):
        print(f"  {'есть' if marker.exists() else 'нет '} {marker.name}", flush=True)

    resume = getattr(config, "RESUME", True)
    if resume and last_bundle.exists():
        payload = load_training_state(last_bundle, device)
        model.load_state_dict(payload["model"])
        model.to(device)
        optimizer.load_state_dict(payload["optimizer"])
        move_optimizer_to_device(optimizer, device)
        scheduler.load_state_dict(payload["scheduler"])
        history = payload.get("history") or empty_history()
        best_iou = float(payload.get("best_iou", -1.0))
        start_epoch = int(payload.get("epoch", 0)) + 1
        try:
            restore_rng(payload.get("rng"))
        except Exception as error:
            print(f"RNG пропущен: {error}", flush=True)
        print(
            f"Восстановил {run_name} из {last_bundle}, следующая эпоха "
            f"{start_epoch}/{config.NUM_EPOCHS}, лучший IoU pet {best_iou:.3f}",
            flush=True,
        )
    elif resume and last_path.exists():
        weights = load_training_state(last_path, device)
        if isinstance(weights, dict) and "model" in weights:
            model.load_state_dict(weights["model"])
            if "optimizer" in weights:
                optimizer.load_state_dict(weights["optimizer"])
                move_optimizer_to_device(optimizer, device)
            if "scheduler" in weights:
                scheduler.load_state_dict(weights["scheduler"])
            history = weights.get("history") or empty_history()
            best_iou = float(weights.get("best_iou", -1.0))
            start_epoch = int(weights.get("epoch", 0)) + 1
        else:
            model.load_state_dict(weights)
        if history_path.exists():
            history = json.loads(history_path.read_text() or "{}")
            if history.get("train_loss"):
                start_epoch = len(history["train_loss"]) + 1
                best_iou = max(history.get("val_iou_pet") or [best_iou])
        elif status_path.exists():
            status = json.loads(status_path.read_text())
            start_epoch = int(status.get("next_epoch") or (int(status.get("epoch", 0)) + 1))
            best_iou = float(status.get("best_iou", best_iou))
        else:
            epoch_files = sorted((checkpoint_dir / "weights").glob("epoch_*.pth"))
            if epoch_files:
                start_epoch = int(epoch_files[-1].stem.split("_")[-1]) + 1
        print(
            f"Восстановил веса {last_path}, эпоха {start_epoch}/{config.NUM_EPOCHS}",
            flush=True,
        )
    elif resume:
        print(
            "Чекпоинта нет: обучение с эпохи 1. "
            "Если веса скачивали на компьютер, загрузите zip обратно в "
            f"{checkpoint_dir.parent}.",
            flush=True,
        )

    if start_epoch > config.NUM_EPOCHS:
        print(f"{run_name}: уже обучено {start_epoch - 1} эпох", flush=True)
    else:
        for epoch in range(start_epoch, config.NUM_EPOCHS + 1):
            started = time.perf_counter()
            print(f"\n{run_name} | seed {seed} | эпоха {epoch}/{config.NUM_EPOCHS}", flush=True)
            train_metrics = run_epoch(model, train_loader, optimizer, device, train=True)
            val_metrics = run_epoch(model, val_loader, optimizer, device, train=False)
            elapsed = time.perf_counter() - started
            append_history(history, train_metrics, val_metrics)
            scheduler.step()

            print(
                f"Эпоха {epoch}/{config.NUM_EPOCHS} | "
                f"train loss {train_metrics['loss']:.4f} | "
                f"val loss {val_metrics['loss']:.4f} | "
                f"IoU {val_metrics['iou_pet']:.3f} | "
                f"Dice {val_metrics['dice_pet']:.3f} | "
                f"P {val_metrics['precision_pet']:.3f} | "
                f"R {val_metrics['recall_pet']:.3f} | "
                f"mIoU {val_metrics['miou']:.3f} | "
                f"pixel acc {val_metrics['pixel_acc']:.3f} | "
                f"{elapsed:.0f} сек",
                flush=True,
            )

            if val_metrics["iou_pet"] > best_iou:
                best_iou = val_metrics["iou_pet"]
                torch.save(model.state_dict(), best_path)
                print(f"Лучшая модель, IoU pet {best_iou:.3f}", flush=True)

            state = pack_state(
                epoch, model, optimizer, scheduler, history, best_iou, seed, run_name, split_payload
            )
            torch.save(model.state_dict(), last_path)
            torch.save(model.state_dict(), weights_dir / f"epoch_{epoch:02d}.pth")
            save_training_state(last_bundle, state)
            save_training_state(weights_dir / f"epoch_{epoch:02d}.pt", state)
            if val_metrics["iou_pet"] >= best_iou and best_path.exists():
                save_training_state(best_bundle, state)

            figures.save_run_tables(history, {}, output_dir, run_name, seed)
            write_status(
                output_dir / "status.json",
                {
                    "run": run_name,
                    "seed": seed,
                    "epoch": epoch,
                    "next_epoch": epoch + 1,
                    "best_iou": best_iou,
                    "finished": epoch >= config.NUM_EPOCHS,
                    "checkpoint": str(last_bundle),
                },
            )

    if not best_path.exists():
        torch.save(model.state_dict(), best_path)
    model.load_state_dict(load_training_state(best_path, device))
    print(f"\n{run_name} | тест по лучшему чекпоинту, seed {seed}", flush=True)
    test_metrics = evaluate_split(model, test_loader, device)
    test_metrics["best_val_iou_pet"] = best_iou
    test_metrics["seed"] = seed
    figures.save_run_tables(history, test_metrics, output_dir, run_name, seed)
    figures.save_run_curves(history, output_dir)
    write_status(
        output_dir / "status.json",
        {
            "run": run_name,
            "seed": seed,
            "epoch": config.NUM_EPOCHS,
            "best_iou": best_iou,
            "finished": True,
            "test": test_metrics,
            "checkpoint": str(last_bundle),
        },
    )
    print(
        f"{run_name} тест | loss {test_metrics['loss']:.4f} | "
        f"IoU {test_metrics['iou_pet']:.3f} | Dice {test_metrics['dice_pet']:.3f} | "
        f"P {test_metrics['precision_pet']:.3f} | R {test_metrics['recall_pet']:.3f}",
        flush=True,
    )
    return history, test_metrics, best_path, test_dataset


def write_combined_tables(output_dir, run_rows, test_rows):
    figures.write_csv(output_dir / "metrics_all_runs.csv", run_rows)
    figures.write_csv(output_dir / "test_metrics_all_runs.csv", test_rows)


def main():
    device = get_device()
    name = experiment_name()
    output_root = config.OUTPUT_DIR / name
    checkpoint_root = config.CHECKPOINT_DIR / name
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    seeds = run_seeds()
    print("Device:", device, flush=True)
    print(
        f"Эксперимент: {name} | данные: {'все пары' if not config.SUBSET_SIZE else config.SUBSET_SIZE} | "
        f"эпохи: {config.NUM_EPOCHS} | прогоны: {len(seeds)} | сиды сплита: {seeds} | "
        f"аугментации: {config.APPLY_AUGMENTATION} | "
        f"поворот ±{config.AUG_ROTATION_DEG}° | сдвиг {config.AUG_SHIFT} | "
        f"elastic {config.ELASTIC_GRID}×{config.ELASTIC_GRID} σ={config.ELASTIC_SIGMA}",
        flush=True,
    )
    print(f"Параметров U-Net: {count_parameters():,}".replace(",", " "), flush=True)

    image_ids = collect_image_ids(config.IMAGE_DIR, config.MASK_DIR)
    print(f"Всего пар: {len(image_ids)}", flush=True)

    histories = []
    test_rows = []
    metric_rows = []
    splits = {}
    ci_payload = {}
    best_model_path = None
    test_dataset = None
    last_split_sizes = {"train": 0, "val": 0, "test": 0}

    for run_index, seed in enumerate(seeds):
        run_name = f"run_{run_index + 1:02d}_seed_{seed}"
        train_ids, val_ids, test_ids = split_ids(image_ids, seed=seed)
        last_split_sizes = {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)}
        splits[str(seed)] = {
            "run": run_name,
            "n_train": len(train_ids),
            "n_val": len(val_ids),
            "n_test": len(test_ids),
            "train_head": train_ids[:10],
            "val_head": val_ids[:10],
            "test_head": test_ids[:10],
            "train": train_ids,
            "val": val_ids,
            "test": test_ids,
        }
        (output_root / "splits.json").write_text(json.dumps(splits, indent=2))
        history, test_metrics, best_path, test_dataset = train_one_run(
            device,
            train_ids,
            val_ids,
            test_ids,
            seed,
            run_name,
            output_root / run_name,
            checkpoint_root / run_name,
        )
        histories.append(history)
        best_model_path = best_path
        test_rows.append({"run": run_name, "seed": seed, **test_metrics})
        for row in figures.history_to_rows(history):
            metric_rows.append({"run": run_name, "seed": seed, **row})

        write_combined_tables(output_root, metric_rows, test_rows)
        ci_payload = figures.save_confidence_tables(histories, test_rows, output_root)
        figures.save_ci_curves(
            histories,
            output_root,
            caption=f"Среднее и 95% ДИ, n = {len(histories)}, сиды {seeds[:len(histories)]}. "
            f"Цифры: val_confidence_intervals.csv",
        )
        if test_rows:
            figures.save_test_ci(
                test_rows,
                output_root,
                caption=f"n = {len(test_rows)}, 95% ДИ Стьюдента. Цифры: test_confidence_intervals.csv",
            )

    figures.save_architecture(output_root)

    if best_model_path is not None and test_dataset is not None:
        model = UNet().to(device)
        model.load_state_dict(load_training_state(best_model_path, device))
        figures.save_qualitative(model, test_dataset, device, output_root)

    test_stats = ci_payload.get("test", {}) if histories else {}
    summary = {
        "experiment": name,
        "seeds": list(seeds),
        "n_runs": len(histories),
        "n_train": last_split_sizes["train"],
        "n_val": last_split_sizes["val"],
        "n_test": last_split_sizes["test"],
        "params": count_parameters(),
        "test": test_stats,
        "confidence_file": str(output_root / "confidence_intervals.json"),
        "splits_file": str(output_root / "splits.json"),
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\nГотово.", flush=True)
    if test_stats.get("iou_pet") and test_stats["iou_pet"]["mean"] is not None:
        iou = test_stats["iou_pet"]
        dice = test_stats["dice_pet"]
        print(
            f"Тест IoU pet: {iou['mean']:.3f} [{iou['low']:.3f}, {iou['high']:.3f}]",
            flush=True,
        )
        print(
            f"Тест Dice pet: {dice['mean']:.3f} [{dice['low']:.3f}, {dice['high']:.3f}]",
            flush=True,
        )
    print(f"Кривые: {output_root / 'poster_val_iou_dice.png'}", flush=True)
    print(f"Цифры: {output_root / 'metrics_all_runs.csv'}", flush=True)
    print(f"ДИ val: {output_root / 'val_confidence_intervals.csv'}", flush=True)
    print(f"ДИ test: {output_root / 'test_confidence_intervals.csv'}", flush=True)
    print(f"Сплиты: {output_root / 'splits.json'}", flush=True)
    print(f"Тест: {output_root / 'test_metrics_all_runs.csv'}", flush=True)
    print(f"Архитектура: {output_root / 'architecture.csv'}", flush=True)
    return summary


if __name__ == "__main__":
    main()
