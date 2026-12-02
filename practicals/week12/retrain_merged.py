"""
Retrain YOLO11s on merged dataset (week7 + week12 extra images).
Then compress for ESP32 and evaluate.

Run from week12/:
    python retrain_merged.py
"""

import shutil
import os
from pathlib import Path
from ultralytics import YOLO

# ============ ШЛЯХИ ============

# Week7 dataset (original)
W7_IMAGES_TRAIN = Path("../week7/detection/colonies_annotation/ultralytics_ready/images/train")
W7_IMAGES_VAL   = Path("../week7/detection/colonies_annotation/ultralytics_ready/images/val")
W7_LABELS_TRAIN = Path("../week7/detection/colonies_annotation/ultralytics_ready/labels/train")
W7_LABELS_VAL   = Path("../week7/detection/colonies_annotation/ultralytics_ready/labels/val")

# Week12 extra images — ЗМІНИ якщо структура інша
# Подивись що у тебе в week12/images/ та week12/labels/ (або merged_labels/)
W12_IMAGES = Path("images")          # week12/images/ (train+val разом або окремо)
W12_LABELS = Path("merged_labels")   # week12/merged_labels/

# Якщо week12 має train/val окремо:
# W12_IMAGES_TRAIN = Path("images/train")
# W12_IMAGES_VAL   = Path("images/val")
# W12_LABELS_TRAIN = Path("labels/train")
# W12_LABELS_VAL   = Path("labels/val")

# Pretrained checkpoint (starting point for retraining)
PRETRAIN_PT = Path("../week7/homework_extra/runs/yolo11s_1280/weights/best.pt")

# Training config
IMGSZ = 1280
EPOCHS = 50
BATCH = 8   # зменши якщо не вистачає VRAM (RTX 5070 = 12 GB)
DEVICE = 0  # GPU

# ===================================


def setup_merged_dataset():
    """Merge week7 + week12 images into one dataset."""
    merged = Path("merged_dataset")
    for split in ["train", "val"]:
        (merged / "images" / split).mkdir(parents=True, exist_ok=True)
        (merged / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 1. Copy week7 data
    print("Copying week7 train images...")
    if W7_IMAGES_TRAIN.exists():
        for f in W7_IMAGES_TRAIN.iterdir():
            shutil.copy2(f, merged / "images" / "train" / f.name)
    if W7_LABELS_TRAIN.exists():
        for f in W7_LABELS_TRAIN.iterdir():
            shutil.copy2(f, merged / "labels" / "train" / f.name)

    print("Copying week7 val images...")
    if W7_IMAGES_VAL.exists():
        for f in W7_IMAGES_VAL.iterdir():
            shutil.copy2(f, merged / "images" / "val" / f.name)
    if W7_LABELS_VAL.exists():
        for f in W7_LABELS_VAL.iterdir():
            shutil.copy2(f, merged / "labels" / "val" / f.name)

    # 2. Copy week12 extra data → train (all go to train to increase training set)
    print("Copying week12 extra images to train...")

    # Option A: week12 has flat images/ folder
    if W12_IMAGES.exists() and not (W12_IMAGES / "train").exists():
        for f in W12_IMAGES.iterdir():
            if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'):
                dst = merged / "images" / "train" / f"w12_{f.name}"
                shutil.copy2(f, dst)
    # Option B: week12 has images/train and images/val
    elif (W12_IMAGES / "train").exists():
        for f in (W12_IMAGES / "train").iterdir():
            if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'):
                dst = merged / "images" / "train" / f"w12_{f.name}"
                shutil.copy2(f, dst)
        if (W12_IMAGES / "val").exists():
            for f in (W12_IMAGES / "val").iterdir():
                if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'):
                    dst = merged / "images" / "val" / f"w12_{f.name}"
                    shutil.copy2(f, dst)

    # Copy week12 labels
    if W12_LABELS.exists():
        for f in W12_LABELS.iterdir():
            if f.suffix == '.txt':
                dst = merged / "labels" / "train" / f"w12_{f.name}"
                shutil.copy2(f, dst)

    # Count
    n_train = len(list((merged / "images" / "train").glob("*")))
    n_val = len(list((merged / "images" / "val").glob("*")))
    print(f"\nMerged dataset: {n_train} train / {n_val} val images")

    # 3. Write YAML
    yaml_path = merged / "colonies_merged.yaml"
    yaml_path.write_text(
        f"path: {merged.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: colony\n"
    )
    print(f"YAML: {yaml_path}")
    return str(yaml_path)


def main():
    # 1. Merge datasets
    print("=" * 60)
    print("STEP 1: Merging datasets")
    print("=" * 60)
    data_yaml = setup_merged_dataset()

    # 2. Retrain
    print("\n" + "=" * 60)
    print("STEP 2: Retraining YOLO11s")
    print("=" * 60)
    model = YOLO(str(PRETRAIN_PT))
    print(f"Starting from: {PRETRAIN_PT}")
    print(f"imgsz={IMGSZ}, epochs={EPOCHS}, batch={BATCH}, device={DEVICE}")

    results = model.train(
        data=data_yaml,
        imgsz=IMGSZ,
        epochs=EPOCHS,
        batch=BATCH,
        device=DEVICE,
        project="runs_retrained",
        name="yolo11s_merged_1280",
        patience=10,
        save=True,
        plots=True,
    )

    best_pt = Path("runs_retrained/yolo11s_merged_1280/weights/best.pt")
    print(f"\nBest checkpoint: {best_pt}")

    # 3. Evaluate at native resolution
    print("\n" + "=" * 60)
    print("STEP 3: Evaluate retrained model at imgsz=1280")
    print("=" * 60)
    retrained = YOLO(str(best_pt))
    metrics_1280 = retrained.val(data=data_yaml, imgsz=1280, verbose=True)
    print(f"  mAP50={metrics_1280.box.map50:.4f}  mAP50-95={metrics_1280.box.map:.4f}")

    # 4. Compress for ESP32
    print("\n" + "=" * 60)
    print("STEP 4: Compress for ESP32 (imgsz=224)")
    print("=" * 60)

    # FP32
    fp32_path = retrained.export(format="tflite", imgsz=224)
    print(f"FP32: {fp32_path}")

    # INT8
    int8_path = retrained.export(format="tflite", imgsz=224, int8=True, data=data_yaml)
    print(f"INT8: {int8_path}")

    # 5. Evaluate compressed at 224
    print("\n" + "=" * 60)
    print("STEP 5: Evaluate compressed models at imgsz=224")
    print("=" * 60)

    for name, path in [("Original .pt @224", str(best_pt)),
                        ("FP32 TFLite", str(fp32_path)),
                        ("INT8 TFLite", str(int8_path))]:
        m = YOLO(path)
        r = m.val(data=data_yaml, imgsz=224, verbose=False)
        sz = Path(path).stat().st_size / (1024*1024)
        print(f"{name:25s}  {sz:8.2f} MiB  P={r.box.mp:.4f}  R={r.box.mr:.4f}  "
              f"mAP50={r.box.map50:.4f}  mAP50-95={r.box.map:.4f}")

    print("\nDone! Update report with these numbers.")


if __name__ == "__main__":
    main()
