"""
YOLO colony detection improvement experiments.
Run locally with GPU.

Usage:
    python homework_extra/yolo_improve.py

Runs 4 experiments sequentially and saves results to homework_extra/improvement_results.json
"""
import json, os, sys, shutil
from pathlib import Path

# ── config ──────────────────────────────────────────────────────────────
WEEK7 = Path(__file__).resolve().parent.parent
DATA_YAML = WEEK7 / "detection" / "colonies_annotation" / "ultralytics_ready" / "colonies.yaml"
HW_EXTRA = WEEK7 / "homework_extra"
SEED = 221026
EPOCHS = 100
PATIENCE = 30
MAX_DET = 600

# fix path in yaml if needed (Anna had an absolute Windows path)
def fix_yaml():
    text = DATA_YAML.read_text()
    ul_dir = DATA_YAML.parent
    if str(ul_dir) not in text:
        new_text = text.split("\n")
        new_text[0] = f"path: {ul_dir}"
        DATA_YAML.write_text("\n".join(new_text))
        print(f"Fixed data.yaml path → {ul_dir}")

# ── experiments ─────────────────────────────────────────────────────────
EXPERIMENTS = {
    # 1. Baseline reproduction (same as Anna's YOLO11n but on your GPU)
    "baseline_640": dict(
        model="yolo11n.pt",
        imgsz=640,
        batch=8,
        extra=dict(),
        desc="YOLO11n baseline, imgsz=640",
    ),
    # 2. Larger image size — the single biggest expected improvement
    "imgsz_1280": dict(
        model="yolo11n.pt",
        imgsz=1280,
        batch=4,  # lower batch for memory
        extra=dict(),
        desc="YOLO11n, imgsz=1280 (2x resolution)",
    ),
    # 3. imgsz=1280 + augmentation tuning for dense small objects
    "imgsz_1280_aug": dict(
        model="yolo11n.pt",
        imgsz=1280,
        batch=4,
        extra=dict(
            mosaic=0.5,       # less aggressive mosaic (default 1.0)
            scale=0.3,        # less scale jitter
            copy_paste=0.2,   # paste colonies from other images
            degrees=10,       # mild rotation
            flipud=0.5,       # vertical flip (plates are rotationally symmetric)
        ),
        desc="YOLO11n, imgsz=1280 + tuned augmentation",
    ),
    # 4. Larger model (small instead of nano) at imgsz=1280
    "yolo11s_1280": dict(
        model="yolo11s.pt",
        imgsz=1280,
        batch=4,
        extra=dict(
            mosaic=0.5,
            scale=0.3,
            copy_paste=0.2,
        ),
        desc="YOLO11s, imgsz=1280 + tuned augmentation",
    ),
}

def run_experiment(name, cfg):
    from ultralytics import YOLO
    print(f"\n{'='*60}")
    print(f"Experiment: {name} — {cfg['desc']}")
    print(f"{'='*60}")

    model = YOLO(cfg["model"])
    train_args = dict(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        seed=SEED,
        patience=PATIENCE,
        max_det=MAX_DET,
        project=str(HW_EXTRA / "runs"),
        name=name,
        exist_ok=True,
        verbose=True,
    )
    train_args.update(cfg["extra"])

    results = model.train(**train_args)

    # Validate
    metrics = model.val(data=str(DATA_YAML), imgsz=cfg["imgsz"], max_det=MAX_DET)

    return {
        "name": name,
        "desc": cfg["desc"],
        "model": cfg["model"],
        "imgsz": cfg["imgsz"],
        "batch": cfg["batch"],
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
    }


def run_sahi_eval(best_weights, imgsz=1280):
    """Run SAHI sliced inference on the validation set."""
    try:
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
    except ImportError:
        print("\nSAHI not installed. Run: pip install sahi")
        print("Skipping SAHI evaluation.")
        return None

    from ultralytics import YOLO
    import numpy as np

    print(f"\n{'='*60}")
    print("SAHI sliced inference evaluation")
    print(f"{'='*60}")

    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(best_weights),
        confidence_threshold=0.1,
        device="cpu",  # change to "cuda:0" if GPU available
    )

    val_img_dir = DATA_YAML.parent / "images" / "val"
    val_lab_dir = DATA_YAML.parent / "labels" / "val"

    total_tp, total_fp, total_fn = 0, 0, 0
    iou_threshold = 0.5

    for img_f in sorted(val_img_dir.iterdir()):
        if img_f.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            continue

        result = get_sliced_prediction(
            str(img_f),
            detection_model,
            slice_height=320,
            slice_width=320,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
        )

        # Load GT
        lab_f = val_lab_dir / (img_f.stem + ".txt")
        from PIL import Image as PILImage
        im = PILImage.open(img_f)
        w, h = im.size

        gt_boxes = []
        if lab_f.exists():
            for line in open(lab_f):
                parts = line.strip().split()
                if len(parts) >= 5:
                    cx, cy, bw, bh = [float(x) for x in parts[1:5]]
                    x1 = (cx - bw/2) * w
                    y1 = (cy - bh/2) * h
                    x2 = (cx + bw/2) * w
                    y2 = (cy + bh/2) * h
                    gt_boxes.append([x1, y1, x2, y2])

        pred_boxes = []
        for pred in result.object_prediction_list:
            bb = pred.bbox
            pred_boxes.append([bb.minx, bb.miny, bb.maxx, bb.maxy])

        # Match predictions to GT
        matched_gt = set()
        tp = 0
        for pb in pred_boxes:
            best_iou = 0
            best_gi = -1
            for gi, gb in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                ix1 = max(pb[0], gb[0])
                iy1 = max(pb[1], gb[1])
                ix2 = min(pb[2], gb[2])
                iy2 = min(pb[3], gb[3])
                inter = max(0, ix2-ix1) * max(0, iy2-iy1)
                union = (pb[2]-pb[0])*(pb[3]-pb[1]) + (gb[2]-gb[0])*(gb[3]-gb[1]) - inter
                iou = inter / union if union > 0 else 0
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_iou >= iou_threshold:
                tp += 1
                matched_gt.add(best_gi)

        fp = len(pred_boxes) - tp
        fn = len(gt_boxes) - tp
        total_tp += tp
        total_fp += fp
        total_fn += fn

    prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

    print(f"SAHI results (IoU≥0.5): TP={total_tp}, FP={total_fp}, FN={total_fn}")
    print(f"Precision={prec:.3f}, Recall={rec:.3f}, F1={f1:.3f}")

    return {
        "name": "sahi_sliced",
        "desc": f"SAHI sliced inference (320x320, overlap 0.2) on best weights",
        "TP": total_tp, "FP": total_fp, "FN": total_fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "F1": round(f1, 4),
    }


def main():
    fix_yaml()

    all_results = []

    for name, cfg in EXPERIMENTS.items():
        try:
            result = run_experiment(name, cfg)
            all_results.append(result)
            print(f"\n→ {name}: P={result['precision']:.3f} R={result['recall']:.3f} "
                  f"mAP50={result['mAP50']:.3f} mAP50-95={result['mAP50-95']:.3f}")
        except Exception as e:
            print(f"\n✗ {name} failed: {e}")
            all_results.append({"name": name, "desc": cfg["desc"], "error": str(e)})

    # Find best weights for SAHI
    best = max([r for r in all_results if "error" not in r], key=lambda r: r["mAP50"], default=None)
    if best:
        best_weights = HW_EXTRA / "runs" / best["name"] / "weights" / "best.pt"
        if best_weights.exists():
            sahi_result = run_sahi_eval(best_weights, imgsz=best.get("imgsz", 1280))
            if sahi_result:
                all_results.append(sahi_result)

    # Save
    out_path = HW_EXTRA / "improvement_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n{'='*60}")
    print(f"All results saved to {out_path}")

    # Summary table
    print(f"\n{'Experiment':<25} {'P':>8} {'R':>8} {'mAP50':>8} {'mAP50-95':>10}")
    print("-" * 65)
    for r in all_results:
        if "error" in r:
            print(f"{r['name']:<25} {'FAILED':>8}")
        elif "mAP50" in r:
            print(f"{r['name']:<25} {r['precision']:>8.3f} {r['recall']:>8.3f} "
                  f"{r['mAP50']:>8.3f} {r.get('mAP50-95', 0):>10.3f}")
        else:
            print(f"{r['name']:<25} {r['precision']:>8.3f} {r['recall']:>8.3f} "
                  f"{'—':>8} {'F1='+str(r['F1']):>10}")


if __name__ == "__main__":
    main()
