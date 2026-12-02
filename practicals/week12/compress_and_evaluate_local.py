"""
Practical 12 — Compress & Evaluate YOLO for ESP32
Запускати локально з week12/ директорії.

Використовує найкращу модель з Practical 7 (yolo11s_1280).
"""

import json
import os
from pathlib import Path
from ultralytics import YOLO

# ============ ШЛЯХИ — ЗМІНИ ЯКЩО ПОТРІБНО ============

# Найкраща модель з homework_extra (yolo11s, imgsz=1280, mAP50=0.245)
MODEL_PATH = "../week7/homework_extra/runs/yolo11s_1280/weights/best.pt"

# Датасет для валідації та INT8 калібрації
DATA_YAML = "../week7/detection/colonies_annotation/ultralytics_ready/colonies.yaml"
# Якщо такого файлу нема, спробуй цей:
# DATA_YAML = "../week7/homework_extra/colonies_local.yaml"

# Куди зберігати артефакти
OUTPUT_DIR = "esp32_artifacts"

# =====================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Завантажити оригінальну модель
    print(f"\n{'='*60}")
    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    pt_size = Path(MODEL_PATH).stat().st_size / (1024 * 1024)
    print(f"Original .pt size: {pt_size:.2f} MiB")
    print(f"Classes: {model.names}")

    # 2. Валідація оригінальної моделі (imgsz=224 для ESP32)
    print(f"\n{'='*60}")
    print("Evaluating ORIGINAL model at imgsz=224...")
    orig_metrics = model.val(data=DATA_YAML, imgsz=224, verbose=False)
    orig_results = {
        "precision": float(orig_metrics.box.mp),
        "recall": float(orig_metrics.box.mr),
        "mAP50": float(orig_metrics.box.map50),
        "mAP50-95": float(orig_metrics.box.map),
    }
    print(f"  P={orig_results['precision']:.4f}  R={orig_results['recall']:.4f}  "
          f"mAP50={orig_results['mAP50']:.4f}  mAP50-95={orig_results['mAP50-95']:.4f}")

    # 3. Експорт FP32 TFLite
    print(f"\n{'='*60}")
    print("Exporting FP32 TFLite (imgsz=224)...")
    fp32_path = model.export(format="tflite", imgsz=224)
    fp32_path = str(fp32_path)
    fp32_size = Path(fp32_path).stat().st_size / (1024 * 1024)
    print(f"FP32 TFLite: {fp32_path} ({fp32_size:.2f} MiB)")

    # Копіювати в output
    import shutil
    fp32_dst = os.path.join(OUTPUT_DIR, "best_fp32_224.tflite")
    shutil.copy2(fp32_path, fp32_dst)

    # 4. Експорт INT8 TFLite
    print(f"\n{'='*60}")
    print("Exporting INT8 TFLite (imgsz=224)...")
    int8_path = model.export(format="tflite", imgsz=224, int8=True, data=DATA_YAML)
    int8_path = str(int8_path)
    int8_size = Path(int8_path).stat().st_size / (1024 * 1024)
    print(f"INT8 TFLite: {int8_path} ({int8_size:.2f} MiB)")

    int8_dst = os.path.join(OUTPUT_DIR, "best_int8_224.tflite")
    shutil.copy2(int8_path, int8_dst)

    # 5. Валідація FP32
    print(f"\n{'='*60}")
    print("Evaluating FP32 TFLite...")
    fp32_model = YOLO(fp32_dst)
    fp32_metrics = fp32_model.val(data=DATA_YAML, imgsz=224, verbose=False)
    fp32_results = {
        "precision": float(fp32_metrics.box.mp),
        "recall": float(fp32_metrics.box.mr),
        "mAP50": float(fp32_metrics.box.map50),
        "mAP50-95": float(fp32_metrics.box.map),
    }
    print(f"  P={fp32_results['precision']:.4f}  R={fp32_results['recall']:.4f}  "
          f"mAP50={fp32_results['mAP50']:.4f}  mAP50-95={fp32_results['mAP50-95']:.4f}")

    # 6. Валідація INT8
    print(f"\n{'='*60}")
    print("Evaluating INT8 TFLite...")
    int8_model = YOLO(int8_dst)
    int8_metrics = int8_model.val(data=DATA_YAML, imgsz=224, verbose=False)
    int8_results = {
        "precision": float(int8_metrics.box.mp),
        "recall": float(int8_metrics.box.mr),
        "mAP50": float(int8_metrics.box.map50),
        "mAP50-95": float(int8_metrics.box.map),
    }
    print(f"  P={int8_results['precision']:.4f}  R={int8_results['recall']:.4f}  "
          f"mAP50={int8_results['mAP50']:.4f}  mAP50-95={int8_results['mAP50-95']:.4f}")

    # 7. Зберегти результати
    summary = {
        "model_source": MODEL_PATH,
        "imgsz_export": 224,
        "original_pt": {
            "size_MiB": round(pt_size, 2),
            **orig_results
        },
        "fp32_tflite": {
            "file": fp32_dst,
            "size_MiB": round(fp32_size, 2),
            **fp32_results
        },
        "int8_tflite": {
            "file": int8_dst,
            "size_MiB": round(int8_size, 2),
            **int8_results
        },
        "compression_ratio_fp32": round(pt_size / fp32_size, 2) if fp32_size > 0 else None,
        "compression_ratio_int8": round(pt_size / int8_size, 2) if int8_size > 0 else None,
    }

    results_path = os.path.join(OUTPUT_DIR, "compression_results.json")
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)

    # 8. Фінальний звіт
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'Size (MiB)':<12} {'P':<8} {'R':<8} {'mAP50':<8} {'mAP50-95':<8}")
    print(f"{'-'*64}")
    print(f"{'Original .pt':<20} {pt_size:<12.2f} {orig_results['precision']:<8.4f} "
          f"{orig_results['recall']:<8.4f} {orig_results['mAP50']:<8.4f} {orig_results['mAP50-95']:<8.4f}")
    print(f"{'FP32 TFLite':<20} {fp32_size:<12.2f} {fp32_results['precision']:<8.4f} "
          f"{fp32_results['recall']:<8.4f} {fp32_results['mAP50']:<8.4f} {fp32_results['mAP50-95']:<8.4f}")
    print(f"{'INT8 TFLite':<20} {int8_size:<12.2f} {int8_results['precision']:<8.4f} "
          f"{int8_results['recall']:<8.4f} {int8_results['mAP50']:<8.4f} {int8_results['mAP50-95']:<8.4f}")
    print(f"\nCompression ratio (PT→INT8): {summary['compression_ratio_int8']}x")
    print(f"Results saved to: {results_path}")
    print(f"TFLite files in: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
