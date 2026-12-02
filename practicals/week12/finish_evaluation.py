"""
Finish steps 3-5 after training completed.
Picks up the best.pt from the actual save_dir.
"""

import json
from pathlib import Path
from ultralytics import YOLO

# Find the actual best.pt — Ultralytics appended "-2" to the name
RUNS_DIR = Path("/mnt/g/inna/projects/KSE_ML_for_bioinformatics/runs/detect/runs_retrained")
# Find the latest yolo11s_merged_1280* directory
candidates = sorted(RUNS_DIR.glob("yolo11s_merged_1280*"), key=lambda p: p.stat().st_mtime, reverse=True)
if not candidates:
    # Try relative path
    RUNS_DIR = Path("runs_retrained")
    candidates = sorted(RUNS_DIR.glob("yolo11s_merged_1280*"), key=lambda p: p.stat().st_mtime, reverse=True)

best_pt = candidates[0] / "weights" / "best.pt"
print(f"Using checkpoint: {best_pt}")
assert best_pt.exists(), f"Not found: {best_pt}"

DATA_YAML = "merged_dataset/colonies_merged.yaml"

# STEP 3: Evaluate at native 1280
print("\n" + "=" * 60)
print("STEP 3: Evaluate retrained model at imgsz=1280")
print("=" * 60)
retrained = YOLO(str(best_pt))
metrics_1280 = retrained.val(data=DATA_YAML, imgsz=1280, verbose=True)
print(f"  P={metrics_1280.box.mp:.4f}  R={metrics_1280.box.mr:.4f}  "
      f"mAP50={metrics_1280.box.map50:.4f}  mAP50-95={metrics_1280.box.map:.4f}")

# STEP 4: Compress for ESP32
print("\n" + "=" * 60)
print("STEP 4: Compress for ESP32 (imgsz=224)")
print("=" * 60)

fp32_path = retrained.export(format="tflite", imgsz=224)
print(f"FP32: {fp32_path}")

int8_path = retrained.export(format="tflite", imgsz=224, int8=True, data=DATA_YAML)
print(f"INT8: {int8_path}")

# STEP 5: Evaluate all at 224
print("\n" + "=" * 60)
print("STEP 5: Evaluate compressed models at imgsz=224")
print("=" * 60)

results = {}
for name, path in [("Original .pt @224", str(best_pt)),
                    ("FP32 TFLite", str(fp32_path)),
                    ("INT8 TFLite", str(int8_path))]:
    m = YOLO(path)
    r = m.val(data=DATA_YAML, imgsz=224, verbose=False)
    sz = Path(path).stat().st_size / (1024 * 1024)
    results[name] = {
        "size_MiB": round(sz, 2),
        "precision": round(float(r.box.mp), 4),
        "recall": round(float(r.box.mr), 4),
        "mAP50": round(float(r.box.map50), 4),
        "mAP50-95": round(float(r.box.map), 4),
    }
    print(f"{name:25s}  {sz:8.2f} MiB  P={r.box.mp:.4f}  R={r.box.mr:.4f}  "
          f"mAP50={r.box.map50:.4f}  mAP50-95={r.box.map:.4f}")

# Also record 1280 metrics
results["Retrained @1280"] = {
    "precision": round(float(metrics_1280.box.mp), 4),
    "recall": round(float(metrics_1280.box.mr), 4),
    "mAP50": round(float(metrics_1280.box.map50), 4),
    "mAP50-95": round(float(metrics_1280.box.map), 4),
}

with open("retrained_compression_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to retrained_compression_results.json")
