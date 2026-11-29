"""
Cellpose segmentation of CLSM macrophage images (Inna's contribution).
Run locally where cellpose model weights can be downloaded.

Usage:
    python cellpose_clsm_analysis.py --image_dir /path/to/clsm_images --out_dir homework_extra

Expects TIFF files with naming: {condition}_{surface}_{marker}_10X_{n}_c1-3.tif
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from cellpose.models import CellposeModel
from skimage.measure import regionprops_table
from skimage.segmentation import find_boundaries
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


SETTINGS = {
    "default":      {"flow_threshold": 0.4, "cellprob_threshold":  0.0, "min_size": 15},
    "sensitive":    {"flow_threshold": 0.2, "cellprob_threshold": -1.0, "min_size":  5},
    "conservative": {"flow_threshold": 0.8, "cellprob_threshold":  0.5, "min_size": 30},
}


def segment_image(model, gray, params):
    masks, flows, styles = model.eval(
        gray, diameter=None, channels=[0, 0],
        flow_threshold=params["flow_threshold"],
        cellprob_threshold=params["cellprob_threshold"],
        min_size=params["min_size"],
    )
    n = int(masks.max())
    if n > 0:
        props = regionprops_table(masks, properties=["area"])
        areas = props["area"]
        return masks, {
            "n_objects": n,
            "median_area": float(np.median(areas)),
            "mean_area": float(np.mean(areas)),
            "coverage": round(float(np.sum(areas)) / (gray.size), 4),
        }
    return masks, {"n_objects": 0, "median_area": 0, "mean_area": 0, "coverage": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="homework_extra")
    parser.add_argument("--model", type=str, default="cyto3",
                        help="cellpose model type (cyto3, cpsam, cpsam_v2)")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    tifs = sorted(image_dir.glob("*.tif"))
    if not tifs:
        print(f"No .tif files found in {image_dir}")
        sys.exit(1)

    print(f"Found {len(tifs)} images. Loading model '{args.model}'...")
    model = CellposeModel(model_type=args.model, gpu=True)

    results = []
    images_data = {}  # name -> gray array

    for tif in tifs:
        img = np.array(Image.open(tif))
        if img.ndim == 3:
            gray = np.mean(img.astype(np.float32), axis=2).astype(np.uint8)
        else:
            gray = img
        name = tif.stem
        images_data[name] = gray
        print(f"\n--- {name} ({gray.shape}) ---")

        for sname, params in SETTINGS.items():
            masks, metrics = segment_image(model, gray, params)
            metrics["image"] = name
            metrics["setting"] = sname
            results.append(metrics)
            print(f"  {sname}: {metrics['n_objects']} objects, "
                  f"median_area={metrics['median_area']:.0f}, "
                  f"coverage={metrics['coverage']:.3f}")

    # Save JSON
    json_path = out_dir / "cellpose_clsm_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {json_path}")

    # Generate comparison figure
    n_imgs = len(images_data)
    fig, axes = plt.subplots(n_imgs, 3, figsize=(18, 6 * n_imgs))
    if n_imgs == 1:
        axes = axes[np.newaxis, :]

    for row, (name, gray) in enumerate(images_data.items()):
        for col, (sname, params) in enumerate(SETTINGS.items()):
            masks, _ = segment_image(model, gray, params)
            ax = axes[row, col]
            ax.imshow(gray, cmap="gray")
            boundaries = find_boundaries(masks, mode="outer")
            overlay = np.zeros((*gray.shape, 4))
            overlay[boundaries] = [1, 0, 0, 0.8]
            ax.imshow(overlay)
            r = [r for r in results if r["image"] == name and r["setting"] == sname][0]
            ax.set_title(f"{sname}: {r['n_objects']} obj, "
                         f"med={r['median_area']:.0f}, cov={r['coverage']:.3f}",
                         fontsize=10)
            ax.axis("off")
        axes[row, 0].set_ylabel(name.replace("_", "\n"), fontsize=9,
                                rotation=0, labelpad=120, va="center")

    plt.suptitle(f"Cellpose ({args.model}) — CLSM macrophage images", fontsize=14, y=0.995)
    plt.tight_layout()
    fig_path = out_dir / "cellpose_clsm_comparison.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved to {fig_path}")


if __name__ == "__main__":
    main()
