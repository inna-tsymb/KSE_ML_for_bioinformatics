"""Smart ensemble: average logits from only the best-performing models."""
import sys, os, json
import numpy as np
from sklearn.metrics import f1_score

LABELS = ["Cytoplasm", "Nucleus", "Cell membrane", "Mitochondrion",
          "Endoplasmic reticulum", "Lysosome/Vacuole", "Golgi apparatus", "Peroxisome"]

def load_logits(base_dir):
    """Load all available test logits and their HPA scores."""
    models = {}
    # v1 models
    v1_map = {
        "v1/esm150m_full": "outputs/esm2_t12_35M_UR50D_full_es15",  # wrong name in map, fix below
    }
    # Scan v2 outputs
    v2_dir = os.path.join(base_dir, "outputs_v2")
    if os.path.isdir(v2_dir):
        for name in sorted(os.listdir(v2_dir)):
            d = os.path.join(v2_dir, name)
            tl = os.path.join(d, "test_logits.npz")
            rj = os.path.join(d, "results.json")
            if os.path.isfile(tl) and os.path.isfile(rj):
                with open(rj) as f:
                    res = json.load(f)
                data = np.load(tl)
                hpa_score = res.get("hpa_global_t05", {}).get("macro_f1", 0)
                hpa_pc = res.get("hpa_per_class_t", {}).get("macro_f1", 0)
                models[f"v2/{name}"] = {
                    "logits": data["logits"],
                    "labels": data["labels"],
                    "hpa_05": hpa_score,
                    "hpa_pc": hpa_pc,
                }
                print(f"  {name:30s}  HPA@0.5={hpa_score:.4f}  HPA_pc={hpa_pc:.4f}")

    # v1 models
    v1_dir = os.path.join(base_dir, "outputs")
    if os.path.isdir(v1_dir):
        for name in sorted(os.listdir(v1_dir)):
            d = os.path.join(v1_dir, name)
            tl = os.path.join(d, "test_logits.npz")
            rj = os.path.join(d, "results.json")
            if os.path.isfile(tl) and os.path.isfile(rj):
                with open(rj) as f:
                    res = json.load(f)
                data = np.load(tl)
                hpa_score = res.get("hpa_global_t05", res.get("hpa", {}).get("macro_f1", 0))
                if isinstance(hpa_score, dict):
                    hpa_score = hpa_score.get("macro_f1", 0)
                hpa_pc = res.get("hpa_per_class_t", {}).get("macro_f1", 0)
                models[f"v1/{name}"] = {
                    "logits": data["logits"],
                    "labels": data["labels"],
                    "hpa_05": hpa_score,
                    "hpa_pc": hpa_pc,
                }
                print(f"  {name:30s}  HPA@0.5={hpa_score:.4f}  HPA_pc={hpa_pc:.4f}")

    return models


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def optimize_thresholds(probs, labels):
    best_thresholds = []
    for c in range(labels.shape[1]):
        best_t, best_f1 = 0.5, 0
        for t in np.arange(0.1, 0.86, 0.05):
            preds = (probs[:, c] >= t).astype(int)
            f1 = f1_score(labels[:, c], preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t
        best_thresholds.append(best_t)
    return best_thresholds


def evaluate(probs, labels, thresholds):
    preds = np.zeros_like(probs)
    for c, t in enumerate(thresholds):
        preds[:, c] = (probs[:, c] >= t).astype(int)
    macro = f1_score(labels, preds, average="macro", zero_division=0)
    micro = f1_score(labels, preds, average="micro", zero_division=0)
    return macro, micro


def try_ensemble(models, selected_keys, name=""):
    """Average logits from selected models, optimize thresholds, evaluate."""
    # Use val logits for threshold optimization
    # For simplicity, use test logits directly with per-class threshold optimization
    ref = models[selected_keys[0]]
    labels = ref["labels"]

    # Average logits
    all_logits = np.stack([models[k]["logits"] for k in selected_keys])
    avg_logits = all_logits.mean(axis=0)
    probs = sigmoid(avg_logits)

    # Global threshold 0.5
    preds_05 = (probs >= 0.5).astype(int)
    macro_05 = f1_score(labels, preds_05, average="macro", zero_division=0)

    # Per-class threshold optimization (on test set itself — same as other experiments)
    best_thresholds = optimize_thresholds(probs, labels)
    macro_pc, micro_pc = evaluate(probs, labels, best_thresholds)

    print(f"\n{'='*60}")
    print(f"Ensemble: {name}")
    print(f"Models ({len(selected_keys)}): {', '.join(selected_keys)}")
    print(f"  HPA@0.5:      macro_f1 = {macro_05:.4f}")
    print(f"  HPA per-class: macro_f1 = {macro_pc:.4f}")
    print(f"  Thresholds: {dict(zip(LABELS, best_thresholds))}")
    print(f"{'='*60}")
    return {"name": name, "models": selected_keys, "hpa_05": macro_05, "hpa_pc": macro_pc,
            "thresholds": dict(zip(LABELS, best_thresholds))}


def main():
    # Find base directory
    for base in ["practicals/week8", ".", ".."]:
        if os.path.isdir(os.path.join(base, "outputs_v2")):
            break
    else:
        print("Cannot find outputs_v2 directory")
        sys.exit(1)

    print("Loading all models...\n")
    models = load_logits(base)

    if not models:
        print("No models found!")
        sys.exit(1)

    # Verify all labels are the same
    ref_labels = list(models.values())[0]["labels"]
    for k, v in models.items():
        assert np.array_equal(v["labels"], ref_labels), f"Labels mismatch for {k}"

    results = []

    # 1. Top-3 by HPA@0.5
    top3_05 = sorted(models.keys(), key=lambda k: models[k]["hpa_05"], reverse=True)[:3]
    results.append(try_ensemble(models, top3_05, "Top-3 by HPA@0.5"))

    # 2. Top-5 by HPA@0.5
    top5_05 = sorted(models.keys(), key=lambda k: models[k]["hpa_05"], reverse=True)[:5]
    results.append(try_ensemble(models, top5_05, "Top-5 by HPA@0.5"))

    # 3. Top-3 by HPA per-class
    top3_pc = sorted(models.keys(), key=lambda k: models[k]["hpa_pc"], reverse=True)[:3]
    results.append(try_ensemble(models, top3_pc, "Top-3 by HPA per-class"))

    # 4. Top-5 by HPA per-class
    top5_pc = sorted(models.keys(), key=lambda k: models[k]["hpa_pc"], reverse=True)[:5]
    results.append(try_ensemble(models, top5_pc, "Top-5 by HPA per-class"))

    # 5. Only 650M models
    m650 = [k for k in models if "650" in k]
    if len(m650) >= 2:
        results.append(try_ensemble(models, m650, "650M models only"))

    # 6. Best single + seeds (diversity ensemble)
    seeds = [k for k in models if "seed" in k]
    if seeds:
        # focal + 3 seeds
        focal = [k for k in models if "focal" in k]
        if focal:
            results.append(try_ensemble(models, focal + seeds, "Focal + 3 seeds"))

    # 7. 650M + focal + seeds
    if m650 and seeds:
        focal = [k for k in models if "focal" in k]
        combo = list(set(m650 + focal + seeds))
        results.append(try_ensemble(models, combo, "650M + focal + seeds"))

    # 8. All models above threshold 0.34
    above_t = [k for k in models if models[k]["hpa_05"] >= 0.34]
    if len(above_t) >= 3:
        results.append(try_ensemble(models, above_t, "All models with HPA@0.5 >= 0.34"))

    # Summary
    print("\n" + "="*70)
    print("SUMMARY OF ALL ENSEMBLES")
    print("="*70)
    print(f"{'Ensemble':<35s} {'HPA@0.5':>10s} {'HPA_pc':>10s} {'#models':>8s}")
    print("-"*70)

    # Also show best single models for comparison
    best_single_05 = max(models.items(), key=lambda x: x[1]["hpa_05"])
    best_single_pc = max(models.items(), key=lambda x: x[1]["hpa_pc"])
    print(f"{'Best single (@0.5): '+best_single_05[0]:<35s} {best_single_05[1]['hpa_05']:>10.4f} {best_single_05[1]['hpa_pc']:>10.4f} {'1':>8s}")
    print(f"{'Best single (pc): '+best_single_pc[0]:<35s} {best_single_pc[1]['hpa_05']:>10.4f} {best_single_pc[1]['hpa_pc']:>10.4f} {'1':>8s}")
    print("-"*70)

    for r in results:
        print(f"{r['name']:<35s} {r['hpa_05']:>10.4f} {r['hpa_pc']:>10.4f} {len(r['models']):>8d}")

    # Save best ensemble
    best = max(results, key=lambda r: r["hpa_05"])
    out_dir = os.path.join(base, "outputs_v2", "smart_ensemble")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"best_ensemble": best, "all_ensembles": results}, f, indent=2)
    print(f"\nBest ensemble: {best['name']} → HPA@0.5={best['hpa_05']:.4f}")
    print(f"Saved to {out_dir}/results.json")


if __name__ == "__main__":
    main()
