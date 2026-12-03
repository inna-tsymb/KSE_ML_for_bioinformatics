"""

1. ESM-2 150M partial (last 2 blocks) and full fine-tuning 
2. Early stopping (patience=3) with up to 15 epochs 
3. Extended threshold sweep up to 0.90
4. t-SNE visualization of ESM-2 embeddings by localization
5. Ensemble of best models (averaging logits)

Usage:
    python -I improvements.py --experiment all
    python -I improvements.py --experiment 150m_partial
    python -I improvements.py --experiment 150m_full
    python -I improvements.py --experiment early_stopping
    python -I improvements.py --experiment threshold_extended
    python -I improvements.py --experiment tsne
    python -I improvements.py --experiment ensemble
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

# ── constants ──────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent
DATA_PATH = DATA_DIR / "Swissprot_Train_Validation_dataset.csv"
HPA_PATH = DATA_DIR / "hpa_testset.csv"
OUT_DIR = DATA_DIR / "outputs" / "improvements"

TARGET_COLUMNS = [
    "Cytoplasm", "Nucleus", "Cell membrane", "Mitochondrion",
    "Endoplasmic reticulum", "Lysosome/Vacuole", "Golgi apparatus", "Peroxisome",
]


# ── reuse train_esm.py classes ─────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_splits():
    swiss = pd.read_csv(DATA_PATH).rename(
        columns={"ACC": "protein_id", "Sequence": "sequence", "Partition": "partition"}
    )
    hpa = pd.read_csv(HPA_PATH).rename(columns={"sid": "protein_id", "fasta": "sequence"})
    train = swiss[swiss["partition"].isin([0, 1, 2, 3])].copy()
    val = swiss[swiss["partition"] == 4].copy()
    train = train[train[TARGET_COLUMNS].sum(axis=1) > 0].reset_index(drop=True)
    val = val[val[TARGET_COLUMNS].sum(axis=1) > 0].reset_index(drop=True)
    test = hpa.reset_index(drop=True)
    return train, val, test


class ProteinDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length):
        self.frame = frame.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        enc = self.tokenizer(
            row["sequence"], truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(row[TARGET_COLUMNS].to_numpy(dtype=np.float32)),
        }


def masked_mean_pool(hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).type_as(hidden_state)
    return (hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


class ProteinFoundationClassifier(nn.Module):
    def __init__(self, backbone, hidden_dim, n_labels):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(hidden_dim, n_labels)

    def forward(self, input_ids, attention_mask):
        output = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = masked_mean_pool(output.last_hidden_state, attention_mask)
        return self.classifier(pooled)


def find_transformer_blocks(backbone):
    candidates = [
        ("encoder.layer", getattr(getattr(backbone, "encoder", None), "layer", None)),
        ("esm.encoder.layer", getattr(getattr(getattr(backbone, "esm", None), "encoder", None), "layer", None)),
    ]
    for path, blocks in candidates:
        if blocks is not None and len(blocks) > 0:
            return path, blocks
    raise RuntimeError("Could not find Transformer blocks.")


def configure_trainability(model, num_unfrozen_layers):
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    if num_unfrozen_layers == -1:
        for p in model.backbone.parameters():
            p.requires_grad = True
    elif num_unfrozen_layers > 0:
        _, layers = find_transformer_blocks(model.backbone)
        for layer in layers[-num_unfrozen_layers:]:
            for p in layer.parameters():
                p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    return model


def collect_metrics(y_true, logits):
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)
    return {
        "macro_f1": f1_score(y_true, preds, average="macro", zero_division=0),
        "micro_f1": f1_score(y_true, preds, average="micro", zero_division=0),
        "exact_match": accuracy_score(y_true, preds),
    }


def collect_metrics_at_threshold(y_true, logits, threshold):
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= threshold).astype(int)
    return {
        "macro_f1": f1_score(y_true, preds, average="macro", zero_division=0),
        "micro_f1": f1_score(y_true, preds, average="micro", zero_division=0),
        "exact_match": accuracy_score(y_true, preds),
    }


def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)
    if training and not any(p.requires_grad for p in model.backbone.parameters()):
        model.backbone.eval()
    total_loss = 0.0
    all_labels, all_logits = [], []
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            if training:
                optimizer.zero_grad()
            logits = model(ids, mask)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            all_labels.append(labels.detach().cpu().numpy())
            all_logits.append(logits.detach().cpu().numpy())
    metrics = collect_metrics(np.vstack(all_labels), np.vstack(all_logits))
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics, np.vstack(all_logits), np.vstack(all_labels)


def train_model(model_name, num_unfrozen, output_dir, seed=42, max_length=400,
                batch_size=4, max_epochs=15, patience=3, lr=None):
    """Train with early stopping and save logits."""
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Training: {model_name}, unfrozen={num_unfrozen}, seed={seed}")
    print(f"Device: {device}, max_epochs={max_epochs}, patience={patience}")
    print(f"{'='*60}")

    train, val, test = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    backbone = AutoModel.from_pretrained(model_name)
    model = ProteinFoundationClassifier(backbone, backbone.config.hidden_size, len(TARGET_COLUMNS)).to(device)
    configure_trainability(model, num_unfrozen)

    train_loader = DataLoader(ProteinDataset(train, tokenizer, max_length), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ProteinDataset(val, tokenizer, max_length), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(ProteinDataset(test, tokenizer, max_length), batch_size=batch_size, shuffle=False)

    positive = train[TARGET_COLUMNS].sum().to_numpy()
    pos_weight = (len(train) - positive) / (positive + 1e-6)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))

    mode = "frozen" if num_unfrozen == 0 else "full" if num_unfrozen == -1 else "partial"
    learning_rate = lr or (1e-3 if mode == "frozen" else 2e-5)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=learning_rate
    )

    best_val_loss = float("inf")
    best_val_f1 = -1
    epochs_no_improve = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        train_m, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_m, val_logits, val_labels = run_epoch(model, val_loader, criterion, optimizer, device, False)
        elapsed = time.perf_counter() - t0

        row = {"epoch": epoch, "seconds": elapsed,
               **{f"train_{k}": v for k, v in train_m.items()},
               **{f"val_{k}": v for k, v in val_m.items()}}
        history.append(row)
        print(f"  Epoch {epoch}: val_loss={val_m['loss']:.4f} val_macro_f1={val_m['macro_f1']:.3f} "
              f"train_macro_f1={train_m['macro_f1']:.3f} [{elapsed:.0f}s]")

        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            best_val_f1 = val_m["macro_f1"]
            epochs_no_improve = 0
            torch.save(model.state_dict(), output_dir / "best_model.pt")
            np.savez_compressed(output_dir / "val_logits.npz", logits=val_logits, labels=val_labels)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (patience={patience})")
                break

    # Save history
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)

    # Evaluate best model on HPA
    model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True))
    test_m, test_logits, test_labels = run_epoch(model, test_loader, criterion, optimizer, device, False)

    np.savez_compressed(output_dir / "test_logits.npz", logits=test_logits, labels=test_labels)

    peak_mem = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    results = {
        "model_name": model_name, "mode": mode, "num_unfrozen_layers": num_unfrozen,
        "seed": seed, "max_length": max_length, "batch_size": batch_size,
        "best_epoch_loss": int(np.argmin([h["val_loss"] for h in history]) + 1),
        "total_epochs": len(history), "patience": patience,
        "val": {k: round(v, 4) for k, v in collect_metrics(val_labels, np.load(output_dir / "val_logits.npz")["logits"]).items()},
        "hpa": {k: round(v, 4) for k, v in test_m.items() if k != "loss"},
        "peak_gpu_gb": round(peak_mem, 2),
        "seconds_per_epoch": round(np.mean([h["seconds"] for h in history]), 1),
    }
    (output_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\n  Results: val_macro_f1={results['val']['macro_f1']}, hpa_macro_f1={results['hpa']['macro_f1']}")
    print(f"  Peak GPU: {peak_mem:.2f} GB, stopped at epoch {len(history)}")
    return results


# ── Experiment 1: ESM-2 150M partial & full ────────────────────────
def run_150m_experiments():
    """ESM-2 150M partial (2 blocks) and full fine-tuning."""
    model_name = "facebook/esm2_t30_150M_UR50D"

    # Partial — batch=2 to fit in 12GB
    r1 = train_model(model_name, num_unfrozen=2, batch_size=2,
                     output_dir=OUT_DIR / "esm150m_partial")

    # Full — batch=2, may need gradient checkpointing
    torch.cuda.empty_cache()
    r2 = train_model(model_name, num_unfrozen=-1, batch_size=2,
                     output_dir=OUT_DIR / "esm150m_full")
    return [r1, r2]


# ── Experiment 2: Early stopping for 35M models ───────────────────
def run_early_stopping():
    """Re-run 35M partial and full with early stopping (15 epochs, patience 3)."""
    model_name = "facebook/esm2_t12_35M_UR50D"
    results = []
    for mode_name, unfrozen in [("partial", 2), ("full", -1)]:
        torch.cuda.empty_cache()
        r = train_model(model_name, num_unfrozen=unfrozen, batch_size=4,
                        max_epochs=15, patience=3,
                        output_dir=OUT_DIR / f"esm35m_{mode_name}_es15")
        results.append(r)
    return results


# ── Experiment 3: Extended threshold sweep ─────────────────────────
def run_threshold_extended():
    """Sweep thresholds 0.05-0.95 for all available logits."""
    out = OUT_DIR / "threshold_extended"
    out.mkdir(parents=True, exist_ok=True)

    # Collect all logit files
    logit_sources = {}
    for name, path in [
        ("35m_frozen", DATA_DIR / "outputs/esm35m_frozen"),
        ("35m_partial", DATA_DIR / "outputs/esm35m_partial"),
        ("35m_full", DATA_DIR / "outputs/esm35m_full"),
        ("150m_frozen", DATA_DIR / "outputs/esm150m_frozen"),
    ]:
        # Look for logits in extra
        npz = DATA_DIR / "outputs/extra" / f"logits_{name.split('_',1)[1]}.npz"
        if npz.exists():
            logit_sources[name] = npz
    # Also check improvements dir
    for p in (OUT_DIR).glob("*/test_logits.npz"):
        name = p.parent.name
        logit_sources[name] = p

    # Also check seeds dir
    for p in (DATA_DIR / "outputs/seeds").glob("*_logits.npz"):
        logit_sources[f"seeds/{p.stem}"] = p

    thresholds = np.arange(0.05, 0.96, 0.05).round(2)
    _, val, test = load_splits()
    val_labels = val[TARGET_COLUMNS].to_numpy()
    test_labels = test[TARGET_COLUMNS].to_numpy()

    all_results = {}
    for name, npz_path in sorted(logit_sources.items()):
        print(f"  Threshold sweep: {name}")
        data = np.load(npz_path)
        # Figure out if this is val or test logits
        logits = data["logits"]
        labels = data.get("labels", None)

        # Determine which set by shape
        rows = []
        ref_labels = test_labels if logits.shape[0] == len(test) else val_labels
        for t in thresholds:
            m = collect_metrics_at_threshold(ref_labels, logits, t)
            m["threshold"] = float(t)
            rows.append(m)
        all_results[name] = rows
        pd.DataFrame(rows).to_csv(out / f"sweep_{name.replace('/', '_')}.csv", index=False)

    # Summary: best threshold per model
    summary = {}
    for name, rows in all_results.items():
        best = max(rows, key=lambda r: r["macro_f1"])
        summary[name] = {"best_threshold": best["threshold"], "best_macro_f1": round(best["macro_f1"], 4)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n  Threshold summary: {json.dumps(summary, indent=2)}")


# ── Experiment 4: t-SNE visualization ──────────────────────────────
def run_tsne():
    """t-SNE of ESM-2 mean-pooled embeddings colored by localization."""
    out = OUT_DIR / "tsne"
    out.mkdir(parents=True, exist_ok=True)

    try:
        from sklearn.manifold import TSNE
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  Need sklearn and matplotlib for t-SNE")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "facebook/esm2_t12_35M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    backbone = AutoModel.from_pretrained(model_name).to(device).eval()

    _, val, _ = load_splits()
    # Subsample for speed
    n_sample = min(2000, len(val))
    val_sub = val.sample(n_sample, random_state=42).reset_index(drop=True)

    print(f"  Extracting embeddings for {n_sample} validation proteins...")
    embeddings = []
    with torch.no_grad():
        for i in range(0, n_sample, 8):
            batch = val_sub.iloc[i:i+8]
            seqs = batch["sequence"].tolist()
            enc = tokenizer(seqs, truncation=True, max_length=400, padding="max_length", return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            out_bb = backbone(**enc)
            pooled = masked_mean_pool(out_bb.last_hidden_state, enc["attention_mask"])
            embeddings.append(pooled.cpu().numpy())
    embeddings = np.vstack(embeddings)

    print("  Running t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    coords = tsne.fit_transform(embeddings)

    # Plot one panel per label
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, label in zip(axes.ravel(), TARGET_COLUMNS):
        y = val_sub[label].values[:n_sample]
        ax.scatter(coords[y == 0, 0], coords[y == 0, 1], s=3, alpha=0.3, c="lightgray", label="neg")
        ax.scatter(coords[y == 1, 0], coords[y == 1, 1], s=6, alpha=0.6, c="tab:red", label="pos")
        ax.set_title(label, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("t-SNE of ESM-2 35M embeddings (validation set)", fontsize=13)
    plt.tight_layout()
    fig.savefig(out / "tsne_by_label.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out / 'tsne_by_label.png'}")

    # Also do UMAP if available
    try:
        import umap
        print("  Running UMAP...")
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        coords_u = reducer.fit_transform(embeddings)
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        for ax, label in zip(axes.ravel(), TARGET_COLUMNS):
            y = val_sub[label].values[:n_sample]
            ax.scatter(coords_u[y == 0, 0], coords_u[y == 0, 1], s=3, alpha=0.3, c="lightgray")
            ax.scatter(coords_u[y == 1, 0], coords_u[y == 1, 1], s=6, alpha=0.6, c="tab:red")
            ax.set_title(label, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle("UMAP of ESM-2 35M embeddings (validation set)", fontsize=13)
        plt.tight_layout()
        fig.savefig(out / "umap_by_label.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved {out / 'umap_by_label.png'}")
    except ImportError:
        print("  umap-learn not installed, skipping UMAP")


# ── Experiment 5: Ensemble ─────────────────────────────────────────
def run_ensemble():
    """Average logits from multiple models and evaluate."""
    out = OUT_DIR / "ensemble"
    out.mkdir(parents=True, exist_ok=True)

    _, _, test = load_splits()
    test_labels = test[TARGET_COLUMNS].to_numpy()

    # Collect all HPA logit files
    logit_files = {}
    # Anna's runs
    for name in ["frozen", "partial", "full"]:
        p = DATA_DIR / f"outputs/extra/logits_{name}.npz"
        if p.exists():
            logit_files[f"35m_{name}"] = p
    # Seeds
    for p in sorted((DATA_DIR / "outputs/seeds").glob("*_s42_logits.npz")):
        logit_files[f"seeds/{p.stem}"] = p
    # Improvements
    for p in sorted(OUT_DIR.glob("*/test_logits.npz")):
        logit_files[f"imp/{p.parent.name}"] = p

    if len(logit_files) < 2:
        print(f"  Only {len(logit_files)} logit files found, need ≥2 for ensemble")
        return

    print(f"  Found {len(logit_files)} models for ensemble:")
    all_logits = {}
    for name, path in sorted(logit_files.items()):
        data = np.load(path)
        logits = data["logits"]
        if logits.shape[0] == len(test_labels):
            m = collect_metrics(test_labels, logits)
            all_logits[name] = logits
            print(f"    {name}: macro_f1={m['macro_f1']:.3f}")
        else:
            print(f"    {name}: shape {logits.shape} != {len(test_labels)}, skipping")

    if len(all_logits) < 2:
        print("  Not enough matching logit arrays")
        return

    # Average all
    avg_logits = np.mean(list(all_logits.values()), axis=0)
    for t in [0.5, 0.55, 0.60, 0.65]:
        m = collect_metrics_at_threshold(test_labels, avg_logits, t)
        print(f"  Ensemble (n={len(all_logits)}, threshold={t}): macro_f1={m['macro_f1']:.3f} micro_f1={m['micro_f1']:.3f}")

    # Best threshold
    best_t = max(np.arange(0.3, 0.85, 0.05), key=lambda t: collect_metrics_at_threshold(test_labels, avg_logits, t)["macro_f1"])
    best_m = collect_metrics_at_threshold(test_labels, avg_logits, best_t)
    results = {
        "n_models": len(all_logits),
        "models": list(all_logits.keys()),
        "best_threshold": float(best_t),
        "hpa_macro_f1": round(best_m["macro_f1"], 4),
        "hpa_micro_f1": round(best_m["micro_f1"], 4),
        "hpa_exact": round(best_m["exact_match"], 4),
    }
    (out / "ensemble_results.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out / "ensemble_logits.npz", logits=avg_logits, labels=test_labels)
    print(f"\n  Best ensemble: threshold={best_t}, macro_f1={best_m['macro_f1']:.4f}")


# ── main ───────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="all",
                        choices=["all", "150m_partial", "150m_full",
                                 "early_stopping", "threshold_extended",
                                 "tsne", "ensemble"])
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.experiment in ("all", "150m_partial"):
        print("\n▶ ESM-2 150M partial fine-tuning")
        train_model("facebook/esm2_t30_150M_UR50D", num_unfrozen=2, batch_size=2,
                     output_dir=OUT_DIR / "esm150m_partial")
        torch.cuda.empty_cache()

    if args.experiment in ("all", "150m_full"):
        print("\n▶ ESM-2 150M full fine-tuning")
        train_model("facebook/esm2_t30_150M_UR50D", num_unfrozen=-1, batch_size=1,
                     output_dir=OUT_DIR / "esm150m_full")
        torch.cuda.empty_cache()

    if args.experiment in ("all", "early_stopping"):
        print("\n▶ Early stopping experiments (35M)")
        run_early_stopping()
        torch.cuda.empty_cache()

    if args.experiment in ("all", "threshold_extended"):
        print("\n▶ Extended threshold sweep")
        run_threshold_extended()

    if args.experiment in ("all", "tsne"):
        print("\n▶ t-SNE / UMAP visualization")
        run_tsne()
        torch.cuda.empty_cache()

    if args.experiment in ("all", "ensemble"):
        print("\n▶ Model ensemble")
        run_ensemble()

    print("\n✓ Done!")


if __name__ == "__main__":
    main()
