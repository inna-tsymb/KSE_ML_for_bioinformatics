"""
Improvements v2 for Practical 08-09.
RTX 5070 (12 GB VRAM).

New techniques:
1. Per-class threshold optimization (on val set, evaluate on HPA)
2. Focal loss (gamma=2) for class imbalance
3. Attention pooling instead of mean pooling
4. Cosine LR schedule with warmup
5. Oversampling rare classes
6. Longer sequences (max_length=800)
7. Seed ensemble (3 seeds × best config)
8. ESM-2 650M with LoRA (peft) — if it fits

Usage:
    python -I improvements_v2.py --experiment all
    python -I improvements_v2.py --experiment per_class_threshold
    python -I improvements_v2.py --experiment focal
    python -I improvements_v2.py --experiment attention_pool
    python -I improvements_v2.py --experiment cosine_lr
    python -I improvements_v2.py --experiment oversample
    python -I improvements_v2.py --experiment long_seq
    python -I improvements_v2.py --experiment seed_ensemble
    python -I improvements_v2.py --experiment esm650m_lora
    python -I improvements_v2.py --experiment final_ensemble
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

# ── constants ──────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent
DATA_PATH = DATA_DIR / "practicals" / "week8" / "Swissprot_Train_Validation_dataset.csv"
HPA_PATH = DATA_DIR / "practicals" / "week8" / "hpa_testset.csv"
OUT_DIR = DATA_DIR / "outputs_v2"

# Fallback paths (if running from week8 dir)
if not DATA_PATH.exists():
    DATA_PATH = DATA_DIR / "Swissprot_Train_Validation_dataset.csv"
    HPA_PATH = DATA_DIR / "hpa_testset.csv"

TARGET_COLUMNS = [
    "Cytoplasm", "Nucleus", "Cell membrane", "Mitochondrion",
    "Endoplasmic reticulum", "Lysosome/Vacuole", "Golgi apparatus", "Peroxisome",
]


# ── utilities ─────────────────────────────────────────────────────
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


def collect_metrics(y_true, logits, threshold=0.5):
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= threshold).astype(int)
    return {
        "macro_f1": f1_score(y_true, preds, average="macro", zero_division=0),
        "micro_f1": f1_score(y_true, preds, average="micro", zero_division=0),
        "exact_match": accuracy_score(y_true, preds),
    }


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
    for p in model.parameters():
        if p not in set(model.backbone.parameters()):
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


# ── Model variants ────────────────────────────────────────────────

class ProteinClassifier(nn.Module):
    """Standard classifier with mean pooling."""
    def __init__(self, backbone, hidden_dim, n_labels):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(hidden_dim, n_labels)

    def forward(self, input_ids, attention_mask):
        output = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = masked_mean_pool(output.last_hidden_state, attention_mask)
        return self.classifier(pooled)


class AttentionPooling(nn.Module):
    """Learned attention pooling over token embeddings."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.Tanh(),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(self, hidden_state, attention_mask):
        # hidden_state: (B, L, D), attention_mask: (B, L)
        scores = self.attention(hidden_state).squeeze(-1)  # (B, L)
        scores = scores.masked_fill(attention_mask == 0, float("-inf"))
        weights = F.softmax(scores, dim=1).unsqueeze(-1)  # (B, L, 1)
        return (hidden_state * weights).sum(dim=1)  # (B, D)


class ProteinClassifierAttPool(nn.Module):
    """Classifier with attention pooling."""
    def __init__(self, backbone, hidden_dim, n_labels):
        super().__init__()
        self.backbone = backbone
        self.pool = AttentionPooling(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, n_labels)

    def forward(self, input_ids, attention_mask):
        output = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.pool(output.last_hidden_state, attention_mask)
        return self.classifier(pooled)


# ── Focal Loss ────────────────────────────────────────────────────

class FocalBCEWithLogitsLoss(nn.Module):
    """Focal loss for multi-label classification."""
    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none",
            pos_weight=self.pos_weight,
        )
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1 - targets) * (1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        return (focal_weight * bce).mean()


# ── Training engine ───────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, scheduler, device, training):
    model.train(training)
    if training and hasattr(model, 'backbone'):
        if not any(p.requires_grad for p in model.backbone.parameters()):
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total_loss += loss.item() * labels.size(0)
            all_labels.append(labels.detach().cpu().numpy())
            all_logits.append(logits.detach().cpu().numpy())
    metrics = collect_metrics(np.vstack(all_labels), np.vstack(all_logits))
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics, np.vstack(all_logits), np.vstack(all_labels)


def train_model(
    model_name, num_unfrozen, output_dir, seed=42, max_length=400,
    batch_size=4, max_epochs=15, patience=3, lr=None,
    use_focal=False, focal_gamma=2.0,
    use_attention_pool=False,
    use_cosine_lr=False, warmup_ratio=0.1,
    use_oversampling=False,
    use_lora=False, lora_r=16, lora_alpha=32,
):
    """Unified training function with all improvements."""
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mode = "frozen" if num_unfrozen == 0 else "full" if num_unfrozen == -1 else "partial"
    tag = f"{model_name.split('/')[-1]}, mode={mode}, unfrozen={num_unfrozen}"
    extras = []
    if use_focal: extras.append("focal")
    if use_attention_pool: extras.append("attn_pool")
    if use_cosine_lr: extras.append("cosine_lr")
    if use_oversampling: extras.append("oversample")
    if use_lora: extras.append("lora")
    if max_length != 400: extras.append(f"maxlen={max_length}")
    if extras: tag += f" [{', '.join(extras)}]"

    print(f"\n{'='*60}")
    print(f"Training: {tag}, seed={seed}")
    print(f"Device: {device}, max_epochs={max_epochs}, patience={patience}")
    print(f"{'='*60}")

    train, val, test = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    backbone = AutoModel.from_pretrained(model_name)
    hidden_dim = backbone.config.hidden_size

    # Build model
    if use_attention_pool:
        model = ProteinClassifierAttPool(backbone, hidden_dim, len(TARGET_COLUMNS)).to(device)
    else:
        model = ProteinClassifier(backbone, hidden_dim, len(TARGET_COLUMNS)).to(device)

    # LoRA
    if use_lora:
        try:
            from peft import LoraConfig, get_peft_model, TaskType
            lora_config = LoraConfig(
                r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.1,
                target_modules=["query", "key", "value"],
                bias="none",
            )
            model.backbone = get_peft_model(model.backbone, lora_config)
            model.backbone.print_trainable_parameters()
            # Classifier head always trainable
            for p in model.classifier.parameters():
                p.requires_grad = True
            if use_attention_pool:
                for p in model.pool.parameters():
                    p.requires_grad = True
        except ImportError:
            print("  peft not installed, falling back to partial fine-tuning")
            use_lora = False
            configure_trainability(model, num_unfrozen)
    else:
        configure_trainability(model, num_unfrozen)

    # Datasets
    train_ds = ProteinDataset(train, tokenizer, max_length)
    val_ds = ProteinDataset(val, tokenizer, max_length)
    test_ds = ProteinDataset(test, tokenizer, max_length)

    # Oversampling
    if use_oversampling:
        # Weight each sample by inverse frequency of its rarest label
        label_counts = train[TARGET_COLUMNS].sum().to_numpy()
        label_weights = 1.0 / (label_counts + 1)
        sample_weights = []
        for _, row in train.iterrows():
            labels = row[TARGET_COLUMNS].to_numpy(dtype=np.float32)
            w = (labels * label_weights).max() if labels.sum() > 0 else label_weights.min()
            sample_weights.append(w)
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Loss
    positive = train[TARGET_COLUMNS].sum().to_numpy()
    pos_weight = torch.tensor((len(train) - positive) / (positive + 1e-6), dtype=torch.float32, device=device)
    if use_focal:
        criterion = FocalBCEWithLogitsLoss(gamma=focal_gamma, pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Optimizer
    learning_rate = lr or (1e-3 if mode == "frozen" and not use_lora else 2e-5)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=0.01
    )

    # Scheduler
    scheduler = None
    if use_cosine_lr:
        total_steps = max_epochs * len(train_loader)
        warmup_steps = int(warmup_ratio * total_steps)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Training loop
    best_val_loss = float("inf")
    epochs_no_improve = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        train_m, _, _ = run_epoch(model, train_loader, criterion, optimizer, scheduler, device, True)
        val_m, val_logits, val_labels = run_epoch(model, val_loader, criterion, None, None, device, False)
        elapsed = time.perf_counter() - t0

        row = {"epoch": epoch, "seconds": elapsed,
               **{f"train_{k}": v for k, v in train_m.items()},
               **{f"val_{k}": v for k, v in val_m.items()}}
        history.append(row)
        print(f"  Epoch {epoch}: val_loss={val_m['loss']:.4f} val_macro_f1={val_m['macro_f1']:.3f} "
              f"train_macro_f1={train_m['macro_f1']:.3f} [{elapsed:.0f}s]")

        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            epochs_no_improve = 0
            if use_lora:
                model.backbone.save_pretrained(output_dir / "lora_adapter")
                torch.save({
                    "classifier": model.classifier.state_dict(),
                    **({"pool": model.pool.state_dict()} if use_attention_pool else {}),
                }, output_dir / "head_weights.pt")
            else:
                torch.save(model.state_dict(), output_dir / "best_model.pt")
            np.savez_compressed(output_dir / "val_logits.npz", logits=val_logits, labels=val_labels)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (patience={patience})")
                break

    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)

    # Reload best and evaluate on HPA
    if use_lora:
        from peft import PeftModel
        backbone_fresh = AutoModel.from_pretrained(model_name).to(device)
        backbone_fresh = PeftModel.from_pretrained(backbone_fresh, output_dir / "lora_adapter")
        if use_attention_pool:
            model = ProteinClassifierAttPool(backbone_fresh, hidden_dim, len(TARGET_COLUMNS)).to(device)
        else:
            model = ProteinClassifier(backbone_fresh, hidden_dim, len(TARGET_COLUMNS)).to(device)
        head = torch.load(output_dir / "head_weights.pt", map_location=device, weights_only=True)
        model.classifier.load_state_dict(head["classifier"])
        if use_attention_pool and "pool" in head:
            model.pool.load_state_dict(head["pool"])
    else:
        model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True))

    test_m, test_logits, test_labels = run_epoch(model, test_loader, criterion, None, None, device, False)
    np.savez_compressed(output_dir / "test_logits.npz", logits=test_logits, labels=test_labels)

    peak_mem = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0

    # Per-class threshold optimization on val
    val_data = np.load(output_dir / "val_logits.npz")
    best_per_class_t = optimize_per_class_thresholds(val_data["labels"], val_data["logits"])

    # Evaluate HPA with per-class thresholds
    hpa_pct = eval_per_class_thresholds(test_labels, test_logits, best_per_class_t)

    results = {
        "model_name": model_name, "mode": mode, "num_unfrozen_layers": num_unfrozen,
        "seed": seed, "max_length": max_length, "batch_size": batch_size,
        "improvements": extras,
        "best_epoch_loss": int(np.argmin([h["val_loss"] for h in history]) + 1),
        "total_epochs": len(history), "patience": patience,
        "val": {k: round(v, 4) for k, v in collect_metrics(val_data["labels"], val_data["logits"]).items()},
        "hpa_global_t05": {k: round(v, 4) for k, v in test_m.items() if k != "loss"},
        "hpa_per_class_t": {k: round(v, 4) for k, v in hpa_pct.items()},
        "best_per_class_thresholds": {TARGET_COLUMNS[i]: round(t, 2) for i, t in enumerate(best_per_class_t)},
        "peak_gpu_gb": round(peak_mem, 2),
        "seconds_per_epoch": round(np.mean([h["seconds"] for h in history]), 1),
    }
    (output_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\n  Results: val={results['val']['macro_f1']}, "
          f"hpa@0.5={results['hpa_global_t05']['macro_f1']}, "
          f"hpa@per_class={results['hpa_per_class_t']['macro_f1']}")
    print(f"  Per-class thresholds: {results['best_per_class_thresholds']}")
    print(f"  Peak GPU: {peak_mem:.2f} GB")
    return results


# ── Per-class threshold optimization ──────────────────────────────

def optimize_per_class_thresholds(labels, logits):
    """Find optimal threshold per class on validation set."""
    probs = 1.0 / (1.0 + np.exp(-logits))
    n_classes = labels.shape[1]
    best_thresholds = []
    for c in range(n_classes):
        best_f1 = -1
        best_t = 0.5
        for t in np.arange(0.1, 0.9, 0.05):
            preds = (probs[:, c] >= t).astype(int)
            f = f1_score(labels[:, c], preds, zero_division=0)
            if f > best_f1:
                best_f1 = f
                best_t = t
        best_thresholds.append(best_t)
    return best_thresholds


def eval_per_class_thresholds(labels, logits, thresholds):
    """Evaluate with per-class thresholds."""
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = np.zeros_like(probs, dtype=int)
    for c, t in enumerate(thresholds):
        preds[:, c] = (probs[:, c] >= t).astype(int)
    return {
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "micro_f1": f1_score(labels, preds, average="micro", zero_division=0),
        "exact_match": accuracy_score(labels, preds),
    }


# ── Experiment 1: Per-class thresholds on existing logits ─────────

def run_per_class_threshold():
    """Apply per-class threshold optimization to existing model logits."""
    out = OUT_DIR / "per_class_threshold"
    out.mkdir(parents=True, exist_ok=True)

    _, _, test = load_splits()
    test_labels = test[TARGET_COLUMNS].to_numpy()

    # Look for existing logits from improvements v1
    imp_dir = Path(__file__).parent / "outputs" / "improvements"
    logit_dirs = {}
    for d in sorted(imp_dir.glob("*/val_logits.npz")):
        name = d.parent.name
        test_path = d.parent / "test_logits.npz"
        if test_path.exists():
            logit_dirs[name] = d.parent

    # Also check outputs_v2
    for d in sorted(OUT_DIR.glob("*/val_logits.npz")):
        name = d.parent.name
        test_path = d.parent / "test_logits.npz"
        if test_path.exists():
            logit_dirs[name] = d.parent

    results = {}
    for name, dirpath in sorted(logit_dirs.items()):
        val_data = np.load(dirpath / "val_logits.npz")
        test_data = np.load(dirpath / "test_logits.npz")

        # Global threshold baseline
        global_m = collect_metrics(test_data["labels"], test_data["logits"], 0.5)

        # Per-class optimization
        best_t = optimize_per_class_thresholds(val_data["labels"], val_data["logits"])
        pct_m = eval_per_class_thresholds(test_data["labels"], test_data["logits"], best_t)

        results[name] = {
            "hpa_global_t05": round(global_m["macro_f1"], 4),
            "hpa_per_class_t": round(pct_m["macro_f1"], 4),
            "improvement": round(pct_m["macro_f1"] - global_m["macro_f1"], 4),
            "thresholds": {TARGET_COLUMNS[i]: round(t, 2) for i, t in enumerate(best_t)},
        }
        print(f"  {name}: global={global_m['macro_f1']:.4f} → per-class={pct_m['macro_f1']:.4f} "
              f"(+{pct_m['macro_f1'] - global_m['macro_f1']:.4f})")

    (out / "results.json").write_text(json.dumps(results, indent=2))
    return results


# ── Individual experiments ────────────────────────────────────────

def run_focal():
    """ESM-2 150M partial with focal loss."""
    return train_model(
        "facebook/esm2_t30_150M_UR50D", num_unfrozen=2, batch_size=2,
        output_dir=OUT_DIR / "esm150m_partial_focal",
        use_focal=True, focal_gamma=2.0,
        max_epochs=15, patience=3,
    )


def run_attention_pool():
    """ESM-2 150M partial with attention pooling."""
    return train_model(
        "facebook/esm2_t30_150M_UR50D", num_unfrozen=2, batch_size=2,
        output_dir=OUT_DIR / "esm150m_partial_attnpool",
        use_attention_pool=True,
        max_epochs=15, patience=3,
    )


def run_cosine_lr():
    """ESM-2 150M partial with cosine LR + warmup."""
    return train_model(
        "facebook/esm2_t30_150M_UR50D", num_unfrozen=2, batch_size=2,
        output_dir=OUT_DIR / "esm150m_partial_cosine",
        use_cosine_lr=True, warmup_ratio=0.1,
        max_epochs=15, patience=3,
    )


def run_oversample():
    """ESM-2 150M partial with rare-class oversampling."""
    return train_model(
        "facebook/esm2_t30_150M_UR50D", num_unfrozen=2, batch_size=2,
        output_dir=OUT_DIR / "esm150m_partial_oversample",
        use_oversampling=True,
        max_epochs=15, patience=3,
    )


def run_long_seq():
    """ESM-2 150M partial with max_length=800."""
    return train_model(
        "facebook/esm2_t30_150M_UR50D", num_unfrozen=2, batch_size=1,
        output_dir=OUT_DIR / "esm150m_partial_long800",
        max_length=800,
        max_epochs=15, patience=3,
    )


def run_all_improvements():
    """ESM-2 150M partial with ALL improvements combined."""
    return train_model(
        "facebook/esm2_t30_150M_UR50D", num_unfrozen=2, batch_size=1,
        output_dir=OUT_DIR / "esm150m_partial_all",
        use_focal=True, focal_gamma=2.0,
        use_attention_pool=True,
        use_cosine_lr=True, warmup_ratio=0.1,
        use_oversampling=True,
        max_length=800,
        max_epochs=15, patience=3,
    )


def run_seed_ensemble():
    """Train ESM-2 150M partial with 3 different seeds."""
    results = []
    for seed in [42, 123, 777]:
        torch.cuda.empty_cache()
        r = train_model(
            "facebook/esm2_t30_150M_UR50D", num_unfrozen=2, batch_size=2,
            output_dir=OUT_DIR / f"esm150m_partial_seed{seed}",
            seed=seed, max_epochs=15, patience=3,
        )
        results.append(r)
    return results


def run_esm650m_lora():
    """ESM-2 650M with LoRA — should fit in 12GB."""
    return train_model(
        "facebook/esm2_t33_650M_UR50D", num_unfrozen=0, batch_size=1,
        output_dir=OUT_DIR / "esm650m_lora",
        use_lora=True, lora_r=16, lora_alpha=32,
        max_length=400,
        max_epochs=15, patience=3,
        lr=2e-4,
    )


def run_esm650m_lora_attn():
    """ESM-2 650M with LoRA + attention pooling."""
    return train_model(
        "facebook/esm2_t33_650M_UR50D", num_unfrozen=0, batch_size=1,
        output_dir=OUT_DIR / "esm650m_lora_attnpool",
        use_lora=True, lora_r=16, lora_alpha=32,
        use_attention_pool=True,
        max_length=400,
        max_epochs=15, patience=3,
        lr=2e-4,
    )


# ── Final ensemble ────────────────────────────────────────────────

def run_final_ensemble():
    """Ensemble all available models with per-class thresholds."""
    out = OUT_DIR / "final_ensemble"
    out.mkdir(parents=True, exist_ok=True)

    _, val, test = load_splits()
    val_labels = val[TARGET_COLUMNS].to_numpy()
    test_labels = test[TARGET_COLUMNS].to_numpy()

    # Collect logits from both v1 and v2
    val_logits_all = {}
    test_logits_all = {}

    # v1 improvements
    imp_dir = Path(__file__).parent / "outputs" / "improvements"
    for d in sorted(imp_dir.glob("*/test_logits.npz")):
        name = f"v1/{d.parent.name}"
        vp = d.parent / "val_logits.npz"
        if vp.exists():
            vd = np.load(vp)
            td = np.load(d)
            if td["logits"].shape[0] == len(test_labels):
                val_logits_all[name] = vd["logits"]
                test_logits_all[name] = td["logits"]

    # v2
    for d in sorted(OUT_DIR.glob("*/test_logits.npz")):
        name = f"v2/{d.parent.name}"
        vp = d.parent / "val_logits.npz"
        if vp.exists():
            vd = np.load(vp)
            td = np.load(d)
            if td["logits"].shape[0] == len(test_labels):
                val_logits_all[name] = vd["logits"]
                test_logits_all[name] = td["logits"]

    if len(test_logits_all) < 2:
        print(f"  Only {len(test_logits_all)} models found, need >= 2")
        return

    print(f"\n  Found {len(test_logits_all)} models for final ensemble:")
    for name in sorted(test_logits_all.keys()):
        m = collect_metrics(test_labels, test_logits_all[name])
        print(f"    {name}: HPA macro_f1={m['macro_f1']:.4f}")

    # Average all logits
    avg_val = np.mean(list(val_logits_all.values()), axis=0)
    avg_test = np.mean(list(test_logits_all.values()), axis=0)

    # Global threshold sweep
    best_global_t = 0.5
    best_global_f1 = 0
    for t in np.arange(0.2, 0.8, 0.05):
        m = collect_metrics(val_labels, avg_val, t)
        if m["macro_f1"] > best_global_f1:
            best_global_f1 = m["macro_f1"]
            best_global_t = t

    global_m = collect_metrics(test_labels, avg_test, best_global_t)

    # Per-class thresholds on averaged val logits
    per_class_t = optimize_per_class_thresholds(val_labels, avg_val)
    pct_m = eval_per_class_thresholds(test_labels, avg_test, per_class_t)

    results = {
        "n_models": len(test_logits_all),
        "models": sorted(test_logits_all.keys()),
        "global_threshold": round(best_global_t, 2),
        "hpa_global": {k: round(v, 4) for k, v in global_m.items()},
        "hpa_per_class": {k: round(v, 4) for k, v in pct_m.items()},
        "per_class_thresholds": {TARGET_COLUMNS[i]: round(t, 2) for i, t in enumerate(per_class_t)},
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out / "ensemble_logits.npz",
                        val_logits=avg_val, test_logits=avg_test,
                        val_labels=val_labels, test_labels=test_labels)

    print(f"\n  Final ensemble ({len(test_logits_all)} models):")
    print(f"    Global threshold={best_global_t}: HPA macro_f1={global_m['macro_f1']:.4f}")
    print(f"    Per-class thresholds: HPA macro_f1={pct_m['macro_f1']:.4f}")
    print(f"    Per-class: {results['per_class_thresholds']}")
    return results


# ── main ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="all",
                        choices=["all", "per_class_threshold", "focal",
                                 "attention_pool", "cosine_lr", "oversample",
                                 "long_seq", "all_combined",
                                 "seed_ensemble", "esm650m_lora", "esm650m_lora_attn",
                                 "final_ensemble"])
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    experiments = {
        "per_class_threshold": ("Per-class threshold optimization", run_per_class_threshold),
        "focal": ("Focal loss (gamma=2)", run_focal),
        "attention_pool": ("Attention pooling", run_attention_pool),
        "cosine_lr": ("Cosine LR + warmup", run_cosine_lr),
        "oversample": ("Rare-class oversampling", run_oversample),
        "long_seq": ("Longer sequences (max_length=800)", run_long_seq),
        "all_combined": ("All improvements combined", run_all_improvements),
        "seed_ensemble": ("Seed ensemble (3 seeds)", run_seed_ensemble),
        "esm650m_lora": ("ESM-2 650M + LoRA", run_esm650m_lora),
        "esm650m_lora_attn": ("ESM-2 650M + LoRA + attention pool", run_esm650m_lora_attn),
        "final_ensemble": ("Final ensemble of all models", run_final_ensemble),
    }

    if args.experiment == "all":
        order = ["per_class_threshold", "focal", "attention_pool", "cosine_lr",
                 "oversample", "long_seq", "all_combined",
                 "seed_ensemble", "esm650m_lora", "esm650m_lora_attn",
                 "final_ensemble"]
        for key in order:
            label, func = experiments[key]
            print(f"\n▶ {label}")
            try:
                func()
            except Exception as e:
                print(f"  ✗ Failed: {e}")
            torch.cuda.empty_cache()
    else:
        label, func = experiments[args.experiment]
        print(f"\n▶ {label}")
        func()

    print("\n✓ All done!")


if __name__ == "__main__":
    main()