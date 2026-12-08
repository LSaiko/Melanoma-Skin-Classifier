import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# ── Dataset ───────────────────────────────────────────────────────────────────
class SkinDataset(Dataset):
    def __init__(self, df, paths, transform=None):
        self.df        = df.reset_index(drop=True)
        self.paths     = paths
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img   = Image.open(self.paths[idx]).convert("RGB")
        label = 1 if self.df.iloc[idx].dx == "mel" else 0
        if self.transform:
            img = self.transform(img)
        return img, label

# ── Transforms ────────────────────────────────────────────────────────────────
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Stronger torchvision-only augmentation (--aug strong). Eval transforms are unchanged.
strong_train_transforms = transforms.Compose([
    transforms.RandomResizedCrop((224, 224), scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(90),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al. 2017), no alpha; gamma controls down-weighting of easy examples."""
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, target):
        logp = torch.log_softmax(logits, dim=1).gather(1, target[:, None]).squeeze(1)
        p = logp.exp()
        return (-((1 - p) ** self.gamma) * logp).mean()

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def make_transforms(kind="base", size=224):
    """Size-aware transforms. kind: base | strong (train), eval (val/test). size=224 reproduces the module constants."""
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if kind == "eval":
        return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), norm])
    if kind == "strong":
        return transforms.Compose([
            transforms.RandomResizedCrop((size, size), scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
            transforms.RandomRotation(90),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.ToTensor(), norm])
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(), norm])

# ── Scan & validate images ────────────────────────────────────────────────────
SUBFOLDERS = ["HAM10000_images_part_1", "HAM10000_images_part_2", ""]

def find_image(img_dir, image_id):
    for sf in SUBFOLDERS:
        p = os.path.join(img_dir, sf, f"{image_id}.jpg") if sf else os.path.join(img_dir, f"{image_id}.jpg")
        if os.path.exists(p):
            return p
    return None


# ── Split ─────────────────────────────────────────────────────────────────────
def make_split(df, mode="grouped", seed=42):
    """Return (train_idx, val_idx) as positional indices into df.

    mode="grouped": stratified 80/20 grouped by lesion_id (default;
                    StratifiedGroupKFold, first of 5 folds, so val is ~20%).
                    No lesion is on both sides.
    mode="image":   stratified 80/20 over rows (legacy behaviour, selectable).
                    Several images of one lesion can land on both sides, which
                    leaks lesion identity into validation (see MODEL_CARD.md).
    """
    labels = np.asarray([1 if d == "mel" else 0 for d in df["dx"]])
    if mode == "image":
        return train_test_split(list(range(len(df))), test_size=0.2,
                               stratify=labels, random_state=seed)
    if mode == "grouped":
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        train_idx, val_idx = next(sgkf.split(np.zeros(len(df)), labels,
                                             groups=df["lesion_id"].values))
        return list(train_idx), list(val_idx)
    raise ValueError(f"Unknown split mode: {mode!r}")


def make_split_tvt(df, seed=42, n_folds=20, n_test_folds=3, n_val_folds=3):
    """Return (train_idx, val_idx, test_idx) as positional indices into df.

    Lesion-grouped 3-way split, about 70/15/15 (14 / 3 / 3 of 20 folds).
    StratifiedGroupKFold(n_splits=20) assigns every lesion to exactly one fold, so
    no lesion can appear in two splits. Stratified on dx (7 classes), which also
    balances melanoma. Deterministic for a fixed seed.
    The test indices must be used once, for the final evaluation only.
    """
    per_lesion_dx = df.groupby("lesion_id")["dx"].nunique()
    if (per_lesion_dx > 1).any():
        raise ValueError("A lesion_id maps to more than one dx; cannot stratify by lesion")
    fold_of = np.full(len(df), -1)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, fold_idx) in enumerate(sgkf.split(np.zeros(len(df)), df["dx"].values,
                                                 groups=df["lesion_id"].values)):
        fold_of[fold_idx] = k
    assert (fold_of >= 0).all()
    test_idx = np.where(fold_of < n_test_folds)[0]
    val_idx = np.where((fold_of >= n_test_folds) & (fold_of < n_test_folds + n_val_folds))[0]
    train_idx = np.where(fold_of >= n_test_folds + n_val_folds)[0]
    return list(train_idx), list(val_idx), list(test_idx)


ARCHS = ["resnet18", "resnet50", "efficientnet_b0", "efficientnet_b3", "convnext_tiny"]


def build_model(arch, pretrained=True):
    """ImageNet-pretrained backbone (torchvision DEFAULT weights) with a 2-class head.

    Weights come from the normal torch hub cache (official download.pytorch.org URLs).
    """
    if arch not in ARCHS:
        raise ValueError(f"Unknown arch: {arch!r}")
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)
    elif arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    elif arch == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    else:
        m = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    return m


def main():
    parser = argparse.ArgumentParser(description="Train ResNet-18 melanoma classifier on HAM10000")
    parser.add_argument("--img-dir",    default="data/images",
                        help="Root directory of HAM10000 images (default: data/images)")
    parser.add_argument("--csv",        default="data/images/HAM10000_metadata.csv",
                        help="Path to HAM10000_metadata.csv")
    parser.add_argument("--ckpt-dir",   default="checkpoints",
                        help="Directory to save checkpoints (default: checkpoints)")
    parser.add_argument("--epochs",     type=int,   default=10,   help="Max training epochs")
    parser.add_argument("--patience",   type=int,   default=3,    help="Early-stopping patience (val loss)")
    parser.add_argument("--batch-size", type=int,   default=32,   help="Batch size")
    parser.add_argument("--lr",         type=float, default=1e-4, help="Adam learning rate")
    parser.add_argument("--split",      choices=["image", "grouped", "grouped_tvt"], default="grouped",
                        help="grouped: stratified 80/20 grouped by lesion_id, no lesion leakage (default). "
                             "grouped_tvt: lesion-grouped ~70/15/15 train/val/test (experiments flow; "
                             "pass explicitly). "
                             "image: stratified image-level 80/20 (legacy; lesions can span train and val)")
    parser.add_argument("--seed",       type=int,   default=42,   help="Seed for torch and numpy (init, sampler, augmentation). Does NOT change the split.")
    parser.add_argument("--split-seed", type=int,   default=42,   help="Seed for the lesion-grouped split. Keep at 42 for all experiments so every seed shares one split.")
    parser.add_argument("--arch",       choices=ARCHS, default="resnet18",
                        help="Backbone (ImageNet-pretrained). Default resnet18 (baseline).")
    parser.add_argument("--loss",       choices=["ce", "weighted_ce", "focal"], default="ce",
                        help="ce: unweighted cross-entropy (default, baseline). weighted_ce: inverse-frequency "
                             "class weights on top of the sampler. focal: focal loss gamma=2")
    parser.add_argument("--aug",        choices=["base", "strong"], default="base",
                        help="base: baseline torchvision transforms (default). strong: stronger torchvision set")
    parser.add_argument("--img-size",   type=int,   default=224,  help="Input resolution (default 224; 300 = B3 native)")
    parser.add_argument("--optim",      choices=["adam", "adamw"], default="adam", help="Optimizer (default adam, baseline)")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="Weight decay (AdamW only; default 0)")
    parser.add_argument("--sched",      choices=["none", "cosine"], default="none",
                        help="LR schedule: none (default, baseline) or cosine over --epochs (stepped per epoch)")
    parser.add_argument("--split-manifest", default=None,
                        help="CSV with image_id,split (train|val|heldout). Rows tagged heldout are dropped. "
                             "Used by scripts/cv_runner.py; overrides --split.")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Label smoothing for CE losses (default 0; not applied to focal)")
    args = parser.parse_args()
    if args.loss == "focal" and args.label_smoothing > 0:
        parser.error("--label-smoothing is not implemented for --loss focal")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    with open(os.path.join(args.ckpt_dir, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Scanning dataset...")
    df_full = pd.read_csv(args.csv)
    valid_rows, valid_paths, skipped = [], [], 0

    for _, row in df_full.iterrows():
        path = find_image(args.img_dir, row.image_id)
        if path is None:
            skipped += 1
            continue
        try:
            with Image.open(path) as img:
                img.verify()
            valid_rows.append(row)
            valid_paths.append(path)
        except Exception:
            skipped += 1

    if skipped:
        print(f"Skipped {skipped} missing/corrupt images")

    df_valid = pd.DataFrame(valid_rows).reset_index(drop=True)
    # ── Stratified 80/20 split (lesion-grouped by default; --split image) ────
    # The test indices (grouped_tvt only) are never loaded here: test is for evaluate.py, once.
    if args.split_manifest:
        # Fixed external split (CV). Rows tagged heldout (or absent) are dropped before training.
        man = pd.read_csv(args.split_manifest)
        tag_of = dict(zip(man.image_id, man.split))
        tags = [tag_of.get(i, "heldout") for i in df_valid.image_id]
        keep = [k for k, t in enumerate(tags) if t in ("train", "val")]
        df_valid = df_valid.iloc[keep].reset_index(drop=True)
        valid_paths = [valid_paths[k] for k in keep]
        tags = [tags[k] for k in keep]
        train_idx = [k for k, t in enumerate(tags) if t == "train"]
        val_idx = [k for k, t in enumerate(tags) if t == "val"]
    elif args.split == "grouped_tvt":
        train_idx, val_idx, _test_idx = make_split_tvt(df_valid, seed=args.split_seed)
        split_rows = df_valid[["image_id", "lesion_id", "dx"]].copy()
        split_rows["split"] = "train"
        split_rows.iloc[val_idx, split_rows.columns.get_loc("split")] = "val"
        split_rows.iloc[_test_idx, split_rows.columns.get_loc("split")] = "test"
        split_rows.to_csv(os.path.join(args.ckpt_dir, "split_manifest.csv"), index=False)
    else:
        train_idx, val_idx = make_split(df_valid, mode=args.split, seed=args.split_seed)
    print(f"Split: {args.split} (split seed {args.split_seed}, train seed {args.seed})")

    train_df    = df_valid.iloc[train_idx]
    train_paths = [valid_paths[i] for i in train_idx]
    val_df      = df_valid.iloc[val_idx]
    val_paths   = [valid_paths[i] for i in val_idx]

    print(f"Train: {len(train_df)} samples | Val: {len(val_df)} samples")

    # ── Class imbalance: WeightedRandomSampler ────────────────────────────────
    train_labels   = [1 if r.dx == "mel" else 0 for _, r in train_df.iterrows()]
    class_counts   = np.bincount(train_labels)
    class_weights  = 1.0 / class_counts
    sample_weights = [class_weights[l] for l in train_labels]
    sampler        = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    mel_count     = sum(train_labels)
    non_mel_count = len(train_labels) - mel_count
    print(f"Class balance — Melanoma: {mel_count} | Non-Melanoma: {non_mel_count}")

    train_tfm     = make_transforms(args.aug, args.img_size)
    train_dataset = SkinDataset(train_df, train_paths, transform=train_tfm)
    val_dataset   = SkinDataset(val_df,   val_paths,   transform=make_transforms("eval", args.img_size))
    train_loader  = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler)
    val_loader    = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False)

    # ── Model ─────────────────────────────────────────────────────────────────
    model    = build_model(args.arch)
    model    = model.to(device)

    if args.optim == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
                 if args.sched == "cosine" else None)
    print(f"Optimizer: {args.optim} lr={args.lr} wd={args.weight_decay} | Schedule: {args.sched}")
    if args.loss == "weighted_ce":
        w = torch.tensor(len(train_labels) / (2.0 * class_counts), dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=args.label_smoothing)
        print(f"Loss: weighted CE, class weights {w.tolist()}, label smoothing {args.label_smoothing}")
    elif args.loss == "focal":
        loss_fn = FocalLoss(gamma=2.0)
        print("Loss: focal (gamma=2)")
    else:
        loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        print(f"Loss: CE, label smoothing {args.label_smoothing}")
    print(f"Augmentation: {args.aug} | Input: {args.img_size}px")

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_loss = float("inf")
    patience_ctr  = 0
    history       = []

    print("\n── Training ──────────────────────────────────────────────────────────")
    for epoch in range(args.epochs):
        # Train
        model.train()
        train_loss = 0.0
        for imgs, lbs in train_loader:
            imgs, lbs = imgs.to(device), lbs.to(device)
            preds = model(imgs)
            loss  = loss_fn(preds, lbs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_loader.dataset)

        # Validate
        model.eval()
        val_loss = 0.0
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for imgs, lbs in val_loader:
                imgs, lbs = imgs.to(device), lbs.to(device)
                out      = model(imgs)
                val_loss += loss_fn(out, lbs).item() * imgs.size(0)
                probs    = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
                all_preds.extend(out.argmax(dim=1).cpu().numpy())
                all_labels.extend(lbs.cpu().numpy())
                all_probs.extend(probs)
        val_loss /= len(val_loader.dataset)

        acc = accuracy_score(all_labels, all_preds)
        auc = roc_auc_score(all_labels, all_probs)

        print(f"Epoch {epoch:02d} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | Acc: {acc:.4f} | AUC: {auc:.4f}")
        history.append({
            "epoch": epoch, "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4), "acc": round(acc, 4), "auc": round(auc, 4)
        })
        if scheduler is not None:
            scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_ctr  = 0
            torch.save(model.state_dict(), os.path.join(args.ckpt_dir, "resnet18_best.pth"))
            print(f"  ✓ Best checkpoint saved (val_loss={val_loss:.4f})")
        else:
            patience_ctr += 1
            if patience_ctr >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break

    # ── Save final model & history ────────────────────────────────────────────
    torch.save(model.state_dict(), os.path.join(args.ckpt_dir, "resnet18_final.pth"))
    with open(os.path.join(args.ckpt_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # ── Final report ──────────────────────────────────────────────────────────
    print("\n── Validation Classification Report ──────────────────────────────────")
    print(classification_report(all_labels, all_preds, target_names=["Non-Melanoma", "Melanoma"]))
    print(f"AUC-ROC : {auc:.4f}")
    print(f"\nBest model  → {os.path.join(args.ckpt_dir, 'resnet18_best.pth')}")
    print(f"Final model → {os.path.join(args.ckpt_dir, 'resnet18_final.pth')}")
    print(f"History     → {os.path.join(args.ckpt_dir, 'training_history.json')}")


if __name__ == "__main__":
    main()
