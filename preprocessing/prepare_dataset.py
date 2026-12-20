"""
prepare_dataset.py  --  Member 2 pipeline for the WQF7006 waste-classification project.

Run from the package root:   python scripts/prepare_dataset.py
What it does (all steps seeded, so everyone gets identical outputs):
  1. Scan TrashNet (data/raw/dataset-resized) and compute per-image stats
  2. Detect exact duplicates (MD5) and keep duplicates together when splitting
  3. Stratified 70/15/15 train/val/test split  -> data/splits/*.csv
  4. Resize every image to 224x224 (no normalization; do that at load time) -> data/processed_224/
  5. Offline-augment ONLY the training set up to the size of the biggest class -> data/train_augmented/
  6. Save dataset statistics tables and all report figures -> data/stats/, figures/
"""
import argparse, hashlib, json, os, shutil
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument("--raw", default=str(ROOT / "data/raw/dataset-resized"))
p.add_argument("--size", type=int, default=224)
p.add_argument("--resize-mode", choices=["squash", "pad"], default="squash",
               help="squash = direct resize to size x size (default); pad = keep aspect ratio, pad borders")
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

RAW, SIZE, SEED = Path(args.raw), args.size, args.seed
rng = np.random.default_rng(SEED)
for d in ["data/splits", "data/stats", "figures", "data/processed_224", "data/train_augmented"]:
    (ROOT / d).mkdir(parents=True, exist_ok=True)

CLASSES = sorted(p.name for p in RAW.iterdir() if p.is_dir())
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
json.dump(CLASS_ID, open(ROOT / "data/splits/class_names.json", "w"), indent=2)

# ---------------------------------------------------------------- 1. scan
def resize_img(img, size=SIZE, mode=args.resize_mode):
    if mode == "squash":
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    s = size / max(h, w)
    r = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    fill = np.median(border, axis=0).astype(np.uint8)
    out = np.full((size, size, 3), fill, np.uint8)
    y0, x0 = (size - r.shape[0]) // 2, (size - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out

rows = []
for c in CLASSES:
    for f in sorted((RAW / c).glob("*.jpg")):
        img = cv2.imread(str(f))
        if img is None:
            print("UNREADABLE:", f); continue
        h, w = img.shape[:2]
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        k = 20
        corners = np.concatenate([g[:k, :k].ravel(), g[:k, -k:].ravel(), g[-k:, :k].ravel(), g[-k:, -k:].ravel()])
        rows.append(dict(
            filepath=str(f.relative_to(ROOT / "data/raw")).replace("\\", "/"),
            label=c, label_id=CLASS_ID[c], width=w, height=h,
            md5=hashlib.md5(f.read_bytes()).hexdigest(),
            mean_brightness=g.mean(), std_brightness=g.std(), corner_brightness=corners.mean(),
            mean_r=img[..., 2].mean(), mean_g=img[..., 1].mean(), mean_b=img[..., 0].mean(),
            file_kb=f.stat().st_size / 1024))
df = pd.DataFrame(rows)
print(f"Scanned {len(df)} images, {df.label.nunique()} classes")

# ---------------------------------------------------------------- 2. duplicates
dup_groups = df.groupby("md5").filter(lambda x: len(x) > 1)
n_dup_extra = len(df) - df.md5.nunique()
print(f"Exact duplicate files (extra copies): {n_dup_extra}")
df["group"] = df.md5.factorize()[0]

# ---------------------------------------------------------------- 3. split 70/15/15
sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
fold = np.zeros(len(df), int)
for i, (_, te) in enumerate(sgkf.split(df, df.label_id, df.group)):
    fold[te] = i
df["split"] = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))
df["processed_path"] = "processed_224/" + df.split + "/" + df.label + "/" + df.filepath.str.split("/").str[-1]
df.drop(columns=["md5", "group"]).to_csv(ROOT / "data/stats/image_inventory.csv", index=False)
for s in ["train", "val", "test"]:
    df[df.split == s][["filepath", "processed_path", "label", "label_id", "split"]].to_csv(ROOT / f"data/splits/{s}.csv", index=False)

# ---------------------------------------------------------------- 4. processed_224
shutil.rmtree(ROOT / "data/processed_224", ignore_errors=True)
for r in df.itertuples():
    out = ROOT / "data" / r.processed_path
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), resize_img(cv2.imread(str(ROOT / "data/raw" / r.filepath))), [cv2.IMWRITE_JPEG_QUALITY, 95])
print("processed_224 written")

# ---------------------------------------------------------------- 5. offline augmentation (train only)
def augment(img):
    """img: uint8 BGR SIZE x SIZE. Random flip, rotation, zoom, brightness/contrast, light blur."""
    h, w = img.shape[:2]
    if rng.random() < 0.5: img = cv2.flip(img, 1)
    if rng.random() < 0.3: img = cv2.flip(img, 0)
    ang, zoom = rng.uniform(-25, 25), rng.uniform(0.85, 1.25)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, zoom)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    alpha, beta = rng.uniform(0.7, 1.3), rng.uniform(-30, 30)      # contrast, brightness
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.25: img = cv2.GaussianBlur(img, (3, 3), 0)
    return img

shutil.rmtree(ROOT / "data/train_augmented", ignore_errors=True)
train = df[df.split == "train"]
target = train.label.value_counts().max()
aug_rows = []
for c in CLASSES:
    sub = train[train.label == c]
    out_dir = ROOT / "data/train_augmented" / c
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in sub.itertuples():                                   # originals (resized only)
        shutil.copy(ROOT / "data" / r.processed_path, out_dir / Path(r.processed_path).name)
        aug_rows.append(dict(filepath=f"train_augmented/{c}/{Path(r.processed_path).name}", label=c,
                             label_id=CLASS_ID[c], is_augmented=0, source=r.filepath))
    for i in range(target - len(sub)):                           # augmented copies up to target
        r = sub.iloc[rng.integers(len(sub))]
        a = augment(cv2.imread(str(ROOT / "data" / r.processed_path)))
        name = f"aug{i:04d}_{Path(r.processed_path).name}"
        cv2.imwrite(str(out_dir / name), a, [cv2.IMWRITE_JPEG_QUALITY, 95])
        aug_rows.append(dict(filepath=f"train_augmented/{c}/{name}", label=c, label_id=CLASS_ID[c],
                             is_augmented=1, source=r.filepath))
pd.DataFrame(aug_rows).to_csv(ROOT / "data/splits/train_augmented.csv", index=False)
print(f"train_augmented written ({len(aug_rows)} images, target {target}/class)")

# ---------------------------------------------------------------- 6. stats tables
cnt = df.pivot_table(index="label", columns="split", values="filepath", aggfunc="count")[["train", "val", "test"]]
cnt["total"] = cnt.sum(axis=1); cnt["percent"] = (100 * cnt.total / cnt.total.sum()).round(1)
cnt.to_csv(ROOT / "data/stats/class_split_counts.csv")
summ = df.groupby("label").agg(images=("filepath", "count"), mean_brightness=("mean_brightness", "mean"),
                               corner_brightness=("corner_brightness", "mean"), file_kb=("file_kb", "mean")).round(1)
summ.to_csv(ROOT / "data/stats/class_summary.csv")
stats = dict(total_images=len(df), num_classes=len(CLASSES), classes=CLASSES,
             resolutions=df.groupby(["width", "height"]).size().reset_index(name="n").to_dict("records"),
             exact_duplicate_extra_copies=int(n_dup_extra),
             imbalance_ratio_max_over_min=round(df.label.value_counts().max() / df.label.value_counts().min(), 2),
             split_sizes=df.split.value_counts().to_dict(), seed=SEED, resize_mode=args.resize_mode, image_size=SIZE,
             augmented_train_total=len(aug_rows), augmented_target_per_class=int(target),
             overall_corner_brightness_mean=round(df.corner_brightness.mean(), 1),
             pct_images_with_bright_background=round(100 * (df.corner_brightness > 200).mean(), 1))
json.dump(stats, open(ROOT / "data/stats/dataset_stats.json", "w"), indent=2)

# ---------------------------------------------------------------- 7. figures
plt.rcParams.update({"font.size": 10, "figure.dpi": 130})
pal = plt.cm.tab10(np.arange(len(CLASSES)))
F = ROOT / "figures"
def rgb(path): return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

# fig01 class distribution
vc = df.label.value_counts().reindex(CLASSES)
fig, ax = plt.subplots(figsize=(7, 4))
b = ax.bar(CLASSES, vc.values, color=pal)
for rect, v in zip(b, vc.values): ax.text(rect.get_x() + rect.get_width() / 2, v + 8, f"{v}\n({100*v/len(df):.1f}%)", ha="center", fontsize=9)
ax.set_ylabel("Number of images"); ax.set_title("TrashNet class distribution"); ax.set_ylim(0, vc.max() * 1.2)
fig.tight_layout(); fig.savefig(F / "fig01_class_distribution.png"); plt.close()

# fig02 sample grid
fig, axes = plt.subplots(len(CLASSES), 5, figsize=(10, 12))
for i, c in enumerate(CLASSES):
    for j, r in enumerate(df[df.label == c].sample(5, random_state=SEED).itertuples()):
        axes[i, j].imshow(rgb(ROOT / "data/raw" / r.filepath)); axes[i, j].axis("off")
    axes[i, 0].set_title(c, loc="left", fontsize=11, fontweight="bold")
fig.tight_layout(); fig.savefig(F / "fig02_sample_grid.png"); plt.close()

# fig03 split distribution
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(len(CLASSES)); w = 0.27
for k, s in enumerate(["train", "val", "test"]):
    ax.bar(x + (k - 1) * w, cnt.loc[CLASSES, s], w, label=s)
ax.set_xticks(x); ax.set_xticklabels(CLASSES); ax.set_ylabel("Images"); ax.legend(); ax.set_title("Train / validation / test split per class (stratified)")
fig.tight_layout(); fig.savefig(F / "fig03_split_distribution.png"); plt.close()

# fig04 brightness + background by class
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
df.boxplot(column="mean_brightness", by="label", ax=axes[0], grid=False); axes[0].set_title("Mean grayscale brightness"); axes[0].set_xlabel("")
df.boxplot(column="corner_brightness", by="label", ax=axes[1], grid=False); axes[1].set_title("Background (corner) brightness"); axes[1].set_xlabel("")
fig.suptitle(""); fig.tight_layout(); fig.savefig(F / "fig04_brightness_by_class.png"); plt.close()

# fig05 preprocessing pipeline demo
demo = df[df.label == "plastic"].iloc[3]
orig = cv2.imread(str(ROOT / "data/raw" / demo.filepath))
res = resize_img(orig)
lab = cv2.cvtColor(res, cv2.COLOR_BGR2LAB); lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
blur = cv2.GaussianBlur(res, (5, 5), 0)
panels = [("Original 512x384", orig), (f"Resized {SIZE}x{SIZE}", res), ("CLAHE (optional)", clahe), ("Gaussian blur 5x5 (optional)", blur)]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for a, (t, im) in zip(axes, panels): a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); a.set_title(t, fontsize=10); a.axis("off")
fig.tight_layout(); fig.savefig(F / "fig05_preprocessing_steps.png"); plt.close()

# fig06 normalization effect on pixel values
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4)); v = res.astype(np.float32)
for a, (t, arr) in zip(axes, [("Raw pixels [0,255]", v), ("Scaled [0,1] (custom CNN)", v / 255.0), ("Scaled [-1,1] (MobileNetV2)", v / 127.5 - 1)]):
    a.hist(arr.ravel(), bins=50, color="steelblue"); a.set_title(t, fontsize=10)
fig.tight_layout(); fig.savefig(F / "fig06_normalization_histograms.png"); plt.close()

# fig07 CLAHE luminance histogram
g0 = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY); g1 = cv2.cvtColor(clahe, cv2.COLOR_BGR2GRAY)
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.hist(g0.ravel(), 64, alpha=.6, label="before"); ax.hist(g1.ravel(), 64, alpha=.6, label="after CLAHE")
ax.legend(); ax.set_title("Luminance histogram before / after CLAHE"); fig.tight_layout(); fig.savefig(F / "fig07_clahe_histogram.png"); plt.close()

# fig08 augmentation examples
src = cv2.imread(str(ROOT / "data" / train[train.label == "glass"].iloc[2].processed_path))
fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
axes[0, 0].imshow(cv2.cvtColor(src, cv2.COLOR_BGR2RGB)); axes[0, 0].set_title("Original (train)"); 
for a in axes.ravel()[1:]: a.imshow(cv2.cvtColor(augment(src), cv2.COLOR_BGR2RGB)); a.set_title("Augmented")
for a in axes.ravel(): a.axis("off")
fig.tight_layout(); fig.savefig(F / "fig08_augmentation_examples.png"); plt.close()

# fig09 training set before / after balancing
after = pd.DataFrame(aug_rows).groupby("label").size().reindex(CLASSES)
fig, ax = plt.subplots(figsize=(7, 4)); x = np.arange(len(CLASSES))
ax.bar(x - 0.2, train.label.value_counts().reindex(CLASSES), 0.4, label="train (original)")
ax.bar(x + 0.2, after, 0.4, label="train (after augmentation)")
ax.set_xticks(x); ax.set_xticklabels(CLASSES); ax.legend(); ax.set_title("Training-set class balance")
fig.tight_layout(); fig.savefig(F / "fig09_train_balance_before_after.png"); plt.close()
print("figures written")
print(cnt)
