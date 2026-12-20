"""
preprocessing_utils.py -- helpers for Member 3 / Member 4 to load Member 2's data.

Images in data/processed_224 and data/train_augmented are 224x224 RGB JPEGs, NOT normalized.
Normalize at load time, and use the SAME normalization for train / val / test:
    custom CNN   -> scale to [0, 1]            (normalize_01)
    MobileNetV2  -> scale to [-1, 1]           (normalize_mobilenet, same as keras preprocess_input)
Splits: data/splits/{train,val,test}.csv  (train_augmented.csv = train + offline-augmented copies).
Never use augmented images in val/test.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image

DATA = Path(__file__).resolve().parent.parent / "data"

def class_names():
    m = json.load(open(DATA / "splits/class_names.json"))
    return [k for k, _ in sorted(m.items(), key=lambda kv: kv[1])]

def load_split(name):
    """name in {'train','val','test','train_augmented'} -> DataFrame with absolute 'path' column."""
    df = pd.read_csv(DATA / f"splits/{name}.csv")
    col = "filepath" if name == "train_augmented" else "processed_path"
    df["path"] = df[col].apply(lambda p: str(DATA / p))
    return df

def normalize_01(x):          return x.astype(np.float32) / 255.0
def normalize_mobilenet(x):   return x.astype(np.float32) / 127.5 - 1.0

def load_arrays(name, normalizer=normalize_01):
    df = load_split(name)
    X = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in df.path])
    return normalizer(X), df.label_id.values

# ---- Keras (TensorFlow) example ---------------------------------------------------------------
def keras_dataset(name, batch=32, mobilenet=False, shuffle=False):
    import tensorflow as tf
    df = load_split(name)
    norm = (lambda x: x / 127.5 - 1.0) if mobilenet else (lambda x: x / 255.0)
    def _load(p, y):
        img = tf.image.decode_jpeg(tf.io.read_file(p), channels=3)
        img = tf.image.resize(img, (224, 224))
        return norm(tf.cast(img, tf.float32)), y
    ds = tf.data.Dataset.from_tensor_slices((df.path.values, df.label_id.values))
    if shuffle: ds = ds.shuffle(len(df), seed=42)
    return ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)

# ---- PyTorch example --------------------------------------------------------------------------
def torch_dataset(name, mobilenet=False):
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms as T
    df = load_split(name)
    mean, std = ((0.5,) * 3, (0.5,) * 3) if mobilenet else ((0.0,) * 3, (1.0,) * 3)  # [-1,1] vs [0,1]
    tf_ = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    class DS(Dataset):
        def __len__(self): return len(df)
        def __getitem__(self, i): return tf_(Image.open(df.path[i]).convert("RGB")), int(df.label_id[i])
    return DS()
