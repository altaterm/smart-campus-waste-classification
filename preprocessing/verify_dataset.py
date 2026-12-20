"""verify_dataset.py -- run this after unzipping to confirm the data is intact and leak-free."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from preprocessing_utils import load_split, DATA, class_names

ok = True
def check(cond, msg):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + msg)

tr, va, te, ta = (load_split(n) for n in ["train", "val", "test", "train_augmented"])
check(len(tr) + len(va) + len(te) == 2527, f"split sizes {len(tr)}/{len(va)}/{len(te)} sum to 2527")
src = lambda d: set(d.filepath)
check(not (src(tr) & src(va)) and not (src(tr) & src(te)) and not (src(va) & src(te)), "no image appears in more than one split")
check(set(ta[ta.is_augmented == 0].source) == src(tr), "train_augmented originals == train split")
check(set(ta.source) <= src(tr), "augmented images derive only from TRAIN images (no val/test leakage)")
check(all(Path(p).exists() for d in (tr, va, te, ta) for p in d.path), "every listed file exists")
shapes = {Image.open(p).size for p in pd.concat([tr, va, te, ta]).path.sample(300, random_state=0)}
check(shapes == {(224, 224)}, f"sampled images are 224x224: {shapes}")
check(set(tr.label) == set(va.label) == set(te.label) == set(class_names()), "all 6 classes present in every split")
print("\nAll checks passed." if ok else "\nSOME CHECKS FAILED.")
sys.exit(0 if ok else 1)
