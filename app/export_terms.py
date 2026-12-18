"""Distill the frozen article vectors into a small offline title lookup."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.nn import functional as F

here = Path(__file__).resolve().parent
root = here.parent
data = root / "data/processed"
w = torch.load(root / "runs/content-nemotron3-hard-20260731/best.pt",
               map_location="cpu", weights_only=False)["model"]
w = {k.removeprefix("item_encoder."): v for k,v in w.items()}
rows = pd.read_parquet(data / "articles.parquet").sort_values("item_id")
with np.load(data / "article_embs_nemotron3.npz") as archive:
    assert np.array_equal(rows.item_id.to_numpy(), archive["item_ids"])
    x = torch.from_numpy(archive["embeddings"].astype("float32"))
for name in ["content_projection.0", "content_projection.3", "content_projection.4", "output_norm"]:
    args = w[name+".weight"], w[name+".bias"]
    if args[0].ndim == 2:
        x = F.linear(x, *args)
        if name.endswith(".0"):
            x = F.gelu(x)
    else:
        x = F.layer_norm(x, (128,), *args)
targets = x.numpy()
v = TfidfVectorizer(token_pattern=r"[a-z0-9]{2,}", binary=True, min_df=4,
                    max_features=16000, stop_words="english", dtype=np.float32)
train = v.fit_transform(rows.title.fillna(""))
mean = targets.mean(axis=0)
# Solve ridge regression for 128 outputs with a shared sparse matrix.
residual = train.T @ (targets - mean)
direction = residual.copy()
coeff = np.zeros_like(residual)
for _ in range(24):
    product = train.T @ (train @ direction) + 1.5 * direction
    rr = (residual**2).sum(axis=0)
    step = rr / (direction * product).sum(axis=0)
    coeff += step * direction
    residual -= step * product
    direction = residual + direction * ((residual**2).sum(axis=0) / rr)

live = json.loads((here/"assets/edition.json").read_text(encoding="utf8"))
ref = np.fromfile(here/"assets/reader.bin",dtype="<f4",count=len(live)*128).reshape(-1,128)
pred = v.transform([r["title"] for r in live]) @ coeff + mean
print("RSS cosine vs original, mean-only baseline", *[
    F.cosine_similarity(torch.tensor(y),torch.tensor(ref)).mean().item() for y in [pred,mean[None,:]]])
assert np.isfinite(coeff).all()
(here/"assets/terms.json").write_text(json.dumps(v.get_feature_names_out().tolist()), encoding="utf8")
np.concatenate([mean, v.idf_, coeff.ravel()]).astype("<f4").tofile(here/"assets/terms.bin")