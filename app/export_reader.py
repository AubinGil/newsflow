"""Export a local edition, projected articles and SASRec inference weights."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

here = Path(__file__).resolve().parent
root = here.parent
live = root / "data/live"
assets = here / "assets"
ckpt = torch.load(root / "runs/content-nemotron3-hard-20260731/best.pt",
                  map_location="cpu", weights_only=False)
weights = ckpt["model"]
config = ckpt["config"]
assert [config[k] for k in ("max_len","layers","heads","model_dim")] == [50,2,4,128]
rows = json.loads((live / "articles.json").read_text(encoding="utf8"))
by_id = {r["item_id"]:r for r in rows}
with np.load(live / "embeddings.npz") as data:
    rows = [by_id[int(i)] for i in data["item_ids"]]
    x = torch.from_numpy(data["embeddings"].astype("float32"))
assert len(rows) == len(by_id) == len(x) and len(rows) > 0
projection = nn.Sequential(nn.Linear(2048,128), nn.GELU(), nn.Dropout(), nn.Linear(128,128), nn.LayerNorm(128))
norm = nn.LayerNorm(128)
encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,512,batch_first=True,norm_first=True),
                                2,norm=nn.LayerNorm(128),enable_nested_tensor=False)
for module, prefix in [(projection,"item_encoder.content_projection."),(norm,"item_encoder.output_norm."),(encoder,"backbone.")]:
    module.load_state_dict({k[len(prefix):]:v for k,v in weights.items() if k.startswith(prefix)})
    module.eval()
with torch.no_grad():
    articles = norm(projection(x))
    positions = weights["position_embedding.weight"]
    with (assets / "reader.bin").open("wb") as out:
        for v in [articles,positions,*encoder.state_dict().values()]:
            out.write(v.contiguous().numpy().astype("<f4").tobytes())
    refs = {}
    for n in {1,min(len(rows),7),min(len(rows),50)}:
        hidden = articles[:n] + positions[:n]
        user = encoder(hidden, mask=torch.ones(n,n,dtype=torch.bool).triu(1))[-1]
        refs[n] = (articles @ user).tolist()
    (here / "test/reference.json").write_text(json.dumps(refs))
(assets / "edition.json").write_text(json.dumps(rows,ensure_ascii=False),encoding="utf8")
print(len(rows),list(encoder.state_dict()))