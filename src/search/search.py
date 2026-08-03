"""Exact Nemotron retrieval and optional frozen-weight reranking."""
from __future__ import annotations
import json, time, urllib.request
from pathlib import Path
import faiss
import numpy as np
import torch
from torch import nn
from src.data.embed_articles_nemotron import DEFAULT_URL, request_embeddings

class SemanticSearch:
    def __init__(self, embeddings_path: Path, embed_url: str = DEFAULT_URL,
                 rerank_url: str | None = None, checkpoint_path: Path | None = None,
                 index_path: Path | None = None):
        checkpoint_path = checkpoint_path or Path("runs/content-nemotron3-hard-20260731/best.pt")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state, dim = checkpoint["model"], checkpoint["config"]["model_dim"]
        self.projection = nn.Sequential(nn.Linear(2048, dim), nn.GELU(), nn.Dropout(0),
                                        nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.output_norm = nn.LayerNorm(dim)
        prefix = "item_encoder.content_projection."
        self.projection.load_state_dict({key[len(prefix):]:value for key,value in state.items()
                                         if key.startswith(prefix)})
        self.output_norm.load_state_dict({key.split(".")[-1]:value for key,value in state.items()
                                          if key.startswith("item_encoder.output_norm.")})
        self.projection.eval(); self.output_norm.eval()
        with np.load(embeddings_path, allow_pickle=False) as data:
            self.item_ids = data["item_ids"].astype(np.int64)
            if index_path and index_path.is_file():
                self.index=faiss.read_index(str(index_path))
            else:
                raw = data["embeddings"]
                with torch.inference_mode():
                    pieces=[self.output_norm(self.projection(torch.from_numpy(chunk))).numpy()
                            for chunk in np.array_split(raw, max(1, len(raw)//2048))]
                vectors=np.ascontiguousarray(np.concatenate(pieces).astype(np.float32))
                self.index=faiss.IndexFlatIP(vectors.shape[1]); self.index.add(vectors)
                if index_path: faiss.write_index(self.index,str(index_path))
        self.embed_url, self.rerank_url = embed_url, rerank_url

    def retrieve(self, query: str, k: int = 20):
        vector, _ = request_embeddings(self.embed_url, [query], 300, "query")
        with torch.inference_mode():
            vector=self.output_norm(self.projection(torch.from_numpy(vector))).numpy()
        scores, rows = self.index.search(np.ascontiguousarray(vector), k)
        return self.item_ids[rows[0]], scores[0]

    def rerank(self, query: str, documents: list[str], retrieval_scores: np.ndarray):
        if not self.rerank_url:
            return np.arange(len(documents))
        payload = json.dumps({"model":"nvidia/llama-nemotron-rerank-1b-v2",
                              "query":query,"documents":documents}).encode()
        request = urllib.request.Request(self.rerank_url, data=payload,
                                         headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(request, timeout=300) as response: result = json.load(response)
        cross = np.full(len(documents), -30.0)
        for row in result["results"]: cross[row["index"]] = np.log(max(row["relevance_score"], 1e-12))
        z = lambda x: (x-x.mean()) / max(x.std(), 1e-6)
        return np.argsort(-(0.2*z(retrieval_scores.astype(float)) + 0.8*z(cross)))
