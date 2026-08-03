"""MinHash candidate generation plus embedding confirmation for story clustering."""
from __future__ import annotations
import hashlib, re
from collections import defaultdict
import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")

def shingles(text: str, width: int = 3) -> set[str]:
    tokens = TOKEN_RE.findall(text.casefold())
    if len(tokens) < width:
        return set(tokens)
    return {" ".join(tokens[i:i+width]) for i in range(len(tokens)-width+1)}

def cluster_records(records: list[dict], embeddings: np.ndarray,
                    lsh_threshold: float = .22, cosine_threshold: float = .82) -> list[dict]:
    from datasketch import MinHash, MinHashLSH
    if len(records) != len(embeddings):
        raise ValueError("records and embeddings must align")
    parent = list(range(len(records)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b: parent[max(a,b)] = min(a,b)
    lsh, hashes = MinHashLSH(threshold=lsh_threshold, num_perm=64), []
    for i, row in enumerate(records):
        value = MinHash(num_perm=64)
        terms = shingles(row["title"] + " " + row.get("abstract", ""))
        for term in terms: value.update(term.encode())
        hashes.append(value)
        for other in lsh.query(value):
            if float(np.dot(embeddings[i], embeddings[int(other)])) >= cosine_threshold:
                union(i, int(other))
        lsh.insert(str(i), value)
    groups = defaultdict(list)
    for i in range(len(records)): groups[find(i)].append(i)
    output = [dict(row) for row in records]
    for members in groups.values():
        identity = min(output[i]["news_id"] for i in members)
        cluster_id = "STORY-" + hashlib.sha256(identity.encode()).hexdigest()[:12]
        for i in members:
            output[i]["cluster_id"], output[i]["cluster_size"] = cluster_id, len(members)
    return output
