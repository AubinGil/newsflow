"""Local Newsflow demo server: personalized feed, article search, and static UI."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import threading
import uuid
import webbrowser
from collections import Counter
from datetime import datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "src" / "models"
sys.path.insert(0, str(MODELS_DIR))
from sasrec import SASRec  # noqa: E402
from train import load_content  # noqa: E402

TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"
TOKEN_RE = re.compile(r"[a-z0-9]+")
CYBER_QUERY = re.compile(r"\bcyber[\s-]?security\b", re.I)
CYBER_TERMS = re.compile(
    r"\b(?:cyber\w+|cyber[- ]security|data breaches?|data breach|hackers?|hacking|"
    r"malware|ransomware|phishing|spyware|botnets?|zero[- ]day|"
    r"security (?:flaws?|patches?)|vulnerabilit(?:y|ies)\b.*\b(?:attackers?|exploit\w*))\b", re.I
)
PROFILE_TARGETS = [
    ("World watcher", {"news"}),
    ("Sports desk", {"sports"}),
    ("Market pulse", {"finance", "autos"}),
    ("Culture mix", {"entertainment", "movies", "music", "tv"}),
    ("Life & health", {"health", "lifestyle", "foodanddrink"}),
]
MIN_TARGET_CLICKS = 3
RELEVANCE_FLOOR = 55
RELEVANCE_CEILING = 99
AIRFLOW_DAG_ID = "newsflow_live_refresh"
AIRFLOW_CONTAINER = os.environ.get(
    "NEWSFLOW_AIRFLOW_CONTAINER",
    "clinical-fhir-airflow-airflow-api-server-1",
)
NEWSFLOW_EMBED_URL = os.environ.get(
    "NEWSFLOW_EMBED_URL",
    "http://100.126.229.13:8093/embed",
)


def behavior_path(split: str) -> Path:
    base = ROOT / "data" / "mind" / f"MINDsmall_{split}"
    flat = base / "behaviors.tsv"
    return flat if flat.is_file() else base / f"MINDsmall_{split}" / "behaviors.tsv"


def default_checkpoint() -> Path:
    preferred = ROOT / "runs" / "content-nemotron3-hard-20260731" / "best.pt"
    if preferred.is_file():
        return preferred
    candidates = sorted((ROOT / "runs").glob("**/best.pt"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError("No trained checkpoint found under runs/. Train a model first.")
    return candidates[-1]


def safe_static_path(web_root: Path, request_path: str) -> Path | None:
    relative = unquote(request_path).lstrip("/") or "index.html"
    candidate = (web_root / relative).resolve()
    try:
        candidate.relative_to(web_root.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def standardize(values: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(values)
    sample = values[finite]
    if not len(sample):
        return values
    return torch.where(finite, (values - sample.mean()) / sample.std().clamp_min(1e-6), values)


def normalize_text(text: str) -> str:
    return " ".join(TOKEN_RE.findall(text.casefold()))


def strip_duplicate_abstract(title: str, abstract: str) -> str:
    """Drop abstracts that only restate the headline.

    Some MIND wire items carry the headline again as the abstract, which renders as
    the same sentence twice and leaves the lead card reserving height for nothing.
    """
    if not abstract.strip():
        return ""
    return "" if normalize_text(abstract) == normalize_text(title) else abstract


def dominant_target(categories: Counter) -> str | None:
    """Name the one reading profile a click history most clearly belongs to.

    A history claims a slot only when its best target set is strictly ahead of every
    other one, so a merely broad reader cannot fill two slots at once and appear in
    the demo as two different people.
    """
    ranked = sorted(
        (sum(categories[target] for target in targets), name) for name, targets in PROFILE_TARGETS
    )
    best, name = ranked[-1]
    runner_up, _ = ranked[-2]
    if best < MIN_TARGET_CLICKS or best == runner_up:
        return None
    return name


def relative_relevance(scores: list[float]) -> list[int]:
    """Rank the shown stories against each other rather than against an absolute scale.

    Anything worth displaying scores far out in the catalog's tail, so an absolute
    mapping pins every card to the ceiling and the badge stops carrying information.
    Spreading the displayed set restores the comparison the number actually makes.
    """
    if not scores:
        return []
    top, bottom = max(scores), min(scores)
    span = top - bottom
    if span < 1e-9:
        return [RELEVANCE_CEILING] * len(scores)
    scale = RELEVANCE_CEILING - RELEVANCE_FLOOR
    return [round(RELEVANCE_FLOOR + scale * (score - bottom) / span) for score in scores]


class NewsflowEngine:
    """Load the measured recommender once and expose small demo-friendly operations."""

    def __init__(self, checkpoint_path: Path, device_name: str = "cpu") -> None:
        self.device = torch.device(device_name)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

        articles_path = ROOT / "data" / "processed" / "articles.parquet"
        vocab_path = ROOT / "data" / "processed" / "item_vocab.json"
        if not articles_path.is_file() or not vocab_path.is_file():
            raise FileNotFoundError("Prepared data is missing. Run src/data/prepare.py first.")
        self.articles = pd.read_parquet(articles_path).sort_values("item_id")
        self.by_id = self.articles.set_index("item_id", drop=False)
        # Profile mining and feed diversity both read categories per item; a dict lookup
        # keeps that off the pandas indexer, which dominates startup otherwise.
        self.category_lookup = {
            int(item): str(category).lower()
            for item, category in zip(self.articles.item_id, self.articles.category)
        }
        self.vocab = json.loads(vocab_path.read_text(encoding="utf-8"))

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        num_items = int(checkpoint["num_items"])
        content = None
        if config["variant"] != "id":
            configured = Path(config.get("content_embeddings", ROOT / "data" / "processed" / "article_embs.npz"))
            if not configured.is_file():
                configured = ROOT / "data" / "processed" / "article_embs.npz"
            content = load_content(configured, num_items)
        self.model = SASRec(
            num_items=num_items,
            max_len=config["max_len"],
            model_dim=config["model_dim"],
            num_heads=config["heads"],
            num_layers=config["layers"],
            dropout=config["dropout"],
            variant=config["variant"],
            content_embeddings=content,
        )
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(self.device).eval()
        with torch.inference_mode():
            ids = torch.arange(num_items + 1, device=self.device)
            self.item_vectors = self.model.item_encoder(ids).float()
        self.popularity = self._load_popularity(num_items)
        self._live_lock = threading.RLock()
        self._live_signature = None
        self.live_articles, self.live_ids, self.live_vectors, self.live_recency = {}, [], None, None
        self.refresh_live(force=True)
        self.profiles = self._load_profiles()
        self.semantic_search = None

    @staticmethod
    def _live_paths() -> tuple[Path, Path]:
        return ROOT / "data/live/articles.json", ROOT / "data/live/embeddings.npz"

    def _current_live_signature(self):
        paths = self._live_paths()
        return tuple((path.stat().st_mtime_ns, path.stat().st_size) if path.is_file() else None
                     for path in paths)

    def refresh_live(self, force: bool = False) -> bool:
        """Swap in a complete changed sidecar, retaining the last good snapshot on races."""
        signature = self._current_live_signature()
        if not force and signature == self._live_signature:
            return False
        with self._live_lock:
            signature = self._current_live_signature()
            if not force and signature == self._live_signature:
                return False
            try:
                snapshot = self._load_live()
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                if force:
                    raise
                print(f"[newsflow] live refresh deferred: {exc}", flush=True)
                return False
            self.live_articles, self.live_ids, self.live_vectors, self.live_recency = snapshot
            self._live_signature = signature
            print(f"[newsflow] loaded {len(self.live_articles)} live stories", flush=True)
            return True

    def _load_live(self):
        catalog, embeddings = self._live_paths()
        if not catalog.is_file() or not embeddings.is_file():
            return {}, [], None, None
        rows = json.loads(catalog.read_text(encoding="utf-8"))
        with np.load(embeddings, allow_pickle=False) as data:
            raw = torch.from_numpy(data["embeddings"].astype(np.float32)).to(self.device)
            ids = data["item_ids"].astype(int).tolist()
        if raw.ndim != 2 or len(raw) != len(rows):
            raise RuntimeError("live catalog and embedding row counts disagree")
        encoder = self.model.item_encoder
        if encoder.content_projection is None:
            raise RuntimeError("live articles require a content checkpoint")
        expected_dimensions = encoder.content_projection[0].in_features
        if raw.shape[1] != expected_dimensions:
            raise RuntimeError(
                f"live embeddings have {raw.shape[1]} dimensions but the checkpoint expects "
                f"{expected_dimensions}; use the Nemotron checkpoint or re-embed with its encoder"
            )
        with torch.inference_mode():
            vectors = encoder.output_norm(encoder.content_projection(raw)).float()
        by_id = {int(row["item_id"]): row for row in rows}
        if set(ids) != set(by_id):
            raise RuntimeError("live catalog and embeddings disagree; rerun ingestion")
        now = datetime.now().astimezone()
        recency = torch.tensor([math.exp(-max(0, (now-datetime.fromisoformat(by_id[i]["first_seen"])).total_seconds())/86400)
                                for i in ids], device=self.device)
        return by_id, ids, vectors, standardize(recency)

    def _load_popularity(self, num_items: int) -> torch.Tensor:
        events: list[tuple[datetime, int]] = []
        with behavior_path("train").open(encoding="utf-8") as source:
            for line in source:
                _, _, stamp, _, impressions = line.rstrip("\r\n").split("\t")
                timestamp = datetime.strptime(stamp, TIME_FORMAT)
                for value in impressions.split():
                    article_id, _, label = value.rpartition("-")
                    if label == "1" and article_id in self.vocab:
                        events.append((timestamp, self.vocab[article_id]))
        cutoff = max(stamp for stamp, _ in events) - timedelta(hours=24)
        counts = Counter(item for stamp, item in events if stamp >= cutoff)
        values = torch.zeros(num_items + 1, dtype=torch.float32, device=self.device)
        for item, count in counts.items():
            values[item] = math.log1p(count)
        return standardize(values)

    def _load_profiles(self) -> list[dict]:
        """Mine one distinct dev reader per profile slot.

        Each user claims at most one slot, and only the slot its history dominates.
        Otherwise a single broad reader fills several slots and the demo offers the
        same person under different names.
        """
        selected: dict[str, dict] = {}
        spares: list[dict] = []
        with behavior_path("dev").open(encoding="utf-8") as source:
            for line in source:
                _, user_id, _, history_text, _ = line.rstrip("\r\n").split("\t")
                history = [self.vocab[item] for item in history_text.split() if item in self.vocab]
                if len(history) < 8:
                    continue
                categories = Counter(self.category_lookup[item] for item in history)
                profile = {
                    "source_user": user_id,
                    "history": history[-self.model.max_len :],
                    "categories": categories,
                }
                name = dominant_target(categories)
                if name is not None and name not in selected:
                    selected[name] = profile | {"name": name}
                    if len(selected) == len(PROFILE_TARGETS):
                        break
                elif len(spares) < len(PROFILE_TARGETS):
                    spares.append(profile)

        profiles = []
        for index, (name, _) in enumerate(PROFILE_TARGETS):
            profile = selected.get(name)
            matched = profile is not None
            if not matched:
                if not spares:
                    raise RuntimeError(f"No dev reader could be found for the {name!r} profile")
                profile = spares.pop(0) | {"name": name}
                print(
                    f"[newsflow] no reader dominated by {name!r} in the dev split; "
                    f"showing {profile['source_user']} as a stand-in",
                    flush=True,
                )
            profile["id"] = index
            profile["matched"] = matched
            profiles.append(profile)
        return profiles

    def article(
        self,
        item_id: int,
        reason: str = "",
        relevance: int | None = None,
        score: float | None = None,
    ) -> dict:
        if item_id in self.live_articles:
            row = self.live_articles[item_id]
            result = {"id": item_id, "news_id": row["news_id"], "category": "Live",
                      "subcategory": row["source"], "title": row["title"],
                      "first_seen": row.get("first_seen"),
                      "abstract": strip_duplicate_abstract(row["title"], row["abstract"]),
                      "url": row["url"]}
            if reason: result["reason"] = reason
            if relevance is not None: result["relevance"] = relevance
            if score is not None: result["score"] = round(float(score), 3)
            return result
        row = self.by_id.loc[item_id]
        abstract = "" if pd.isna(row.abstract) else strip_duplicate_abstract(str(row.title), str(row.abstract))
        result = {
            "id": int(item_id),
            "news_id": str(row.news_id),
            "category": str(row.category).replace("_", " ").title(),
            "subcategory": str(row.subcategory).replace("_", " ").title(),
            "title": str(row.title),
            "abstract": abstract,
            # The MIND corpus provides excerpts, not usable publisher URLs.
            "url": "",
        }
        if reason:
            result["reason"] = reason
        if relevance is not None:
            result["relevance"] = relevance
        if score is not None:
            result["score"] = round(float(score), 3)
        return result

    def public_profile(self, profile: dict) -> dict:
        # Lead with the categories that won the slot so the chip explains its own label;
        # a target set can outweigh a single larger category, which otherwise reads as
        # a mislabelled profile.
        targets = dict(PROFILE_TARGETS)[profile["name"]]
        ranked = [name for name, _ in profile["categories"].most_common()]
        ordered = [name for name in ranked if name in targets] + [name for name in ranked if name not in targets]
        categories = [name.title() for name in ordered[:3]]
        history = [self.article(item) for item in profile["history"][-5:]][::-1]
        return {
            "id": profile["id"],
            "name": profile["name"],
            "interests": categories,
            "history": history,
            "source": profile["source_user"],
            "matched": profile.get("matched", True),
        }

    def bootstrap(self) -> dict:
        self.refresh_live()
        return {
            "profiles": [self.public_profile(profile) for profile in self.profiles],
            "catalog_size": len(self.articles) + len(self.live_articles),
            "live_size": len(self.live_articles),
            "last_seen": max((row["first_seen"] for row in self.live_articles.values()), default=None),
            "model": "SASRec content + 24h signal",
        }

    def feed(
        self,
        profile_id: int,
        limit: int = 13,
        popularity_weight: float = 0.1,
        category_cap: int = 4,
    ) -> dict:
        if not 0 <= popularity_weight <= 0.5:
            raise ValueError("popularity must be between 0 and 0.5")
        if not 1 <= category_cap <= limit:
            raise ValueError(f"category_cap must be between 1 and {limit}")
        self.refresh_live()
        profile = self.profiles[profile_id % len(self.profiles)]
        history = profile["history"][-self.model.max_len :]
        inputs = torch.zeros(1, self.model.max_len, dtype=torch.long, device=self.device)
        inputs[0, -len(history) :] = torch.tensor(history, device=self.device)
        with torch.inference_mode():
            user = self.model.encode_user(inputs)[:, -1].float()
            neural = standardize((user @ self.item_vectors.T)[0])
            scores = (1 - popularity_weight) * neural + popularity_weight * self.popularity
            scores[0] = -torch.inf
            scores[torch.tensor(history, device=self.device)] = -torch.inf
            historical = [(float(scores[item]), int(item)) for item in
                          scores.topk(min(limit * 8, len(scores) - 1)).indices]
            live = []
            if self.live_vectors is not None:
                live_scores = 0.8 * standardize((user @ self.live_vectors.T)[0]) + 0.2 * self.live_recency
                live = sorted([(float(score), item) for score, item in zip(live_scores, self.live_ids)],
                              reverse=True)
            candidates = historical + live
            # The two sources have separately normalized priors. A small source quota
            # prevents the much larger historical catalog's extreme tail from making
            # every zero-click live item unreachable in the actual product.
            live_quota = min(4, len(live), max(1, limit // 3))
            candidate_ids = ([item for _, item in historical[:3]] +
                             [item for _, item in live[:live_quota]] +
                             [item for _, item in historical[3:]] +
                             [item for _, item in live[live_quota:]])

        chosen: list[int] = []
        category_counts: Counter[str] = Counter()
        seen_clusters: set[str] = set()
        for item in candidate_ids:
            category = "live" if item in self.live_articles else self.category_lookup[item]
            cluster = self.live_articles.get(item, {}).get("cluster_id")
            if cluster and cluster in seen_clusters:
                continue
            if category_counts[category] >= category_cap:
                continue
            chosen.append(item)
            if cluster: seen_clusters.add(cluster)
            category_counts[category] += 1
            if len(chosen) == limit:
                break

        score_by_item = {item: score for score, item in candidates}
        values = [score_by_item[item] for item in chosen]
        stories = []
        history_tensor = torch.tensor(history, device=self.device)
        for item, value, relevance in zip(chosen, values, relative_relevance(values)):
            vector = self.live_vectors[self.live_ids.index(item)] if item in self.live_articles else self.item_vectors[item]
            similarity = torch.mv(self.item_vectors[history_tensor], vector).argmax().item()
            because = self.article(history[similarity])["title"]
            stories.append(self.article(item, f"Because you read “{because}”", relevance, value))
        return {
            "profile": self.public_profile(profile),
            "stories": stories,
            "experiment": {
                "popularity_weight": popularity_weight,
                "category_cap": category_cap,
                "live_weight": 0.2,
            },
        }

    def compare(self, profile_id: int, popularity_weight: float, category_cap: int) -> dict:
        """Compare an experimental ranking with the frozen production recipe."""
        control = self.feed(profile_id, popularity_weight=0.1, category_cap=4)
        variant = self.feed(
            profile_id,
            popularity_weight=popularity_weight,
            category_cap=category_cap,
        )
        control_ids = [story["id"] for story in control["stories"]]
        variant_ids = [story["id"] for story in variant["stories"]]
        control_rank = {item: rank for rank, item in enumerate(control_ids, 1)}
        variant_rank = {item: rank for rank, item in enumerate(variant_ids, 1)}
        shared = set(control_ids) & set(variant_ids)
        overlap_at_10 = len(set(control_ids[:10]) & set(variant_ids[:10]))
        comparison_size = min(10, len(control_ids), len(variant_ids))
        mean_rank_shift = (
            sum(abs(control_rank[item] - variant_rank[item]) for item in shared) / len(shared)
            if shared else 0
        )
        return {
            "control": control,
            "variant": variant,
            "metrics": {
                "overlap_at_10": overlap_at_10,
                "changed_at_10": comparison_size - overlap_at_10,
                "mean_rank_shift": round(mean_rank_shift, 2),
                "control_categories": len({story["category"] for story in control["stories"][:10]}),
                "variant_categories": len({story["category"] for story in variant["stories"][:10]}),
            },
        }

    def publisher_search(self, query: str, limit: int = 20) -> dict:
        """Search the RSS catalog independently of the historical research index."""
        self.refresh_live()
        cyber = bool(CYBER_QUERY.search(query))
        terms = set(TOKEN_RE.findall(CYBER_QUERY.sub(" ", query).lower()))
        matches = []
        if terms or cyber:
            for item, row in self.live_articles.items():
                if urlparse(row.get("url") or "").scheme not in {"http", "https"}:
                    continue
                title = row["title"].lower()
                text = f"{title} {row.get('abstract', '')} {row['source']}".lower()
                if cyber and not CYBER_TERMS.search(text):
                    continue
                if terms.issubset(TOKEN_RE.findall(text)):
                    matches.append((query.lower() in title, row["first_seen"], item))
        matches.sort(reverse=True)
        return {"query": query, "mode": "publishers",
                "stories": [self.article(item) for _, _, item in matches[:limit]]}

    def search(self, query: str, limit: int = 20) -> dict:
        self.refresh_live()
        query = query.strip()
        tokens = set(TOKEN_RE.findall(query.lower()))
        if not tokens:
            return {"query": query, "stories": []}
        try:
            if self.semantic_search is None:
                from src.search.search import SemanticSearch
                self.semantic_search = SemanticSearch(
                    ROOT/"data/processed/article_embs_nemotron3.npz",
                    rerank_url="http://127.0.0.1:8001/rerank",
                    checkpoint_path=default_checkpoint(),
                    index_path=ROOT/"data/processed/faiss_nemotron_search.index")
            candidates, retrieval = self.semantic_search.retrieve(query,20)
            documents=[f"{self.by_id.loc[int(item)].title}. {self.by_id.loc[int(item)].abstract}"
                       for item in candidates]
            mode="semantic"
            try:
                order=self.semantic_search.rerank(query,documents,retrieval)
                candidates=candidates[order]; retrieval=retrieval[order]; mode="semantic + reranker"
            except (OSError, ValueError, KeyError):
                pass
            best=list(zip(retrieval[:limit].tolist(),candidates[:limit].tolist()))
            # The frozen semantic index covers MIND. Preserve immediate searchability
            # for hot-reloaded live items with a small exact lexical lane.
            live_matches=[]
            for item,row in self.live_articles.items():
                text=f"{row['title']} {row['abstract']}".lower()
                overlap=len(tokens & set(TOKEN_RE.findall(text)))
                if overlap:
                    live_matches.append((overlap/len(tokens),item))
            live_matches.sort(reverse=True)
            if live_matches:
                best=live_matches[:min(3,limit)]+best
                best=best[:limit]
            relevances=relative_relevance([score for score,_ in best])
            return {"query":query,"mode":mode,"stories":[
                self.article(item,f"Semantic match · {mode}",grade,score)
                for (score,item),grade in zip(best,relevances)]}
        except (OSError, RuntimeError, ValueError):
            pass
        phrase = query.lower()
        scored: list[tuple[float, int]] = []
        rows = list(self.articles.itertuples()) + [type("LiveRow", (), row) for row in self.live_articles.values()]
        for row in rows:
            title = str(row.title).lower()
            abstract = "" if pd.isna(row.abstract) else str(row.abstract).lower()
            title_tokens = set(TOKEN_RE.findall(title))
            abstract_tokens = set(TOKEN_RE.findall(abstract))
            overlap = len(tokens & title_tokens) * 4 + len(tokens & abstract_tokens)
            if overlap:
                # Reward covering the headline as well as the query: a one-word query
                # otherwise ties every title containing that word at an identical score.
                density = len(tokens & title_tokens) / max(len(title_tokens), 1)
                score = (
                    overlap / len(tokens)
                    + 2 * density
                    + (8 if phrase in title else 0)
                    + (2 if phrase in abstract else 0)
                )
                scored.append((score, int(row.item_id)))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        best = scored[:limit]
        relevances = relative_relevance([score for score, _ in best])
        stories = [
            self.article(item, f"Matched {query}", relevance, score)
            for (score, item), relevance in zip(best, relevances)
        ]
        return {"query": query, "mode":"lexical fallback", "stories": stories}

    def similar(self, item_id: int) -> dict:
        self.refresh_live()
        row = self.live_articles[item_id]
        cluster = row["cluster_id"]
        stories = [self.article(item) for item, value in self.live_articles.items()
                   if value.get("cluster_id") == cluster]
        return {"cluster_id": cluster, "stories": stories}

    def clusters_today(self) -> dict:
        self.refresh_live()
        groups: dict[str, list[int]] = {}
        for item, row in self.live_articles.items():
            groups.setdefault(row["cluster_id"], []).append(item)
        clusters = [{"id": key, "outlets": len(items), "lead": self.article(items[0]),
                     "stories": [self.article(item) for item in items]}
                    for key, items in groups.items() if len(items) > 1]
        clusters.sort(key=lambda value: (-value["outlets"], value["id"]))
        return {"clusters": clusters}


class NewsflowJobs:
    """Run a tiny, immutable command allow-list behind the local demo."""

    def __init__(self, engine: NewsflowEngine) -> None:
        self.engine = engine
        self._lock = threading.RLock()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="newsflow-job",
        )
        self._jobs: dict[str, dict] = {}

    def start(self, name: str) -> dict:
        if name != "rss_refresh":
            raise ValueError("unknown job")
        with self._lock:
            active = next(
                (job for job in self._jobs.values() if job["name"] == name and job["status"] in {"queued", "running"}),
                None,
            )
            if active:
                return dict(active)
            job_id = uuid.uuid4().hex[:12]
            job = {
                "id": job_id,
                "name": name,
                "status": "queued",
                "created_at": datetime.now().astimezone().isoformat(),
                "finished_at": None,
                "summary": "Waiting for the local pipeline lane.",
            }
            self._jobs[job_id] = job
            self._executor.submit(self._run, job_id)
            return dict(job)

    def _run(self, job_id: str) -> None:
        with self._lock:
            self._jobs[job_id]["status"] = "running"
            self._jobs[job_id]["summary"] = "Fetching, embedding, and clustering the live wire."
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.ingest.rss",
                    "--embed-url",
                    NEWSFLOW_EMBED_URL,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=1800,
                check=False,
            )
            if result.returncode:
                tail = (result.stderr or result.stdout or "ingestion failed").strip().splitlines()[-1]
                raise RuntimeError(tail)
            self.engine.refresh_live(force=True)
            report_path = ROOT / "runs" / "live-ingest-smoke.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            summary = (
                f"{report.get('catalog_size', len(self.engine.live_articles))} live stories; "
                f"{report.get('added', 0)} new."
            )
            status = "succeeded"
        except Exception as exc:
            status, summary = "failed", str(exc)
        with self._lock:
            self._jobs[job_id].update(
                status=status,
                summary=summary,
                finished_at=datetime.now().astimezone().isoformat(),
            )

    def get(self, job_id: str) -> dict:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(job_id)
            return dict(self._jobs[job_id])

    def recent(self) -> list[dict]:
        with self._lock:
            return [dict(job) for job in reversed(list(self._jobs.values())[-10:])]


def trigger_airflow_refresh() -> dict:
    """Trigger one fixed DAG; no container name, command, or arguments come from the request."""
    result = subprocess.run(
        [
            "docker", "exec", AIRFLOW_CONTAINER, "airflow", "dags", "trigger",
            AIRFLOW_DAG_ID, "--output", "json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout or "Airflow trigger failed").strip())
    return {"status": "submitted", "dag_id": AIRFLOW_DAG_ID}


def make_handler(engine: NewsflowEngine, web_root: Path, jobs: NewsflowJobs | None = None):
    jobs = jobs or NewsflowJobs(engine)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            print(f"{self.address_string()} - {fmt % args}")

        def send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def orchestration_allowed(self) -> bool:
            if self.headers.get("X-NewsFlow-Orchestrator") == "airflow":
                return True
            origin = self.headers.get("Origin", "")
            if not origin:
                return False
            parsed = urlparse(origin)
            return parsed.hostname in {"127.0.0.1", "localhost"} and parsed.port == self.server.server_port

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            try:
                if parsed.path == "/api/health":
                    self.send_json({"status": "ok"})
                    return
                if parsed.path == "/api/bootstrap":
                    self.send_json(engine.bootstrap())
                    return
                if parsed.path == "/api/feed":
                    profile_id = int(params.get("profile", ["0"])[0])
                    popularity = float(params.get("popularity", ["0.1"])[0])
                    category_cap = int(params.get("category_cap", ["4"])[0])
                    self.send_json(engine.feed(profile_id, popularity_weight=popularity, category_cap=category_cap))
                    return
                if parsed.path == "/api/compare":
                    profile_id = int(params.get("profile", ["0"])[0])
                    popularity = float(params.get("popularity", ["0.1"])[0])
                    category_cap = int(params.get("category_cap", ["4"])[0])
                    self.send_json(engine.compare(profile_id, popularity, category_cap))
                    return
                if parsed.path == "/api/search":
                    query = params.get("q", [""])[0]
                    if params.get("scope") == ["publishers"]:
                        self.send_json(engine.publisher_search(query))
                    else:
                        self.send_json(engine.search(query))
                    return
                if parsed.path == "/api/clusters/today":
                    self.send_json(engine.clusters_today())
                    return
                if parsed.path == "/api/jobs":
                    self.send_json({"jobs": jobs.recent()})
                    return
                if parsed.path.startswith("/api/jobs/"):
                    self.send_json(jobs.get(parsed.path.rsplit("/", 1)[-1]))
                    return
                if parsed.path.startswith("/api/similar/"):
                    self.send_json(engine.similar(int(parsed.path.rsplit("/", 1)[-1])))
                    return
            except (ValueError, IndexError) as exc:
                self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:  # keep the local UI actionable
                self.send_json({"error": f"Request failed: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            target = safe_static_path(web_root, parsed.path)
            if target is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            mime = {
                ".html": "text/html",
                ".css": "text/css",
                ".js": "text/javascript",
                ".png": "image/png",
                ".svg": "image/svg+xml",
            }.get(target.suffix, "application/octet-stream")
            body = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            content_type = f"{mime}; charset=utf-8" if target.suffix in {".html", ".css", ".js"} else mime
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if not self.orchestration_allowed():
                self.send_json({"error": "orchestration request rejected"}, HTTPStatus.FORBIDDEN)
                return
            try:
                if parsed.path == "/api/jobs/rss_refresh":
                    self.send_json(jobs.start("rss_refresh"), HTTPStatus.ACCEPTED)
                    return
                if parsed.path == "/api/airflow/newsflow_live_refresh":
                    self.send_json(trigger_airflow_refresh(), HTTPStatus.ACCEPTED)
                    return
                self.send_json({"error": "unknown action"}, HTTPStatus.NOT_FOUND)
            except (OSError, RuntimeError, ValueError) as exc:
                self.send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    checkpoint = args.checkpoint or default_checkpoint()
    print(f"Loading Newsflow from {checkpoint} ...", flush=True)
    engine = NewsflowEngine(checkpoint, args.device)
    jobs = NewsflowJobs(engine)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, ROOT / "web", jobs))
    url = f"http://{args.host}:{args.port}"
    print(f"Newsflow is ready at {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Newsflow.")
        server.server_close()


if __name__ == "__main__":
    main()
