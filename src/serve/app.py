"""Local Newsflow demo server: personalized feed, article search, and static UI."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import threading
import webbrowser
from collections import Counter
from datetime import datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "src" / "models"
sys.path.insert(0, str(MODELS_DIR))
from sasrec import SASRec  # noqa: E402
from train import load_content  # noqa: E402

TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"
TOKEN_RE = re.compile(r"[a-z0-9]+")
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


def behavior_path(split: str) -> Path:
    base = ROOT / "data" / "mind" / f"MINDsmall_{split}"
    flat = base / "behaviors.tsv"
    return flat if flat.is_file() else base / f"MINDsmall_{split}" / "behaviors.tsv"


def default_checkpoint() -> Path:
    preferred = ROOT / "runs" / "content-hard-20260731-134421" / "best.pt"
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
        self.profiles = self._load_profiles()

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
        row = self.by_id.loc[item_id]
        abstract = "" if pd.isna(row.abstract) else strip_duplicate_abstract(str(row.title), str(row.abstract))
        result = {
            "id": int(item_id),
            "news_id": str(row.news_id),
            "category": str(row.category).replace("_", " ").title(),
            "subcategory": str(row.subcategory).replace("_", " ").title(),
            "title": str(row.title),
            "abstract": abstract,
            "url": "" if pd.isna(row.url) else str(row.url),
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
        return {
            "profiles": [self.public_profile(profile) for profile in self.profiles],
            "catalog_size": len(self.articles),
            "model": "SASRec content + 24h signal",
        }

    def feed(self, profile_id: int, limit: int = 13) -> dict:
        profile = self.profiles[profile_id % len(self.profiles)]
        history = profile["history"][-self.model.max_len :]
        inputs = torch.zeros(1, self.model.max_len, dtype=torch.long, device=self.device)
        inputs[0, -len(history) :] = torch.tensor(history, device=self.device)
        with torch.inference_mode():
            user = self.model.encode_user(inputs)[:, -1].float()
            neural = standardize((user @ self.item_vectors.T)[0])
            scores = 0.9 * neural + 0.1 * self.popularity
            scores[0] = -torch.inf
            scores[torch.tensor(history, device=self.device)] = -torch.inf
            candidate_ids = scores.topk(min(limit * 8, len(scores) - 1)).indices.tolist()

        chosen: list[int] = []
        category_counts: Counter[str] = Counter()
        for item in candidate_ids:
            category = self.category_lookup[item]
            if category_counts[category] >= 4:
                continue
            chosen.append(item)
            category_counts[category] += 1
            if len(chosen) == limit:
                break

        values = [float(scores[item].cpu()) for item in chosen]
        stories = []
        history_tensor = torch.tensor(history, device=self.device)
        for item, value, relevance in zip(chosen, values, relative_relevance(values)):
            similarity = torch.mv(self.item_vectors[history_tensor], self.item_vectors[item]).argmax().item()
            because = self.article(history[similarity])["title"]
            stories.append(self.article(item, f"Because you read “{because}”", relevance, value))
        return {"profile": self.public_profile(profile), "stories": stories}

    def search(self, query: str, limit: int = 20) -> dict:
        query = query.strip()
        tokens = set(TOKEN_RE.findall(query.lower()))
        if not tokens:
            return {"query": query, "stories": []}
        phrase = query.lower()
        scored: list[tuple[float, int]] = []
        for row in self.articles.itertuples():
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
        return {"query": query, "stories": stories}


def make_handler(engine: NewsflowEngine, web_root: Path):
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
                    self.send_json(engine.feed(profile_id))
                    return
                if parsed.path == "/api/search":
                    query = params.get("q", [""])[0]
                    self.send_json(engine.search(query))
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
            mime = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}.get(target.suffix, "application/octet-stream")
            body = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mime}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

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
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, ROOT / "web"))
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
