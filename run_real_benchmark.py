from __future__ import annotations

import argparse
import ast
import gzip
import json
import math
import os
import re
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import shapiro, ttest_rel, wilcoxon


MOVIELENS_100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
AMAZON_VIDEO_5_REVIEW_URL = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
    "reviews_Amazon_Instant_Video_5.json.gz"
)
AMAZON_VIDEO_5_META_URL = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
    "meta_Amazon_Instant_Video.json.gz"
)
AMAZON_CLOTHING_5_REVIEW_URL = (
    "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
    "reviews_Clothing_Shoes_and_Jewelry_5.json.gz"
)
AMAZON_CLOTHING_5_META_URL = (
    "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
    "meta_Clothing_Shoes_and_Jewelry.json.gz"
)
AMAZON_CLOTHING_IMAGE_URLS = [
    (
        "http://snap.stanford.edu/data/amazon/productGraph/image_features/categoryFiles/"
        "image_features_Clothing_Shoes_and_Jewelry.b"
    ),
    (
        "https://snap.stanford.edu/data/amazon/productGraph/image_features/categoryFiles/"
        "image_features_Clothing_Shoes_and_Jewelry.b"
    ),
    (
        "http://snap.stanford.edu/data/amazon/productGraph/image_features/"
        "image_features_Clothing_Shoes_and_Jewelry.b"
    ),
    (
        "http://snap.stanford.edu/data/amazon/productGraph/image_features/"
        "image_features_Clothing_Shoes_and_Jewelry.b.gz"
    ),
]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_ml100k(data_root: Path) -> Path:
    data_root.mkdir(parents=True, exist_ok=True)
    target_dir = data_root / "ml-100k"
    if target_dir.exists():
        return target_dir

    zip_path = data_root / "ml-100k.zip"
    print(f"[Data] Downloading MovieLens-100K to {zip_path} ...")
    urllib.request.urlretrieve(MOVIELENS_100K_URL, zip_path)
    print("[Data] Extracting archive ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_root)
    return target_dir


def _parse_json_like_line(raw: str) -> dict:
    s = raw.strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        try:
            obj = ast.literal_eval(s)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}


def ensure_amazon_video_5core(data_root: Path) -> tuple[Path, Path]:
    amazon_dir = data_root / "amazon_video_5core"
    amazon_dir.mkdir(parents=True, exist_ok=True)
    review_path = amazon_dir / "reviews_Amazon_Instant_Video_5.json.gz"
    meta_path = amazon_dir / "meta_Amazon_Instant_Video.json.gz"
    if not review_path.exists():
        print(f"[Data] Downloading Amazon Video reviews to {review_path} ...")
        urllib.request.urlretrieve(AMAZON_VIDEO_5_REVIEW_URL, review_path)
    if not meta_path.exists():
        print(f"[Data] Downloading Amazon Video meta to {meta_path} ...")
        urllib.request.urlretrieve(AMAZON_VIDEO_5_META_URL, meta_path)
    return review_path, meta_path


def _download_first_available(urls: list[str], target_path: Path) -> None:
    last_err: Exception | None = None
    for u in urls:
        try:
            print(f"[Data] Downloading {u} -> {target_path} ...")
            urllib.request.urlretrieve(u, target_path)
            return
        except Exception as exc:  # pragma: no cover - network dependent
            last_err = exc
            continue
    raise RuntimeError(f"Failed to download any candidate URL for {target_path}") from last_err


def ensure_amazon_clothing_5core(data_root: Path, use_image_features: bool) -> tuple[Path, Path, Path | None]:
    out_dir = data_root / "amazon_clothing_5core"
    out_dir.mkdir(parents=True, exist_ok=True)
    review_path = out_dir / "reviews_Clothing_Shoes_and_Jewelry_5.json.gz"
    meta_path = out_dir / "meta_Clothing_Shoes_and_Jewelry.json.gz"
    image_path = out_dir / "image_features_Clothing_Shoes_and_Jewelry.b"
    image_path_gz = out_dir / "image_features_Clothing_Shoes_and_Jewelry.b.gz"
    if image_path.exists() and image_path.stat().st_size < 1024 * 1024:
        image_path.unlink(missing_ok=True)
    if image_path_gz.exists() and image_path_gz.stat().st_size < 1024 * 1024:
        image_path_gz.unlink(missing_ok=True)

    if not review_path.exists():
        urllib.request.urlretrieve(AMAZON_CLOTHING_5_REVIEW_URL, review_path)
    if not meta_path.exists():
        urllib.request.urlretrieve(AMAZON_CLOTHING_5_META_URL, meta_path)
    if not use_image_features:
        return review_path, meta_path, None
    if not image_path.exists() and not image_path_gz.exists():
        try:
            _download_first_available(AMAZON_CLOTHING_IMAGE_URLS, image_path)
            if image_path.exists() and image_path.suffix == ".gz":
                image_path_gz = image_path
                image_path = out_dir / "image_features_Clothing_Shoes_and_Jewelry.b"
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"[Warn] Image features unavailable, fallback to metadata-side features: {exc}")
            return review_path, meta_path, None
    if image_path.exists():
        return review_path, meta_path, image_path
    if image_path_gz.exists():
        return review_path, meta_path, image_path_gz
    return review_path, meta_path, None


def _tokenize_title(title: str) -> list[str]:
    clean = re.sub(r"\(\d{4}\)", "", title).lower()
    return [t for t in re.split(r"[^a-z0-9]+", clean) if t]


def _hashed_bow(tokens: list[str], dim: int) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    if not tokens:
        return vec
    for tk in tokens:
        idx = hash(tk) % dim
        vec[idx] += 1.0
    vec /= max(1.0, np.linalg.norm(vec))
    return vec


def _parse_year_from_title(title: str) -> float:
    m = re.search(r"\((\d{4})\)", title)
    if not m:
        return 0.0
    year = int(m.group(1))
    # Normalize roughly in MovieLens range.
    return float((year - 1900) / 120.0)


def _build_hashed_tfidf(titles: list[str], dim: int) -> np.ndarray:
    tokenized = [_tokenize_title(t) for t in titles]
    n_docs = len(tokenized)
    df = np.zeros(dim, dtype=np.float32)
    for toks in tokenized:
        seen = set()
        for tk in toks:
            idx = hash(tk) % dim
            if idx not in seen:
                df[idx] += 1.0
                seen.add(idx)
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0

    features = np.zeros((n_docs, dim), dtype=np.float32)
    for i, toks in enumerate(tokenized):
        if not toks:
            continue
        tf = np.zeros(dim, dtype=np.float32)
        for tk in toks:
            tf[hash(tk) % dim] += 1.0
        tf /= max(1.0, tf.sum())
        vec = tf * idf
        norm = np.linalg.norm(vec) + 1e-8
        features[i] = (vec / norm).astype(np.float32)
    return features


def _build_sbert_embeddings(
    titles: list[str],
    cache_dir: Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_name = f"sbert_{model_name.replace('/', '_')}_{len(titles)}.npy"
    cache_path = cache_dir / cache_name
    if cache_path.exists():
        return np.load(cache_path).astype(np.float32)

    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # pragma: no cover - runtime dependency message
        raise RuntimeError(
            "Sentence-BERT mode requires `sentence-transformers`. "
            "Install dependencies from requirements.txt."
        ) from exc

    model = SentenceTransformer(model_name)
    emb = model.encode(
        titles,
        batch_size=128,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    np.save(cache_path, emb)
    return emb


@dataclass
class RealData:
    dataset_name: str
    num_users: int
    num_items: int
    interactions: pd.DataFrame
    user_features: np.ndarray
    title_features: np.ndarray
    genre_features: np.ndarray


def load_movielens_100k(
    data_root: Path,
    text_dim: int = 64,
    genre_dim: int = 64,
    seed: int = 42,
    text_feature_mode: str = "tfidf",
    sbert_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> RealData:
    ml_dir = ensure_ml100k(data_root)

    ratings = pd.read_csv(
        ml_dir / "u.data",
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
        engine="python",
    )
    items = pd.read_csv(
        ml_dir / "u.item",
        sep="|",
        names=[
            "item_id",
            "title",
            "release_date",
            "video_release_date",
            "imdb_url",
            "unknown",
            "Action",
            "Adventure",
            "Animation",
            "Children",
            "Comedy",
            "Crime",
            "Documentary",
            "Drama",
            "Fantasy",
            "FilmNoir",
            "Horror",
            "Musical",
            "Mystery",
            "Romance",
            "SciFi",
            "Thriller",
            "War",
            "Western",
        ],
        encoding="latin-1",
        engine="python",
    )
    users = pd.read_csv(
        ml_dir / "u.user",
        sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
        encoding="latin-1",
        engine="python",
    )

    ratings = ratings[ratings["rating"] >= 4].copy()

    user_ids = sorted(ratings["user_id"].unique().tolist())
    item_ids = sorted(items["item_id"].unique().tolist())
    u_map = {uid: i for i, uid in enumerate(user_ids)}
    i_map = {iid: i for i, iid in enumerate(item_ids)}

    ratings = ratings[ratings["item_id"].isin(i_map)].copy()
    ratings["user_id"] = ratings["user_id"].map(u_map)
    ratings["item_id"] = ratings["item_id"].map(i_map)

    users = users[users["user_id"].isin(u_map)].copy()
    users["user_id"] = users["user_id"].map(u_map)
    users = users.sort_values("user_id")
    age_raw = users["age"].astype(np.float32).to_numpy().reshape(-1, 1)
    age_norm = (age_raw - 35.0) / 20.0
    gender_raw = users["gender"].astype(str).str.upper()
    gender_bin = (gender_raw == "M").astype(np.float32).to_numpy().reshape(-1, 1)
    occ_values = users["occupation"].astype(str).tolist()
    occ_vocab = {name: i for i, name in enumerate(sorted(set(occ_values)))}
    occ_onehot = np.zeros((len(users), len(occ_vocab)), dtype=np.float32)
    for idx, occ in enumerate(occ_values):
        occ_onehot[idx, occ_vocab[occ]] = 1.0
    user_features = np.concatenate([age_norm, gender_bin, occ_onehot], axis=1).astype(np.float32)

    items = items[items["item_id"].isin(i_map)].copy()
    items["item_id"] = items["item_id"].map(i_map)
    items = items.sort_values("item_id")

    titles = items["title"].astype(str).tolist()
    if text_feature_mode == "tfidf":
        title_features = _build_hashed_tfidf(titles, text_dim)
    elif text_feature_mode == "sbert":
        title_features = _build_sbert_embeddings(
            titles=titles,
            cache_dir=data_root / "feature_cache",
            model_name=sbert_model_name,
        )
    else:
        raise ValueError(f"Unsupported text_feature_mode: {text_feature_mode}")

    genre_cols = [
        "unknown",
        "Action",
        "Adventure",
        "Animation",
        "Children",
        "Comedy",
        "Crime",
        "Documentary",
        "Drama",
        "Fantasy",
        "FilmNoir",
        "Horror",
        "Musical",
        "Mystery",
        "Romance",
        "SciFi",
        "Thriller",
        "War",
        "Western",
    ]
    genre_raw = items[genre_cols].to_numpy(dtype=np.float32)
    years = np.array([_parse_year_from_title(t) for t in titles], dtype=np.float32).reshape(-1, 1)
    genre_aug = np.concatenate([genre_raw, years], axis=1)
    rng = np.random.default_rng(seed)
    proj = rng.normal(0, 0.4, size=(genre_aug.shape[1], genre_dim)).astype(np.float32)
    genre_features = genre_aug @ proj
    norms = np.linalg.norm(genre_features, axis=1, keepdims=True) + 1e-8
    genre_features = genre_features / norms

    return RealData(
        dataset_name="ml100k",
        num_users=len(user_ids),
        num_items=len(item_ids),
        interactions=ratings[["user_id", "item_id", "timestamp"]].reset_index(drop=True),
        user_features=user_features,
        title_features=title_features,
        genre_features=genre_features,
    )


def load_amazon_video_5core(
    data_root: Path,
    text_dim: int = 64,
    genre_dim: int = 64,
    text_feature_mode: str = "tfidf",
    sbert_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> RealData:
    review_path, meta_path = ensure_amazon_video_5core(data_root)

    rows: list[dict[str, float | str | int]] = []
    with gzip.open(review_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            obj = _parse_json_like_line(line)
            if not obj:
                continue
            overall = float(obj.get("overall", 0.0))
            if overall < 4.0:
                continue
            reviewer = str(obj.get("reviewerID", "")).strip()
            asin = str(obj.get("asin", "")).strip()
            ts = int(obj.get("unixReviewTime", 0))
            if not reviewer or not asin or ts <= 0:
                continue
            rows.append({"user_raw": reviewer, "item_raw": asin, "timestamp": ts})
    interactions_raw = pd.DataFrame(rows)
    if interactions_raw.empty:
        raise RuntimeError("Amazon Video reviews parsed empty after filtering.")

    meta_map: dict[str, dict] = {}
    with gzip.open(meta_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            obj = _parse_json_like_line(line)
            if not obj:
                continue
            asin = str(obj.get("asin", "")).strip()
            if not asin:
                continue
            meta_map[asin] = obj

    interactions_raw = interactions_raw[interactions_raw["item_raw"].isin(meta_map.keys())].copy()
    if interactions_raw.empty:
        raise RuntimeError("Amazon Video interactions have no overlap with metadata.")

    user_vals = sorted(interactions_raw["user_raw"].unique().tolist())
    item_vals = sorted(interactions_raw["item_raw"].unique().tolist())
    u_map = {uid: i for i, uid in enumerate(user_vals)}
    i_map = {iid: i for i, iid in enumerate(item_vals)}

    interactions_raw["user_id"] = interactions_raw["user_raw"].map(u_map)
    interactions_raw["item_id"] = interactions_raw["item_raw"].map(i_map)
    interactions = interactions_raw[["user_id", "item_id", "timestamp"]].sort_values("timestamp").reset_index(
        drop=True
    )

    item_meta_sorted = [meta_map[item_raw] for item_raw in item_vals]

    titles: list[str] = []
    cat_tokens: list[list[str]] = []
    for m in item_meta_sorted:
        title = str(m.get("title", "")).strip()
        desc = m.get("description", "")
        if isinstance(desc, list):
            desc_text = " ".join(str(x) for x in desc)
        else:
            desc_text = str(desc)
        full_text = f"{title}. {desc_text}".strip()
        titles.append(full_text if full_text else title if title else "unknown item")

        brand = str(m.get("brand", "")).strip().lower()
        cats = m.get("categories", [])
        tokens: list[str] = []
        if brand:
            tokens.append(f"brand_{brand}")
        if isinstance(cats, list):
            for c in cats:
                if isinstance(c, list):
                    for x in c:
                        if x:
                            tokens.extend(_tokenize_title(str(x)))
                elif c:
                    tokens.extend(_tokenize_title(str(c)))
        cat_tokens.append(tokens)

    if text_feature_mode == "tfidf":
        title_features = _build_hashed_tfidf(titles, text_dim)
    elif text_feature_mode == "sbert":
        title_features = _build_sbert_embeddings(
            titles=titles,
            cache_dir=data_root / "feature_cache",
            model_name=sbert_model_name,
        )
    else:
        raise ValueError(f"Unsupported text_feature_mode: {text_feature_mode}")

    genre_features = np.zeros((len(item_vals), genre_dim), dtype=np.float32)
    for idx, toks in enumerate(cat_tokens):
        genre_features[idx] = _hashed_bow(toks, genre_dim)

    # Amazon 5-core has no reliable user profile table; use a neutral feature.
    user_features = np.zeros((len(user_vals), 1), dtype=np.float32)

    return RealData(
        dataset_name="amazon_video_5core",
        num_users=len(user_vals),
        num_items=len(item_vals),
        interactions=interactions,
        user_features=user_features,
        title_features=title_features,
        genre_features=genre_features,
    )


def _iter_image_feature_records(path: Path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rb") as f:
            while True:
                asin_bytes = f.read(10)
                if not asin_bytes or len(asin_bytes) < 10:
                    break
                vec_bytes = f.read(4096 * 4)
                if len(vec_bytes) < 4096 * 4:
                    break
                vec = np.frombuffer(vec_bytes, dtype=np.float32, count=4096)
                asin = asin_bytes.decode("utf-8", errors="ignore").strip()
                yield asin, vec
    else:
        with open(path, "rb") as f:
            while True:
                asin_bytes = f.read(10)
                if not asin_bytes or len(asin_bytes) < 10:
                    break
                vec = np.fromfile(f, dtype=np.float32, count=4096)
                if vec.shape[0] < 4096:
                    break
                asin = asin_bytes.decode("utf-8", errors="ignore").strip()
                yield asin, vec


def load_amazon_clothing_5core(
    data_root: Path,
    text_dim: int = 64,
    image_dim: int = 64,
    seed: int = 42,
    text_feature_mode: str = "tfidf",
    sbert_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    use_image_features: bool = False,
) -> RealData:
    review_path, meta_path, image_path = ensure_amazon_clothing_5core(
        data_root=data_root,
        use_image_features=use_image_features,
    )

    reviews: list[dict[str, int | str]] = []
    with gzip.open(review_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            obj = _parse_json_like_line(line)
            if not obj:
                continue
            if float(obj.get("overall", 0.0)) < 4.0:
                continue
            user = str(obj.get("reviewerID", "")).strip()
            asin = str(obj.get("asin", "")).strip()
            ts = int(obj.get("unixReviewTime", 0))
            if not user or not asin or ts <= 0:
                continue
            reviews.append({"user_raw": user, "item_raw": asin, "timestamp": ts})
    inter_raw = pd.DataFrame(reviews)
    if inter_raw.empty:
        raise RuntimeError("Amazon Clothing reviews parsing yielded empty interactions.")

    meta_map: dict[str, dict] = {}
    with gzip.open(meta_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            obj = _parse_json_like_line(line)
            if not obj:
                continue
            asin = str(obj.get("asin", "")).strip()
            if asin:
                meta_map[asin] = obj

    # Keep only items with both reviews and metadata.
    inter_raw = inter_raw[inter_raw["item_raw"].isin(meta_map.keys())].copy()
    if inter_raw.empty:
        raise RuntimeError("No overlap between Amazon Clothing reviews and metadata.")

    item_candidates = set(inter_raw["item_raw"].unique().tolist())
    image_asins: set[str] = set()
    if image_path is not None:
        for asin, _ in _iter_image_feature_records(image_path):
            if asin in item_candidates:
                image_asins.add(asin)
        inter_raw = inter_raw[inter_raw["item_raw"].isin(image_asins)].copy()
        if inter_raw.empty:
            raise RuntimeError("No overlap between interactions and image features.")

    user_vals = sorted(inter_raw["user_raw"].unique().tolist())
    item_vals = sorted(inter_raw["item_raw"].unique().tolist())
    u_map = {uid: i for i, uid in enumerate(user_vals)}
    i_map = {iid: i for i, iid in enumerate(item_vals)}

    inter_raw["user_id"] = inter_raw["user_raw"].map(u_map)
    inter_raw["item_id"] = inter_raw["item_raw"].map(i_map)
    interactions = inter_raw[["user_id", "item_id", "timestamp"]].sort_values("timestamp").reset_index(drop=True)

    item_meta_sorted = [meta_map[item_raw] for item_raw in item_vals]
    texts: list[str] = []
    side_tokens: list[list[str]] = []
    for m in item_meta_sorted:
        title = str(m.get("title", "")).strip()
        brand = str(m.get("brand", "")).strip()
        cats = m.get("categories", [])
        cat_tokens: list[str] = []
        if isinstance(cats, list):
            for c in cats:
                if isinstance(c, list):
                    for x in c:
                        if x:
                            cat_tokens.append(str(x))
                elif c:
                    cat_tokens.append(str(c))
        desc = m.get("description", "")
        if isinstance(desc, list):
            desc_text = " ".join(str(x) for x in desc)
        else:
            desc_text = str(desc)
        text = " ".join([title, brand, " ".join(cat_tokens), desc_text]).strip()
        texts.append(text if text else "unknown item")
        meta_tokens = []
        if brand:
            meta_tokens.extend(_tokenize_title(brand))
        meta_tokens.extend(_tokenize_title(" ".join(cat_tokens)))
        side_tokens.append(meta_tokens)

    if text_feature_mode == "tfidf":
        title_features = _build_hashed_tfidf(texts, text_dim)
    elif text_feature_mode == "sbert":
        title_features = _build_sbert_embeddings(
            titles=texts,
            cache_dir=data_root / "feature_cache",
            model_name=sbert_model_name,
        )
    else:
        raise ValueError(f"Unsupported text_feature_mode: {text_feature_mode}")

    image_features = np.zeros((len(item_vals), image_dim), dtype=np.float32)
    if image_path is not None:
        rng = np.random.default_rng(seed)
        proj = rng.normal(0, 0.05, size=(4096, image_dim)).astype(np.float32)
        index_map = {asin: idx for idx, asin in enumerate(item_vals)}
        for asin, vec in _iter_image_feature_records(image_path):
            idx = index_map.get(asin)
            if idx is None:
                continue
            reduced = vec @ proj
            norm = np.linalg.norm(reduced) + 1e-8
            image_features[idx] = (reduced / norm).astype(np.float32)
    else:
        # Fallback: use hashed metadata-side features when raw image embeddings are unavailable.
        for idx, toks in enumerate(side_tokens):
            image_features[idx] = _hashed_bow(toks, image_dim)

    user_features = np.zeros((len(user_vals), 1), dtype=np.float32)
    return RealData(
        dataset_name="amazon_clothing_5core",
        num_users=len(user_vals),
        num_items=len(item_vals),
        interactions=interactions,
        user_features=user_features,
        title_features=title_features,
        genre_features=image_features,
    )


def load_real_data(
    dataset: str,
    data_root: Path,
    seed: int,
    text_feature_mode: str,
    sbert_model_name: str,
    use_image_features: bool = False,
) -> RealData:
    if dataset == "ml100k":
        return load_movielens_100k(
            data_root=data_root,
            seed=seed,
            text_feature_mode=text_feature_mode,
            sbert_model_name=sbert_model_name,
        )
    if dataset == "amazon_video_5core":
        return load_amazon_video_5core(
            data_root=data_root,
            text_feature_mode=text_feature_mode,
            sbert_model_name=sbert_model_name,
        )
    if dataset == "amazon_clothing_5core":
        return load_amazon_clothing_5core(
            data_root=data_root,
            seed=seed,
            text_feature_mode=text_feature_mode,
            sbert_model_name=sbert_model_name,
            use_image_features=use_image_features,
        )
    raise ValueError(f"Unsupported dataset: {dataset}")


def split_interactions(
    interactions: pd.DataFrame,
    num_users: int,
    num_items: int,
    split_type: str,
    seed: int,
    cold_ratio: float = 0.2,
    warm_split_mode: str = "user_last",
    warm_test_ratio: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    df = interactions.copy()
    df = df.sort_values("timestamp")

    if split_type == "warm":
        if warm_split_mode == "user_last":
            train_parts = []
            test_parts = []
            for _, g in df.groupby("user_id"):
                if len(g) < 2:
                    continue
                train_parts.append(g.iloc[:-1])
                test_parts.append(g.iloc[-1:])
            return (
                pd.concat(train_parts, ignore_index=True),
                pd.concat(test_parts, ignore_index=True),
            )

        if warm_split_mode == "global_time":
            cutoff = np.quantile(df["timestamp"].to_numpy(), 1.0 - warm_test_ratio)
            train_df = df[df["timestamp"] < cutoff].copy()
            test_df = df[df["timestamp"] >= cutoff].copy()
            # Keep warm setting: test users/items must exist in training.
            train_users = set(train_df["user_id"].astype(int).tolist())
            train_items = set(train_df["item_id"].astype(int).tolist())
            test_df = test_df[
                test_df["user_id"].isin(train_users) & test_df["item_id"].isin(train_items)
            ].copy()
            return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

        raise ValueError(f"Unsupported warm_split_mode: {warm_split_mode}")

    if split_type == "user_cold":
        users = np.arange(num_users)
        cold_users = set(rng.choice(users, size=max(1, int(num_users * cold_ratio)), replace=False).tolist())
        test_df = df[df["user_id"].isin(cold_users)].copy()
        train_df = df[~df["user_id"].isin(cold_users)].copy()
        return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

    if split_type == "item_cold":
        items = np.arange(num_items)
        cold_items = set(rng.choice(items, size=max(1, int(num_items * cold_ratio)), replace=False).tolist())
        test_df = df[df["item_id"].isin(cold_items)].copy()
        train_df = df[~df["item_id"].isin(cold_items)].copy()
        return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

    raise ValueError(f"Unsupported split type: {split_type}")


def build_user_pos(df: pd.DataFrame) -> dict[int, set[int]]:
    d: dict[int, set[int]] = {}
    for uid, g in df.groupby("user_id"):
        d[int(uid)] = set(g["item_id"].astype(int).tolist())
    return d


def recall_at_k(ranked: list[int], pos: set[int], k: int) -> float:
    if not pos:
        return 0.0
    return sum(1 for x in ranked[:k] if x in pos) / float(len(pos))


def ndcg_at_k(ranked: list[int], pos: set[int], k: int) -> float:
    top = ranked[:k]
    dcg = 0.0
    for i, it in enumerate(top):
        if it in pos:
            dcg += 1.0 / math.log2(i + 2)
    ideal = min(k, len(pos))
    if ideal == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal))
    return dcg / idcg


class MFModel(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        user_feat_dim: int,
        title_dim: int,
        genre_dim: int,
        emb_dim: int = 64,
        use_id: bool = True,
        use_title: bool = True,
        use_genre: bool = True,
        use_gating: bool = False,
        use_user_features: bool = True,
    ) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.user_text_emb = nn.Embedding(num_users, emb_dim)
        self.user_genre_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        self.use_title = use_title
        self.use_genre = use_genre
        self.use_id = use_id
        self.use_gating = use_gating
        self.use_user_features = use_user_features
        self.title_proj = nn.Linear(title_dim, emb_dim)
        self.genre_proj = nn.Linear(genre_dim, emb_dim)
        self.user_side_proj = nn.Linear(user_feat_dim, emb_dim)
        self.gate_mlp = nn.Sequential(
            nn.Linear(user_feat_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, 3),
        )
        self.item_bias = nn.Embedding(num_items, 1)

    def score(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        user_vecs: torch.Tensor,
        title_vecs: torch.Tensor,
        genre_vecs: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_user_features:
            u_side = self.user_side_proj(user_vecs)
        else:
            u_side = torch.zeros(
                (user_ids.shape[0], self.user_emb.embedding_dim),
                dtype=torch.float32,
                device=user_ids.device,
            )
        channel_scores: list[torch.Tensor] = []
        if self.use_id:
            u_id = self.user_emb(user_ids) + u_side
            i_id = self.item_emb(item_ids)
            channel_scores.append((u_id * i_id).sum(dim=-1))

        if self.use_title:
            u_t = self.user_text_emb(user_ids) + u_side
            i_t = self.title_proj(title_vecs)
            channel_scores.append((u_t * i_t).sum(dim=-1))
        if self.use_genre:
            u_g = self.user_genre_emb(user_ids) + u_side
            i_g = self.genre_proj(genre_vecs)
            channel_scores.append((u_g * i_g).sum(dim=-1))

        if len(channel_scores) == 0:
            s = torch.zeros_like(user_ids, dtype=torch.float32)
        elif self.use_gating and self.use_user_features and len(channel_scores) > 1:
            gates = F.softmax(self.gate_mlp(user_vecs), dim=-1)
            active_gates = gates[:, : len(channel_scores)]
            stacked = torch.stack(channel_scores, dim=-1)
            s = (stacked * active_gates).sum(dim=-1)
        else:
            s = torch.stack(channel_scores, dim=-1).sum(dim=-1)

        s = s + self.item_bias(item_ids).squeeze(-1)
        return s


class LightGCN(nn.Module):
    def __init__(self, num_users: int, num_items: int, emb_dim: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.n_layers = n_layers
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)

    def propagate(self, norm_adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        all_emb = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        out = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(norm_adj, all_emb)
            out.append(all_emb)
        final = torch.stack(out, dim=0).mean(dim=0)
        return final[: self.num_users], final[self.num_users :]

    def score(self, users: torch.Tensor, items: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        u_final, i_final = self.propagate(norm_adj)
        return (u_final[users] * i_final[items]).sum(dim=-1)


def build_norm_adj(num_users: int, num_items: int, train_df: pd.DataFrame) -> torch.Tensor:
    rows = []
    cols = []
    for row in train_df.itertuples(index=False):
        u = int(row.user_id)
        i = int(row.item_id) + num_users
        rows.extend([u, i])
        cols.extend([i, u])
    idx = torch.tensor([rows, cols], dtype=torch.long)
    vals = torch.ones(len(rows), dtype=torch.float32)
    size = num_users + num_items
    adj = torch.sparse_coo_tensor(idx, vals, (size, size)).coalesce()
    deg = torch.sparse.sum(adj, dim=1).to_dense() + 1e-8
    d_inv_sqrt = torch.pow(deg, -0.5)
    r, c = adj.indices()[0], adj.indices()[1]
    new_vals = d_inv_sqrt[r] * adj.values() * d_inv_sqrt[c]
    return torch.sparse_coo_tensor(adj.indices(), new_vals, adj.shape).coalesce()


def sample_negative(
    user_pos: dict[int, set[int]],
    user_id: int,
    num_items: int,
    rng: np.random.Generator,
    strategy: str = "random",
    popular_items: np.ndarray | None = None,
) -> int:
    seen = user_pos.get(user_id, set())
    use_hard = strategy == "hard" or (strategy == "mixed" and float(rng.random()) < 0.5)
    if use_hard and popular_items is not None and len(popular_items) > 0:
        hard_pool = popular_items[: min(200, len(popular_items))]
        for _ in range(50):
            j = int(hard_pool[int(rng.integers(0, len(hard_pool)))])
            if j not in seen:
                return j
    while True:
        j = int(rng.integers(0, num_items))
        if j not in seen:
            return j


def _should_early_stop(
    epoch_losses: list[float],
    min_epochs: int,
    patience: int,
    min_delta: float,
) -> bool:
    if patience <= 0 or len(epoch_losses) < max(min_epochs, patience + 1):
        return False
    best_before_window = min(epoch_losses[: -patience])
    recent_best = min(epoch_losses[-patience:])
    return recent_best > (best_before_window - min_delta)


def train_mf_like(
    model: MFModel,
    train_df: pd.DataFrame,
    user_features: np.ndarray,
    title_features: np.ndarray,
    genre_features: np.ndarray,
    num_items: int,
    mode: str,
    epochs: int,
    lr: float,
    seed: int,
    device: torch.device,
    max_train_samples: int,
    max_train_steps: int,
    log_interval: int,
    neg_sampling: str,
    popular_items: np.ndarray | None,
    weight_decay: float,
    grad_clip: float,
    early_stop_patience: int,
    early_stop_min_delta: float,
    early_stop_min_epochs: int,
) -> float:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    user_pos = build_user_pos(train_df)
    rng = np.random.default_rng(seed)
    rows = train_df[["user_id", "item_id"]].to_numpy(dtype=np.int64)
    if len(rows) > max_train_samples:
        sel = rng.choice(len(rows), size=max_train_samples, replace=False)
        rows = rows[sel]

    model.train()
    t0 = time.perf_counter()
    step = 0
    epoch_losses: list[float] = []
    for epoch in range(epochs):
        rng.shuffle(rows)
        losses_epoch: list[float] = []
        for u, i in rows:
            if step >= max_train_steps:
                return time.perf_counter() - t0
            j = sample_negative(
                user_pos,
                int(u),
                num_items,
                rng,
                strategy=neg_sampling,
                popular_items=popular_items,
            )
            users = torch.tensor([u, u], dtype=torch.long, device=device)
            items = torch.tensor([i, j], dtype=torch.long, device=device)
            labels = torch.tensor([1.0, 0.0], dtype=torch.float32, device=device)
            uvec = torch.tensor(user_features[[u, u]], dtype=torch.float32, device=device)
            tvec = torch.tensor(title_features[[i, j]], dtype=torch.float32, device=device)
            gvec = torch.tensor(genre_features[[i, j]], dtype=torch.float32, device=device)
            scores = model.score(users, items, uvec, tvec, gvec)
            loss = F.binary_cross_entropy_with_logits(scores, labels)
            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            step += 1
            losses_epoch.append(float(loss.item()))
            if step % log_interval == 0:
                print(f"[Train][MF-like] step={step} loss={loss.item():.4f}")
        if losses_epoch:
            epoch_loss = float(np.mean(losses_epoch))
            epoch_losses.append(epoch_loss)
            print(f"[Train][MF-like] epoch={epoch + 1} mean_loss={epoch_loss:.4f}")
            if _should_early_stop(
                epoch_losses=epoch_losses,
                min_epochs=early_stop_min_epochs,
                patience=early_stop_patience,
                min_delta=early_stop_min_delta,
            ):
                print(f"[Train][MF-like] early stop at epoch={epoch + 1}")
                break
    return time.perf_counter() - t0


def train_bpr_mf(
    model: MFModel,
    train_df: pd.DataFrame,
    user_features: np.ndarray,
    title_features: np.ndarray,
    genre_features: np.ndarray,
    num_items: int,
    epochs: int,
    lr: float,
    seed: int,
    device: torch.device,
    max_train_samples: int,
    max_train_steps: int,
    log_interval: int,
    neg_sampling: str,
    popular_items: np.ndarray | None,
    weight_decay: float,
    grad_clip: float,
    early_stop_patience: int,
    early_stop_min_delta: float,
    early_stop_min_epochs: int,
) -> float:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    user_pos = build_user_pos(train_df)
    rng = np.random.default_rng(seed)
    rows = train_df[["user_id", "item_id"]].to_numpy(dtype=np.int64)
    if len(rows) > max_train_samples:
        sel = rng.choice(len(rows), size=max_train_samples, replace=False)
        rows = rows[sel]

    model.train()
    t0 = time.perf_counter()
    step = 0
    epoch_losses: list[float] = []
    for epoch in range(epochs):
        rng.shuffle(rows)
        losses_epoch: list[float] = []
        for u, i in rows:
            if step >= max_train_steps:
                return time.perf_counter() - t0
            j = sample_negative(
                user_pos,
                int(u),
                num_items,
                rng,
                strategy=neg_sampling,
                popular_items=popular_items,
            )
            u_t = torch.tensor([u], dtype=torch.long, device=device)
            i_t = torch.tensor([i], dtype=torch.long, device=device)
            j_t = torch.tensor([j], dtype=torch.long, device=device)
            uv = torch.tensor(user_features[[u]], dtype=torch.float32, device=device)

            ti = torch.tensor(title_features[[i]], dtype=torch.float32, device=device)
            gi = torch.tensor(genre_features[[i]], dtype=torch.float32, device=device)
            tj = torch.tensor(title_features[[j]], dtype=torch.float32, device=device)
            gj = torch.tensor(genre_features[[j]], dtype=torch.float32, device=device)

            s_pos = model.score(u_t, i_t, uv, ti, gi)
            s_neg = model.score(u_t, j_t, uv, tj, gj)
            loss = -torch.log(torch.sigmoid(s_pos - s_neg) + 1e-8).mean()
            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            step += 1
            losses_epoch.append(float(loss.item()))
            if step % log_interval == 0:
                print(f"[Train][BPR] step={step} loss={loss.item():.4f}")
        if losses_epoch:
            epoch_loss = float(np.mean(losses_epoch))
            epoch_losses.append(epoch_loss)
            print(f"[Train][BPR] epoch={epoch + 1} mean_loss={epoch_loss:.4f}")
            if _should_early_stop(
                epoch_losses=epoch_losses,
                min_epochs=early_stop_min_epochs,
                patience=early_stop_patience,
                min_delta=early_stop_min_delta,
            ):
                print(f"[Train][BPR] early stop at epoch={epoch + 1}")
                break
    return time.perf_counter() - t0


def train_lightgcn(
    model: LightGCN,
    norm_adj: torch.Tensor,
    train_df: pd.DataFrame,
    num_items: int,
    epochs: int,
    lr: float,
    seed: int,
    device: torch.device,
    max_train_samples: int,
    max_train_steps: int,
    batch_size: int,
    log_interval: int,
    neg_sampling: str,
    popular_items: np.ndarray | None,
    weight_decay: float,
    grad_clip: float,
    early_stop_patience: int,
    early_stop_min_delta: float,
    early_stop_min_epochs: int,
) -> float:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    user_pos = build_user_pos(train_df)
    rng = np.random.default_rng(seed)
    rows = train_df[["user_id", "item_id"]].to_numpy(dtype=np.int64)
    if len(rows) > max_train_samples:
        sel = rng.choice(len(rows), size=max_train_samples, replace=False)
        rows = rows[sel]

    model.train()
    t0 = time.perf_counter()
    step = 0
    epoch_losses: list[float] = []
    for epoch in range(epochs):
        rng.shuffle(rows)
        losses_epoch: list[float] = []
        for start in range(0, len(rows), batch_size):
            if step >= max_train_steps:
                return time.perf_counter() - t0
            batch = rows[start : start + batch_size]
            if len(batch) == 0:
                continue
            users = batch[:, 0].astype(np.int64)
            pos_items = batch[:, 1].astype(np.int64)
            neg_items = np.array(
                [
                    sample_negative(
                        user_pos,
                        int(u),
                        num_items,
                        rng,
                        strategy=neg_sampling,
                        popular_items=popular_items,
                    )
                    for u in users
                ],
                dtype=np.int64,
            )
            u_t = torch.tensor(users, dtype=torch.long, device=device)
            i_t = torch.tensor(pos_items, dtype=torch.long, device=device)
            j_t = torch.tensor(neg_items, dtype=torch.long, device=device)

            s_pos = model.score(u_t, i_t, norm_adj)
            s_neg = model.score(u_t, j_t, norm_adj)
            loss = -torch.log(torch.sigmoid(s_pos - s_neg) + 1e-8).mean()
            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            step += 1
            losses_epoch.append(float(loss.item()))
            if step % log_interval == 0:
                print(f"[Train][LightGCN] step={step} loss={loss.item():.4f}")
        if losses_epoch:
            epoch_loss = float(np.mean(losses_epoch))
            epoch_losses.append(epoch_loss)
            print(f"[Train][LightGCN] epoch={epoch + 1} mean_loss={epoch_loss:.4f}")
            if _should_early_stop(
                epoch_losses=epoch_losses,
                min_epochs=early_stop_min_epochs,
                patience=early_stop_patience,
                min_delta=early_stop_min_delta,
            ):
                print(f"[Train][LightGCN] early stop at epoch={epoch + 1}")
                break
    return time.perf_counter() - t0


@torch.no_grad()
def evaluate_model(
    model_name: str,
    model_obj,
    test_user_pos: dict[int, set[int]],
    train_user_pos: dict[int, set[int]],
    user_features: np.ndarray,
    title_features: np.ndarray,
    genre_features: np.ndarray,
    item_popularity: np.ndarray,
    k: int,
    device: torch.device,
    norm_adj: torch.Tensor | None = None,
    max_eval_users: int = 300,
    candidate_size: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    recalls = []
    ndcgs = []
    user_group_scores: dict[str, list[float]] = {"low": [], "mid": [], "high": []}
    item_pop_hits: dict[str, list[int]] = {"tail": [], "mid": [], "head": []}

    train_counts = np.array([len(train_user_pos.get(u, set())) for u in range(max(test_user_pos.keys()) + 1)], dtype=np.int32)
    q1 = np.quantile(train_counts, 0.33) if len(train_counts) > 0 else 0.0
    q2 = np.quantile(train_counts, 0.66) if len(train_counts) > 0 else 0.0

    pop_q1 = np.quantile(item_popularity, 0.33)
    pop_q2 = np.quantile(item_popularity, 0.66)

    all_items = np.arange(len(item_popularity), dtype=np.int64)
    rng = np.random.default_rng(seed)
    user_ids = list(test_user_pos.keys())
    if max_eval_users > 0 and len(user_ids) > max_eval_users:
        user_ids = rng.choice(np.array(user_ids, dtype=np.int64), size=max_eval_users, replace=False).tolist()
    infer_latencies = []
    u_cache = None
    i_cache = None
    if model_name == "lightgcn":
        assert norm_adj is not None
        u_cache, i_cache = model_obj.propagate(norm_adj)

    for u in user_ids:
        pos = test_user_pos[u]
        seen = train_user_pos.get(u, set())
        available = np.array([i for i in all_items if i not in seen], dtype=np.int64)
        if candidate_size > 0 and len(available) > candidate_size:
            candidates = rng.choice(available, size=candidate_size, replace=False)
            candidates = np.unique(np.concatenate([candidates, np.array(list(pos), dtype=np.int64)]))
        else:
            candidates = available
        if len(candidates) == 0:
            continue

        t_start = time.perf_counter()
        if model_name == "popularity":
            scores = item_popularity[candidates]
        elif model_name == "lightgcn":
            u_vec = u_cache[int(u)].unsqueeze(0)
            c_vec = i_cache[torch.tensor(candidates, dtype=torch.long, device=device)]
            scores = torch.matmul(c_vec, u_vec.squeeze(0)).cpu().numpy()
        else:
            uu = torch.full((len(candidates),), int(u), dtype=torch.long, device=device)
            ii = torch.tensor(candidates, dtype=torch.long, device=device)
            uv = torch.tensor(
                np.repeat(user_features[[int(u)]], len(candidates), axis=0),
                dtype=torch.float32,
                device=device,
            )
            tv = torch.tensor(title_features[candidates], dtype=torch.float32, device=device)
            gv = torch.tensor(genre_features[candidates], dtype=torch.float32, device=device)
            scores = model_obj.score(uu, ii, uv, tv, gv).cpu().numpy()
        infer_latencies.append((time.perf_counter() - t_start) * 1000.0)

        ranked = candidates[np.argsort(-scores)].tolist()
        r = recall_at_k(ranked, pos, k)
        n = ndcg_at_k(ranked, pos, k)
        recalls.append(r)
        ndcgs.append(n)

        cnt = len(seen)
        if cnt <= q1:
            user_group_scores["low"].append(n)
        elif cnt <= q2:
            user_group_scores["mid"].append(n)
        else:
            user_group_scores["high"].append(n)

        topk = set(ranked[:k])
        for it in pos:
            pop = item_popularity[it]
            hit = 1 if it in topk else 0
            if pop <= pop_q1:
                item_pop_hits["tail"].append(hit)
            elif pop <= pop_q2:
                item_pop_hits["mid"].append(hit)
            else:
                item_pop_hits["head"].append(hit)

    out = {
        "Recall@K": float(np.mean(recalls) if recalls else 0.0),
        "NDCG@K": float(np.mean(ndcgs) if ndcgs else 0.0),
        "users_eval": float(len(recalls)),
        "infer_latency_ms_p50": float(np.percentile(infer_latencies, 50) if infer_latencies else 0.0),
        "infer_latency_ms_p95": float(np.percentile(infer_latencies, 95) if infer_latencies else 0.0),
        "ndcg_user_low": float(np.mean(user_group_scores["low"]) if user_group_scores["low"] else 0.0),
        "ndcg_user_mid": float(np.mean(user_group_scores["mid"]) if user_group_scores["mid"] else 0.0),
        "ndcg_user_high": float(np.mean(user_group_scores["high"]) if user_group_scores["high"] else 0.0),
        "hit_item_tail": float(np.mean(item_pop_hits["tail"]) if item_pop_hits["tail"] else 0.0),
        "hit_item_mid": float(np.mean(item_pop_hits["mid"]) if item_pop_hits["mid"] else 0.0),
        "hit_item_head": float(np.mean(item_pop_hits["head"]) if item_pop_hits["head"] else 0.0),
    }
    return out


def params_million(model: nn.Module | None) -> float:
    if model is None:
        return 0.0
    return float(sum(p.numel() for p in model.parameters()) / 1_000_000.0)


def ci95(std: float, n: int) -> float:
    if n <= 1:
        return 0.0
    return 1.96 * (std / math.sqrt(n))


def run_once(
    real_data: RealData,
    split_type: str,
    model_name: str,
    seed: int,
    emb_dim: int,
    epochs: int,
    lr: float,
    k: int,
    device: torch.device,
    max_train_samples: int,
    max_train_steps: int,
    max_eval_users: int,
    eval_candidate_size: int,
    train_batch_size: int,
    log_interval: int,
    warm_split_mode: str,
    warm_test_ratio: float,
    neg_sampling: str,
    weight_decay: float,
    grad_clip: float,
    early_stop_patience: int,
    early_stop_min_delta: float,
    early_stop_min_epochs: int,
    use_user_features: bool,
    use_gating: bool,
) -> dict[str, float | str | int]:
    train_df, test_df = split_interactions(
        interactions=real_data.interactions,
        num_users=real_data.num_users,
        num_items=real_data.num_items,
        split_type=split_type,
        seed=seed,
        warm_split_mode=warm_split_mode,
        warm_test_ratio=warm_test_ratio,
    )
    train_user_pos = build_user_pos(train_df)
    test_user_pos = build_user_pos(test_df)
    item_pop = np.zeros(real_data.num_items, dtype=np.float32)
    for _, g in train_df.groupby("item_id"):
        item_pop[int(g.iloc[0]["item_id"])] = float(len(g))
    popular_items = np.argsort(-item_pop).astype(np.int64)

    train_time = 0.0
    model = None
    norm_adj = None

    if model_name == "popularity":
        pass
    elif model_name == "mf":
        model = MFModel(
            num_users=real_data.num_users,
            num_items=real_data.num_items,
            user_feat_dim=real_data.user_features.shape[1],
            title_dim=real_data.title_features.shape[1],
            genre_dim=real_data.genre_features.shape[1],
            emb_dim=emb_dim,
            use_title=False,
            use_genre=False,
            use_user_features=use_user_features,
        ).to(device)
        train_time = train_mf_like(
            model=model,
            train_df=train_df,
            user_features=real_data.user_features,
            title_features=real_data.title_features,
            genre_features=real_data.genre_features,
            num_items=real_data.num_items,
            mode="mf",
            epochs=epochs,
            lr=lr,
            seed=seed,
            device=device,
            max_train_samples=max_train_samples,
            max_train_steps=max_train_steps,
            log_interval=log_interval,
            neg_sampling=neg_sampling,
            popular_items=popular_items,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            early_stop_patience=early_stop_patience,
            early_stop_min_delta=early_stop_min_delta,
            early_stop_min_epochs=early_stop_min_epochs,
        )
    elif model_name == "bpr":
        model = MFModel(
            num_users=real_data.num_users,
            num_items=real_data.num_items,
            user_feat_dim=real_data.user_features.shape[1],
            title_dim=real_data.title_features.shape[1],
            genre_dim=real_data.genre_features.shape[1],
            emb_dim=emb_dim,
            use_title=False,
            use_genre=False,
            use_user_features=use_user_features,
        ).to(device)
        train_time = train_bpr_mf(
            model=model,
            train_df=train_df,
            user_features=real_data.user_features,
            title_features=real_data.title_features,
            genre_features=real_data.genre_features,
            num_items=real_data.num_items,
            epochs=epochs,
            lr=lr,
            seed=seed,
            device=device,
            max_train_samples=max_train_samples,
            max_train_steps=max_train_steps,
            log_interval=log_interval,
            neg_sampling=neg_sampling,
            popular_items=popular_items,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            early_stop_patience=early_stop_patience,
            early_stop_min_delta=early_stop_min_delta,
            early_stop_min_epochs=early_stop_min_epochs,
        )
    elif model_name == "lightgcn":
        model = LightGCN(
            num_users=real_data.num_users,
            num_items=real_data.num_items,
            emb_dim=emb_dim,
            n_layers=2,
        ).to(device)
        norm_adj = build_norm_adj(real_data.num_users, real_data.num_items, train_df).to(device)
        train_time = train_lightgcn(
            model=model,
            norm_adj=norm_adj,
            train_df=train_df,
            num_items=real_data.num_items,
            epochs=epochs,
            lr=lr,
            seed=seed,
            device=device,
            max_train_samples=max_train_samples,
            max_train_steps=max_train_steps,
            batch_size=train_batch_size,
            log_interval=log_interval,
            neg_sampling=neg_sampling,
            popular_items=popular_items,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            early_stop_patience=early_stop_patience,
            early_stop_min_delta=early_stop_min_delta,
            early_stop_min_epochs=early_stop_min_epochs,
        )
    elif model_name == "multimodal":
        model = MFModel(
            num_users=real_data.num_users,
            num_items=real_data.num_items,
            user_feat_dim=real_data.user_features.shape[1],
            title_dim=real_data.title_features.shape[1],
            genre_dim=real_data.genre_features.shape[1],
            emb_dim=emb_dim,
            use_title=True,
            use_genre=True,
            use_gating=use_gating,
            use_user_features=use_user_features,
        ).to(device)
        train_time = train_bpr_mf(
            model=model,
            train_df=train_df,
            user_features=real_data.user_features,
            title_features=real_data.title_features,
            genre_features=real_data.genre_features,
            num_items=real_data.num_items,
            epochs=epochs,
            lr=lr,
            seed=seed,
            device=device,
            max_train_samples=max_train_samples,
            max_train_steps=max_train_steps,
            log_interval=log_interval,
            neg_sampling=neg_sampling,
            popular_items=popular_items,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            early_stop_patience=early_stop_patience,
            early_stop_min_delta=early_stop_min_delta,
            early_stop_min_epochs=early_stop_min_epochs,
        )
    elif model_name == "text_only":
        model = MFModel(
            num_users=real_data.num_users,
            num_items=real_data.num_items,
            user_feat_dim=real_data.user_features.shape[1],
            title_dim=real_data.title_features.shape[1],
            genre_dim=real_data.genre_features.shape[1],
            emb_dim=emb_dim,
            use_id=False,
            use_title=True,
            use_genre=False,
            use_gating=False,
            use_user_features=use_user_features,
        ).to(device)
        train_time = train_bpr_mf(
            model=model,
            train_df=train_df,
            user_features=real_data.user_features,
            title_features=real_data.title_features,
            genre_features=real_data.genre_features,
            num_items=real_data.num_items,
            epochs=epochs,
            lr=lr,
            seed=seed,
            device=device,
            max_train_samples=max_train_samples,
            max_train_steps=max_train_steps,
            log_interval=log_interval,
            neg_sampling=neg_sampling,
            popular_items=popular_items,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            early_stop_patience=early_stop_patience,
            early_stop_min_delta=early_stop_min_delta,
            early_stop_min_epochs=early_stop_min_epochs,
        )
    elif model_name in {"genre_only", "image_only"}:
        model = MFModel(
            num_users=real_data.num_users,
            num_items=real_data.num_items,
            user_feat_dim=real_data.user_features.shape[1],
            title_dim=real_data.title_features.shape[1],
            genre_dim=real_data.genre_features.shape[1],
            emb_dim=emb_dim,
            use_id=False,
            use_title=False,
            use_genre=True,
            use_gating=False,
            use_user_features=use_user_features,
        ).to(device)
        train_time = train_bpr_mf(
            model=model,
            train_df=train_df,
            user_features=real_data.user_features,
            title_features=real_data.title_features,
            genre_features=real_data.genre_features,
            num_items=real_data.num_items,
            epochs=epochs,
            lr=lr,
            seed=seed,
            device=device,
            max_train_samples=max_train_samples,
            max_train_steps=max_train_steps,
            log_interval=log_interval,
            neg_sampling=neg_sampling,
            popular_items=popular_items,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            early_stop_patience=early_stop_patience,
            early_stop_min_delta=early_stop_min_delta,
            early_stop_min_epochs=early_stop_min_epochs,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    metrics = evaluate_model(
        model_name=model_name,
        model_obj=model,
        test_user_pos=test_user_pos,
        train_user_pos=train_user_pos,
        user_features=real_data.user_features,
        title_features=real_data.title_features,
        genre_features=real_data.genre_features,
        item_popularity=item_pop,
        k=k,
        device=device,
        norm_adj=norm_adj,
        max_eval_users=max_eval_users,
        candidate_size=eval_candidate_size,
        seed=seed,
    )
    metrics.update(
        {
            "split_type": split_type,
            "model": model_name,
            "seed": seed,
            "emb_dim": emb_dim,
            "dataset": real_data.dataset_name,
            "train_time_s": float(train_time),
            "params_m": params_million(model),
            "use_user_features": bool(use_user_features),
            "use_gating": bool(use_gating),
        }
    )
    return metrics


def aggregate_results(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["dataset", "split_type", "model", "emb_dim"], as_index=False)
        .agg(
            Recall_atK_mean=("Recall@K", "mean"),
            Recall_atK_std=("Recall@K", "std"),
            NDCG_atK_mean=("NDCG@K", "mean"),
            NDCG_atK_std=("NDCG@K", "std"),
            train_time_s_mean=("train_time_s", "mean"),
            latency_p50_mean=("infer_latency_ms_p50", "mean"),
            latency_p95_mean=("infer_latency_ms_p95", "mean"),
            params_m_mean=("params_m", "mean"),
            ndcg_user_low_mean=("ndcg_user_low", "mean"),
            ndcg_user_mid_mean=("ndcg_user_mid", "mean"),
            ndcg_user_high_mean=("ndcg_user_high", "mean"),
            hit_item_tail_mean=("hit_item_tail", "mean"),
            hit_item_mid_mean=("hit_item_mid", "mean"),
            hit_item_head_mean=("hit_item_head", "mean"),
            runs=("seed", "count"),
        )
        .rename(
            columns={
                "Recall_atK_mean": "Recall@K_mean",
                "Recall_atK_std": "Recall@K_std",
                "NDCG_atK_mean": "NDCG@K_mean",
                "NDCG_atK_std": "NDCG@K_std",
            }
        )
    )
    grouped["Recall@K_std"] = grouped["Recall@K_std"].fillna(0.0)
    grouped["NDCG@K_std"] = grouped["NDCG@K_std"].fillna(0.0)
    grouped["Recall@K_ci95"] = grouped.apply(lambda r: ci95(float(r["Recall@K_std"]), int(r["runs"])), axis=1)
    grouped["NDCG@K_ci95"] = grouped.apply(lambda r: ci95(float(r["NDCG@K_std"]), int(r["runs"])), axis=1)
    return grouped


def _normality_and_pvalue(diffs: np.ndarray) -> tuple[str, float]:
    if len(diffs) < 2:
        return "insufficient", 1.0
    if len(diffs) < 3:
        stat, p_val = wilcoxon(diffs)
        return "wilcoxon", float(p_val)

    _, p_norm = shapiro(diffs)
    if p_norm < 0.05:
        _, p_val = wilcoxon(diffs)
        return "wilcoxon", float(p_val)

    _, p_val = ttest_rel(diffs, np.zeros_like(diffs))
    return "paired_t", float(p_val)


def run_significance_tests(
    raw_df: pd.DataFrame,
    out_dir: Path,
    metric: str = "NDCG@K",
    target_model: str = "multimodal",
) -> pd.DataFrame:
    rows: list[dict[str, float | str | int | bool]] = []
    for split in sorted(raw_df["split_type"].unique().tolist()):
        sub = raw_df[raw_df["split_type"] == split]
        target_rows = (
            sub[sub["model"] == target_model]
            .groupby("seed", as_index=False)[metric]
            .max()
            .rename(columns={metric: "target_metric"})
        )
        baseline_rows = (
            sub[sub["model"] != target_model]
            .groupby("seed", as_index=False)[metric]
            .max()
            .rename(columns={metric: "baseline_metric"})
        )
        paired = pd.merge(target_rows, baseline_rows, on="seed", how="inner")
        if paired.empty:
            rows.append(
                {
                    "split_type": split,
                    "n_pairs": 0,
                    "test_used": "insufficient",
                    "p_value": 1.0,
                    "target_mean": 0.0,
                    "baseline_mean": 0.0,
                    "relative_improvement": 0.0,
                    "absolute_improvement": 0.0,
                    "pass_relative_gt_5pct": False,
                    "pass_absolute_gt_0.005": False,
                    "pass_p_lt_0.05": False,
                    "accepted": False,
                }
            )
            continue

        diffs = (paired["target_metric"] - paired["baseline_metric"]).to_numpy(dtype=np.float64)
        test_used, p_value = _normality_and_pvalue(diffs)
        target_mean = float(paired["target_metric"].mean())
        baseline_mean = float(paired["baseline_metric"].mean())
        abs_imp = target_mean - baseline_mean
        rel_imp = abs_imp / (abs(baseline_mean) + 1e-12)
        pass_rel = rel_imp > 0.05
        pass_abs = abs_imp > 0.005
        pass_p = p_value < 0.05
        accepted = bool(pass_rel and pass_abs and pass_p)
        rows.append(
            {
                "split_type": split,
                "n_pairs": int(len(paired)),
                "test_used": test_used,
                "p_value": float(p_value),
                "target_mean": target_mean,
                "baseline_mean": baseline_mean,
                "relative_improvement": float(rel_imp),
                "absolute_improvement": float(abs_imp),
                "pass_relative_gt_5pct": bool(pass_rel),
                "pass_absolute_gt_0.005": bool(pass_abs),
                "pass_p_lt_0.05": bool(pass_p),
                "accepted": accepted,
            }
        )

    sig_df = pd.DataFrame(rows)
    sig_df.to_csv(out_dir / "significance_tests.csv", index=False)
    return sig_df


def write_acceptance_summary(out_dir: Path, sig_df: pd.DataFrame) -> None:
    lines = [
        "# Acceptance Summary",
        "",
        "Dual threshold for acceptance (primary metric NDCG@10):",
        "- Relative improvement > 5%",
        "- Absolute improvement > 0.005",
        "- Statistical significance p < 0.05",
        "",
        "| split | n_pairs | test | p_value | rel_imp | abs_imp | accepted |",
        "|---|---:|---|---:|---:|---:|---|",
    ]
    for _, r in sig_df.iterrows():
        lines.append(
            f"| {r['split_type']} | {int(r['n_pairs'])} | {r['test_used']} | "
            f"{float(r['p_value']):.4f} | {float(r['relative_improvement']):.4f} | "
            f"{float(r['absolute_improvement']):.4f} | {bool(r['accepted'])} |"
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "- Current paper claim focuses on evaluation protocol correction + text feature enhancement.",
            "- Vision modality on MovieLens is treated as future exploratory extension.",
        ]
    )
    (out_dir / "ACCEPTANCE_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def write_report(summary: pd.DataFrame, out_path: Path, k: int, dataset_name: str) -> None:
    lines = [
        "# Real Data Benchmark Report",
        "",
        f"Dataset: {dataset_name} (real data)",
        f"Metrics: Recall@{k}, NDCG@{k}",
        "",
        "## Summary Table",
        "",
    ]
    header = (
        "| split | model | dim | Recall(mean±ci95) | NDCG(mean±ci95) | "
        "train_s | p50_ms | p95_ms | params(M) |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    lines.append(header)
    lines.append(sep)
    for _, r in summary.iterrows():
        lines.append(
            "| {split} | {model} | {dim} | {rmean:.4f}±{rci:.4f} | {nmean:.4f}±{nci:.4f} | "
            "{ts:.2f} | {p50:.2f} | {p95:.2f} | {pm:.3f} |".format(
                split=r["split_type"],
                model=r["model"],
                dim=int(r["emb_dim"]),
                rmean=float(r["Recall@K_mean"]),
                rci=float(r["Recall@K_ci95"]),
                nmean=float(r["NDCG@K_mean"]),
                nci=float(r["NDCG@K_ci95"]),
                ts=float(r["train_time_s_mean"]),
                p50=float(r["latency_p50_mean"]),
                p95=float(r["latency_p95_mean"]),
                pm=float(r["params_m_mean"]),
            )
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `user_cold`: users not seen in training.",
            "- `item_cold`: items not seen in training.",
            "- Group analysis columns are in `summary_real.csv`.",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def append_trace(trace_path: Path, payload: dict) -> None:
    with trace_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_optimization_journal(out_dir: Path, summary_df: pd.DataFrame, args: argparse.Namespace) -> None:
    lines = [
        "# Optimization Journal",
        "",
        "## Goal",
        "- Build a submission-grade, reproducible real-data benchmark for multimodal recommendation.",
        "",
        "## Applied Optimizations",
        "1. Added anti-hang controls: max training samples/steps and bounded evaluation users/candidates.",
        "2. Improved text features with selectable mode (TF-IDF or Sentence-BERT) for title semantics.",
        "3. Added year signal from movie titles into multimodal side features.",
        "4. Added user profile features (age/gender/occupation) for better cold-start personalization.",
        "5. Upgraded multimodal scoring to user-item modality-aware matching with learned gating.",
        "6. Added mixed hard/random negative sampling and training stabilization (weight decay, grad clipping, early stop).",
        "7. Added structured trace logging and acceptance reports for every run.",
        "",
        "## Reproducibility Config",
        f"- dataset={args.dataset}",
        f"- epochs={args.epochs}, seeds={args.seeds}",
        f"- splits={args.splits}",
        f"- models={args.models}",
        f"- embedding_dims={args.embedding_dims}",
        f"- text_feature_mode={args.text_feature_mode}",
        f"- warm_split_mode={args.warm_split_mode}, warm_test_ratio={args.warm_test_ratio}",
        f"- neg_sampling={args.neg_sampling}",
        f"- use_user_features={args.use_user_features}, use_gating={args.use_gating}",
        f"- use_image_features={args.use_image_features}",
        f"- ablation_mode={args.ablation_mode}",
        f"- weight_decay={args.weight_decay}, grad_clip={args.grad_clip}",
        (
            "- early_stop="
            f"(patience={args.early_stop_patience}, min_delta={args.early_stop_min_delta}, "
            f"min_epochs={args.early_stop_min_epochs})"
        ),
        "",
        "## Aggregated Results Snapshot",
    ]
    header = "| split | model | Recall@K(mean) | NDCG@K(mean) | train_s | p95_ms |"
    sep = "|---|---|---:|---:|---:|---:|"
    lines.extend([header, sep])
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['split_type']} | {r['model']} | {float(r['Recall@K_mean']):.4f} | "
            f"{float(r['NDCG@K_mean']):.4f} | {float(r['train_time_s_mean']):.2f} | "
            f"{float(r['latency_p95_mean']):.3f} |"
        )

    (out_dir / "OPTIMIZATION_JOURNAL.md").write_text("\n".join(lines), encoding="utf-8")


def parse_bool(value: str) -> bool:
    v = value.strip().lower()
    if v in {"1", "true", "t", "yes", "y"}:
        return True
    if v in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid bool value: {value}")


def build_ablation_configs(default_text_mode: str) -> list[dict[str, Any]]:
    return [
        {
            "ablation_id": "base",
            "desc": "No user features, no gating, hard negatives, TF-IDF",
            "use_user_features": False,
            "use_gating": False,
            "neg_sampling": "hard",
            "text_feature_mode": "tfidf",
        },
        {
            "ablation_id": "plus_user_features",
            "desc": "Enable user profile features",
            "use_user_features": True,
            "use_gating": False,
            "neg_sampling": "hard",
            "text_feature_mode": "tfidf",
        },
        {
            "ablation_id": "plus_gating",
            "desc": "Enable multimodal gating",
            "use_user_features": True,
            "use_gating": True,
            "neg_sampling": "hard",
            "text_feature_mode": "tfidf",
        },
        {
            "ablation_id": "plus_mixed_neg",
            "desc": "Use mixed hard/random negatives",
            "use_user_features": True,
            "use_gating": True,
            "neg_sampling": "mixed",
            "text_feature_mode": "tfidf",
        },
        {
            "ablation_id": "plus_sbert",
            "desc": "Switch text encoder to SBERT",
            "use_user_features": True,
            "use_gating": True,
            "neg_sampling": "mixed",
            "text_feature_mode": "sbert",
        },
        {
            "ablation_id": "user_requested_text_mode",
            "desc": "Use requested text mode with improved settings",
            "use_user_features": True,
            "use_gating": True,
            "neg_sampling": "mixed",
            "text_feature_mode": default_text_mode,
        },
    ]


def summarize_ablation(
    ablation_raw: pd.DataFrame,
    out_dir: Path,
    metric: str = "NDCG@K",
) -> None:
    agg = (
        ablation_raw.groupby(["ablation_id", "split_type"], as_index=False)
        .agg(
            metric_mean=(metric, "mean"),
            metric_std=(metric, "std"),
            recall_mean=("Recall@K", "mean"),
            train_time_s=("train_time_s", "mean"),
            latency_p95=("infer_latency_ms_p95", "mean"),
            runs=("seed", "count"),
        )
        .fillna(0.0)
    )
    agg.to_csv(out_dir / "ablation_summary.csv", index=False)

    base = agg[agg["ablation_id"] == "base"][["split_type", "metric_mean"]].rename(
        columns={"metric_mean": "base_metric"}
    )
    merged = agg.merge(base, on="split_type", how="left")
    merged["delta_vs_base"] = merged["metric_mean"] - merged["base_metric"]

    prev_map = {
        "plus_user_features": "base",
        "plus_gating": "plus_user_features",
        "plus_mixed_neg": "plus_gating",
        "plus_sbert": "plus_mixed_neg",
    }
    prev_rows = []
    for _, row in merged.iterrows():
        cur = str(row["ablation_id"])
        split = str(row["split_type"])
        prev_id = prev_map.get(cur, "")
        if not prev_id:
            prev_rows.append(np.nan)
            continue
        prev = merged[(merged["ablation_id"] == prev_id) & (merged["split_type"] == split)]
        if prev.empty:
            prev_rows.append(np.nan)
        else:
            prev_rows.append(float(row["metric_mean"]) - float(prev.iloc[0]["metric_mean"]))
    merged["delta_vs_prev"] = prev_rows
    merged.to_csv(out_dir / "ablation_effects.csv", index=False)

    lines = [
        "# Ablation Report",
        "",
        "Ablation path:",
        "base -> plus_user_features -> plus_gating -> plus_mixed_neg -> plus_sbert",
        "",
        "| ablation_id | split | NDCG@K(mean) | delta_vs_base | delta_vs_prev | Recall@K(mean) | train_s | p95_ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in merged.sort_values(["split_type", "ablation_id"]).iterrows():
        d_base = float(r["delta_vs_base"]) if not pd.isna(r["delta_vs_base"]) else 0.0
        d_prev = float(r["delta_vs_prev"]) if not pd.isna(r["delta_vs_prev"]) else 0.0
        lines.append(
            f"| {r['ablation_id']} | {r['split_type']} | {float(r['metric_mean']):.4f} | "
            f"{d_base:+.4f} | {d_prev:+.4f} | {float(r['recall_mean']):.4f} | "
            f"{float(r['train_time_s']):.2f} | {float(r['latency_p95']):.3f} |"
        )
    (out_dir / "ABLATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="ml100k",
        choices=["ml100k", "amazon_video_5core", "amazon_clothing_5core"],
    )
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="artifacts/real_eval")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--splits", type=str, default="warm,user_cold,item_cold")
    parser.add_argument("--models", type=str, default="popularity,mf,bpr,lightgcn,multimodal")
    parser.add_argument("--embedding-dims", type=str, default="32")
    parser.add_argument("--text-feature-mode", type=str, default="tfidf", choices=["tfidf", "sbert"])
    parser.add_argument(
        "--sbert-model-name",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument("--max-train-samples", type=int, default=20000)
    parser.add_argument("--max-train-steps", type=int, default=3200)
    parser.add_argument("--train-batch-size", type=int, default=512)
    parser.add_argument("--max-eval-users", type=int, default=0)
    parser.add_argument("--eval-candidate-size", type=int, default=0)
    parser.add_argument("--warm-split-mode", type=str, default="global_time", choices=["user_last", "global_time"])
    parser.add_argument("--warm-test-ratio", type=float, default=0.2)
    parser.add_argument("--neg-sampling", type=str, default="mixed", choices=["random", "hard", "mixed"])
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--early-stop-patience", type=int, default=3)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument("--early-stop-min-epochs", type=int, default=3)
    parser.add_argument("--use-user-features", type=parse_bool, default=True)
    parser.add_argument("--use-gating", type=parse_bool, default=True)
    parser.add_argument("--ablation-mode", type=parse_bool, default=False)
    parser.add_argument("--use-image-features", type=parse_bool, default=False)
    parser.add_argument("--log-interval", type=int, default=200)
    parser.add_argument("--run-tag", type=str, default="default")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "OPTIMIZATION_TRACE.jsonl"

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    dims = [int(x.strip()) for x in args.embedding_dims.split(",") if x.strip()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] Device: {device}")
    data_cache: dict[str, RealData] = {}

    def get_data(text_mode: str) -> RealData:
        cache_key = f"{args.dataset}::{text_mode}"
        if cache_key in data_cache:
            return data_cache[cache_key]
        loaded = load_real_data(
            dataset=args.dataset,
            data_root=Path(args.data_root),
            seed=42,
            text_feature_mode=text_mode,
            sbert_model_name=args.sbert_model_name,
            use_image_features=bool(args.use_image_features),
        )
        data_cache[cache_key] = loaded
        print(
            "[Info] Real data loaded: mode={} users={} items={} positives={}".format(
                text_mode, loaded.num_users, loaded.num_items, len(loaded.interactions)
            )
        )
        return loaded

    if args.ablation_mode:
        configs = build_ablation_configs(default_text_mode=args.text_feature_mode)
    else:
        configs = [
            {
                "ablation_id": "single_run",
                "desc": "default run",
                "use_user_features": bool(args.use_user_features),
                "use_gating": bool(args.use_gating),
                "neg_sampling": args.neg_sampling,
                "text_feature_mode": args.text_feature_mode,
            }
        ]

    raw_rows: list[dict[str, float | str | int]] = []
    append_trace(
        trace_path,
        {
            "event": "run_start",
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "run_tag": args.run_tag,
            "args": vars(args),
        },
    )
    for cfg in configs:
        text_mode = str(cfg["text_feature_mode"])
        data = get_data(text_mode)
        cfg_id = str(cfg["ablation_id"])
        cfg_neg = str(cfg["neg_sampling"])
        cfg_use_user_features = bool(cfg["use_user_features"])
        cfg_use_gating = bool(cfg["use_gating"])
        print(
            f"[Config] id={cfg_id} text={text_mode} neg={cfg_neg} "
            f"user_feat={cfg_use_user_features} gating={cfg_use_gating}"
        )
        for split in splits:
            for model in models:
                for dim in dims:
                    if model == "popularity" and dim != dims[0]:
                        continue
                    for seed in seeds:
                        print(
                            f"[Run] cfg={cfg_id} split={split} model={model} dim={dim} seed={seed}"
                        )
                        t_case = time.perf_counter()
                        set_seed(seed)
                        row = run_once(
                            real_data=data,
                            split_type=split,
                            model_name=model,
                            seed=seed,
                            emb_dim=dim,
                            epochs=args.epochs,
                            lr=args.lr,
                            k=args.k,
                            device=device,
                            max_train_samples=args.max_train_samples,
                            max_train_steps=args.max_train_steps,
                            max_eval_users=args.max_eval_users,
                            eval_candidate_size=args.eval_candidate_size,
                            train_batch_size=args.train_batch_size,
                            log_interval=args.log_interval,
                            warm_split_mode=args.warm_split_mode,
                            warm_test_ratio=args.warm_test_ratio,
                            neg_sampling=cfg_neg,
                            weight_decay=args.weight_decay,
                            grad_clip=args.grad_clip,
                            early_stop_patience=args.early_stop_patience,
                            early_stop_min_delta=args.early_stop_min_delta,
                            early_stop_min_epochs=args.early_stop_min_epochs,
                            use_user_features=cfg_use_user_features,
                            use_gating=cfg_use_gating if model == "multimodal" else False,
                        )
                        row["ablation_id"] = cfg_id
                        row["ablation_desc"] = str(cfg["desc"])
                        row["ablation_text_mode"] = text_mode
                        row["ablation_neg_sampling"] = cfg_neg
                        raw_rows.append(row)
                        append_trace(
                            trace_path,
                            {
                                "event": "run_case_done",
                                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "run_tag": args.run_tag,
                                "ablation_id": cfg_id,
                                "split": split,
                                "model": model,
                                "dim": dim,
                                "seed": seed,
                                "elapsed_s": round(time.perf_counter() - t_case, 4),
                                "metrics": {
                                    "Recall@K": row["Recall@K"],
                                    "NDCG@K": row["NDCG@K"],
                                    "train_time_s": row["train_time_s"],
                                    "infer_latency_ms_p95": row["infer_latency_ms_p95"],
                                },
                            },
                        )

    raw_df = pd.DataFrame(raw_rows)
    raw_path = out_dir / "raw_runs_real.csv"
    raw_df.to_csv(raw_path, index=False)

    summary_df = aggregate_results(raw_df).sort_values(["split_type", "NDCG@K_mean"], ascending=[True, False])
    summary_path = out_dir / "summary_real.csv"
    summary_df.to_csv(summary_path, index=False)
    sig_df = run_significance_tests(raw_df, out_dir, metric="NDCG@K", target_model="multimodal")
    if args.ablation_mode:
        ablation_mm = raw_df[raw_df["model"] == "multimodal"].copy()
        summarize_ablation(ablation_mm, out_dir, metric="NDCG@K")

    write_report(summary_df, out_dir / "REAL_EVAL_REPORT.md", args.k, dataset_name=args.dataset)
    write_optimization_journal(out_dir, summary_df, args)
    write_acceptance_summary(out_dir, sig_df)

    with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    append_trace(
        trace_path,
        {
            "event": "run_complete",
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "run_tag": args.run_tag,
            "outputs": {
                "raw": str(raw_path),
                "summary": str(summary_path),
                "report": str(out_dir / "REAL_EVAL_REPORT.md"),
                "significance": str(out_dir / "significance_tests.csv"),
                "acceptance": str(out_dir / "ACCEPTANCE_SUMMARY.md"),
            },
        },
    )

    print(f"[Done] raw={raw_path}")
    print(f"[Done] summary={summary_path}")
    print(f"[Done] report={out_dir / 'REAL_EVAL_REPORT.md'}")
    print(f"[Done] trace={trace_path}")
    print(f"[Done] significance={out_dir / 'significance_tests.csv'}")
    print(f"[Done] acceptance={out_dir / 'ACCEPTANCE_SUMMARY.md'}")


if __name__ == "__main__":
    main()
