from __future__ import annotations

import ast
import asyncio
import os
import pickle
import time
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv


# =========================
# ENV
# =========================
load_dotenv()
TMDB_API_KEY = (os.getenv("TMDB_API_KEY") or "").strip()
USE_TMDB = bool(TMDB_API_KEY)

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG_500 = "https://image.tmdb.org/t/p/w500"
_tmdb_backoff_until: float = 0.0
_tmdb_last_error: Optional[str] = None
_TMDB_BACKOFF_SECONDS = 60.0


def _tmdb_allowed() -> bool:
    return USE_TMDB and time.monotonic() >= _tmdb_backoff_until


def _mark_tmdb_success() -> None:
    global _tmdb_backoff_until, _tmdb_last_error
    _tmdb_backoff_until = 0.0
    _tmdb_last_error = None


def _mark_tmdb_network_failure(err: Exception) -> None:
    global _tmdb_backoff_until, _tmdb_last_error
    _tmdb_backoff_until = time.monotonic() + _TMDB_BACKOFF_SECONDS
    _tmdb_last_error = f"{type(err).__name__}"


# =========================
# FASTAPI APP
# =========================
app = FastAPI(title="Movie Recommender API", version="3.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for local streamlit
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# PICKLE & METADATA GLOBALS
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DF_PATH = os.path.join(BASE_DIR, "df.pkl")
INDICES_PATH = os.path.join(BASE_DIR, "indices.pkl")
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "tfidf_matrix.pkl")
TFIDF_PATH = os.path.join(BASE_DIR, "tfidf.pkl")
META_CSV_PATH = os.path.join(BASE_DIR, "movies_metadata.csv")

df: Optional[pd.DataFrame] = None
indices_obj: Any = None
tfidf_matrix: Any = None
tfidf_obj: Any = None

TITLE_TO_IDX: Optional[Dict[str, int]] = None

meta_df: Optional[pd.DataFrame] = None
ID_TO_META: Dict[int, Dict[str, Any]] = {}
TITLE_TO_META: Dict[str, Dict[str, Any]] = {}
_POSTER_VALID_CACHE: Dict[str, bool] = {}


# =========================
# MODELS
# =========================
class TMDBMovieCard(BaseModel):
    tmdb_id: int
    title: str
    poster_url: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None


class TMDBMovieDetails(BaseModel):
    tmdb_id: int
    title: str
    overview: Optional[str] = None
    release_date: Optional[str] = None
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    genres: List[dict] = []


class TFIDFRecItem(BaseModel):
    title: str
    score: float
    tmdb: Optional[TMDBMovieCard] = None


class SearchBundleResponse(BaseModel):
    query: str
    movie_details: TMDBMovieDetails
    tfidf_recommendations: List[TFIDFRecItem]
    genre_recommendations: List[TMDBMovieCard]


# =========================
# UTILS
# =========================
async def _check_single_poster(client: httpx.AsyncClient, url: str) -> bool:
    cached = _POSTER_VALID_CACHE.get(url)
    if cached is not None:
        return cached
    try:
        r = await client.head(url)
        ok = r.status_code == 200
        if r.status_code in (200, 404, 410):
            _POSTER_VALID_CACHE[url] = ok
        return ok
    except Exception:
        return False


async def _validate_poster_urls(urls: List[Optional[str]]) -> List[Optional[str]]:
    unique_to_check = list({u for u in urls if u and u not in _POSTER_VALID_CACHE})
    if unique_to_check:
        timeout = httpx.Timeout(connect=2.0, read=2.5, write=2.0, pool=2.0)
        limits = httpx.Limits(max_connections=20, max_keepalive_connections=10)
        async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
            await asyncio.gather(
                *(_check_single_poster(client, u) for u in unique_to_check),
                return_exceptions=True,
            )

    return [u if (u and _POSTER_VALID_CACHE.get(u, False)) else None for u in urls]


async def _attach_verified_posters_to_cards(
    cards: List[TMDBMovieCard],
) -> List[TMDBMovieCard]:
    if not cards:
        return cards
    verified = await _validate_poster_urls([c.poster_url for c in cards])
    return [c.model_copy(update={"poster_url": v}) for c, v in zip(cards, verified)]


async def _attach_verified_posters_to_raw_results(data: Dict[str, Any]) -> Dict[str, Any]:
    results = data.get("results") or []
    if not results:
        return data
    raw_urls = [
        m.get("poster_url") or make_img_url(m.get("poster_path"))
        for m in results
    ]
    verified = await _validate_poster_urls(raw_urls)
    updated = []
    for m, v in zip(results, verified):
        item = dict(m)
        item["poster_url"] = v
        if not v:
            item["poster_path"] = None
        updated.append(item)
    return {**data, "results": updated}


async def _attach_verified_poster_to_details(
    details: TMDBMovieDetails,
) -> TMDBMovieDetails:
    verified = await _validate_poster_urls([details.poster_url, details.backdrop_url])
    return details.model_copy(
        update={"poster_url": verified[0], "backdrop_url": verified[1]}
    )


def _norm_title(t: str) -> str:
    return str(t).strip().lower()


def make_img_url(path: Optional[str]) -> Optional[str]:
    if not path or not isinstance(path, str):
        return None
    p = path.strip()
    if not p or p.lower() == "nan":
        return None
    if p.startswith("http"):
        return p
    if not p.startswith("/"):
        p = f"/{p}"
    return f"{TMDB_IMG_500}{p}"


def _safe_parse_genres(raw: Any) -> List[dict]:
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list):
            return [
                {"id": int(g["id"]), "name": str(g["name"])}
                for g in parsed
                if isinstance(g, dict) and "id" in g and "name" in g
            ]
    except Exception:
        pass
    return []


def _safe_parse_backdrop(raw: Any) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, dict):
            return make_img_url(parsed.get("backdrop_path"))
    except Exception:
        pass
    return None


def _meta_to_card(m: Dict[str, Any]) -> TMDBMovieCard:
    return TMDBMovieCard(
        tmdb_id=int(m["tmdb_id"]),
        title=m["title"],
        poster_url=m.get("poster_url"),
        release_date=m.get("release_date") or None,
        vote_average=m.get("vote_average"),
    )


def _meta_to_details(m: Dict[str, Any]) -> TMDBMovieDetails:
    return TMDBMovieDetails(
        tmdb_id=int(m["tmdb_id"]),
        title=m["title"],
        overview=m.get("overview") or None,
        release_date=m.get("release_date") or None,
        poster_url=m.get("poster_url"),
        backdrop_url=m.get("backdrop_url"),
        genres=m.get("genres") or [],
    )


def _load_local_metadata() -> None:
    global meta_df, ID_TO_META, TITLE_TO_META
    if not os.path.exists(META_CSV_PATH):
        meta_df = pd.DataFrame()
        return

    cols = [
        "id",
        "title",
        "overview",
        "genres",
        "poster_path",
        "belongs_to_collection",
        "release_date",
        "vote_average",
        "vote_count",
        "popularity",
    ]
    raw = pd.read_csv(META_CSV_PATH, usecols=cols, low_memory=False)
    raw["tmdb_id"] = pd.to_numeric(raw["id"], errors="coerce")
    raw = raw.dropna(subset=["tmdb_id", "title"]).copy()
    raw["tmdb_id"] = raw["tmdb_id"].astype(int)
    raw["title"] = raw["title"].astype(str).str.strip()
    raw = raw[raw["title"] != ""]
    raw["popularity"] = pd.to_numeric(raw["popularity"], errors="coerce").fillna(0.0)
    raw["vote_average"] = pd.to_numeric(raw["vote_average"], errors="coerce").fillna(0.0)
    raw["vote_count"] = pd.to_numeric(raw["vote_count"], errors="coerce").fillna(0.0)
    raw["release_date"] = raw["release_date"].fillna("").astype(str).str.strip()
    raw["overview"] = raw["overview"].fillna("").astype(str).str.strip()
    raw["poster_url"] = raw["poster_path"].apply(make_img_url)
    raw["backdrop_url"] = raw["belongs_to_collection"].apply(_safe_parse_backdrop)
    raw["genres_list"] = raw["genres"].apply(_safe_parse_genres)
    raw["genre_ids"] = raw["genres_list"].apply(lambda gs: [g["id"] for g in gs])
    raw["title_lower"] = raw["title"].str.lower()

    # Keep highest vote_count/popularity row per tmdb_id
    raw = raw.sort_values(["vote_count", "popularity"], ascending=False)
    raw = raw.drop_duplicates(subset=["tmdb_id"], keep="first").reset_index(drop=True)

    meta_df = raw

    ID_TO_META = {}
    TITLE_TO_META = {}
    for row in raw.to_dict("records"):
        rec = {
            "tmdb_id": int(row["tmdb_id"]),
            "title": row["title"],
            "overview": row["overview"],
            "release_date": row["release_date"],
            "poster_url": row["poster_url"],
            "poster_path": row["poster_path"] if isinstance(row["poster_path"], str) else None,
            "backdrop_url": row["backdrop_url"],
            "genres": row["genres_list"],
            "genre_ids": row["genre_ids"],
            "vote_average": round(float(row["vote_average"]), 1),
            "vote_count": float(row["vote_count"]),
            "popularity": float(row["popularity"]),
        }
        ID_TO_META[rec["tmdb_id"]] = rec
        key = row["title_lower"]
        if key not in TITLE_TO_META:
            TITLE_TO_META[key] = rec


# =========================
# LOCAL FALLBACK HELPERS
# =========================
def local_home_cards(category: str, limit: int = 24) -> List[TMDBMovieCard]:
    if meta_df is None or meta_df.empty:
        return []

    if category in ("trending", "popular"):
        subset = meta_df[meta_df["vote_count"] >= 50]
        if subset.empty:
            subset = meta_df
        subset = subset.sort_values("popularity", ascending=False)
    elif category == "top_rated":
        subset = meta_df[meta_df["vote_count"] >= 500]
        if subset.empty:
            subset = meta_df
        subset = subset.sort_values(["vote_average", "vote_count"], ascending=False)
    elif category in ("upcoming", "now_playing"):
        subset = meta_df[meta_df["release_date"].str.match(r"^\d{4}-\d{2}-\d{2}$")]
        subset = subset[subset["vote_count"] >= 20]
        if subset.empty:
            subset = meta_df
        subset = subset.sort_values(["release_date", "popularity"], ascending=False)
    else:
        raise HTTPException(status_code=400, detail="Invalid category")

    cards: List[TMDBMovieCard] = []
    for row in subset.head(limit).to_dict("records"):
        cards.append(
            TMDBMovieCard(
                tmdb_id=int(row["tmdb_id"]),
                title=row["title"],
                poster_url=row["poster_url"],
                release_date=row["release_date"] or None,
                vote_average=round(float(row["vote_average"]), 1),
            )
        )
    return cards


def local_search_raw(query: str, page: int = 1, page_size: int = 24) -> Dict[str, Any]:
    if meta_df is None or meta_df.empty:
        return {"page": page, "results": [], "total_results": 0}

    q = query.strip().lower()
    mask = meta_df["title_lower"].str.contains(q, regex=False, na=False)
    matches = meta_df[mask].copy()

    if matches.empty:
        return {"page": page, "results": [], "total_results": 0}

    # Rank: exact match > starts with > contains, then popularity
    matches["rank"] = np.where(
        matches["title_lower"] == q,
        0,
        np.where(matches["title_lower"].str.startswith(q, na=False), 1, 2),
    )
    matches = matches.sort_values(["rank", "popularity", "vote_count"], ascending=[True, False, False])

    total = len(matches)
    start = (page - 1) * page_size
    end = start + page_size

    results = []
    for row in matches.iloc[start:end].to_dict("records"):
        poster_path = row["poster_path"] if isinstance(row["poster_path"], str) else None
        results.append(
            {
                "id": int(row["tmdb_id"]),
                "tmdb_id": int(row["tmdb_id"]),
                "title": row["title"],
                "poster_path": poster_path,
                "poster_url": row["poster_url"],
                "release_date": row["release_date"] or "",
                "vote_average": round(float(row["vote_average"]), 1),
                "overview": row["overview"],
            }
        )
    return {"page": page, "results": results, "total_results": total}


def local_genre_cards(tmdb_id: int, limit: int = 18) -> List[TMDBMovieCard]:
    if meta_df is None or meta_df.empty:
        return []
    movie = ID_TO_META.get(int(tmdb_id))
    if not movie or not movie.get("genre_ids"):
        return []

    target_genre = movie["genre_ids"][0]
    subset = meta_df[
        (meta_df["tmdb_id"] != int(tmdb_id))
        & (meta_df["genre_ids"].apply(lambda gs: target_genre in gs))
    ]
    subset = subset.sort_values(["popularity", "vote_average"], ascending=False).head(limit)

    return [
        TMDBMovieCard(
            tmdb_id=int(row["tmdb_id"]),
            title=row["title"],
            poster_url=row["poster_url"],
            release_date=row["release_date"] or None,
            vote_average=round(float(row["vote_average"]), 1),
        )
        for row in subset.to_dict("records")
    ]


# =========================
# TMDB LIVE HELPERS
# =========================
async def tmdb_get(path: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Safe TMDB GET with fast connect timeout and automatic backoff:
    - Network errors / timeouts -> short cooldown + 502
    - TMDB API errors -> 502 with detail
    """
    q = dict(params)
    q["api_key"] = TMDB_API_KEY

    timeout = httpx.Timeout(connect=3.5, read=8.0, write=5.0, pool=5.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.get(f"{TMDB_BASE}{path}", params=q)
    except httpx.RequestError as e:
        _mark_tmdb_network_failure(e)
        raise HTTPException(
            status_code=502,
            detail=f"TMDB request error: {type(e).__name__} | {repr(e)}",
        )

    if r.status_code != 200:
        raise HTTPException(
            status_code=502, detail=f"TMDB error {r.status_code}: {r.text}"
        )

    _mark_tmdb_success()
    return r.json()


async def tmdb_cards_from_results(
    results: List[dict], limit: int = 20
) -> List[TMDBMovieCard]:
    out: List[TMDBMovieCard] = []
    for m in (results or [])[:limit]:
        out.append(
            TMDBMovieCard(
                tmdb_id=int(m["id"]),
                title=m.get("title") or m.get("name") or "",
                poster_url=make_img_url(m.get("poster_path")),
                release_date=m.get("release_date"),
                vote_average=m.get("vote_average"),
            )
        )
    return out


async def tmdb_movie_details(movie_id: int) -> TMDBMovieDetails:
    if _tmdb_allowed():
        try:
            data = await tmdb_get(f"/movie/{movie_id}", {"language": "en-US"})
            return TMDBMovieDetails(
                tmdb_id=int(data["id"]),
                title=data.get("title") or "",
                overview=data.get("overview"),
                release_date=data.get("release_date"),
                poster_url=make_img_url(data.get("poster_path")),
                backdrop_url=make_img_url(data.get("backdrop_path")),
                genres=data.get("genres", []) or [],
            )
        except Exception:
            pass

    rec = ID_TO_META.get(int(movie_id))
    if not rec:
        raise HTTPException(
            status_code=404, detail=f"Movie ID {movie_id} not found in local dataset"
        )
    return await _attach_verified_poster_to_details(_meta_to_details(rec))


async def tmdb_search_movies(query: str, page: int = 1) -> Dict[str, Any]:
    if _tmdb_allowed():
        try:
            return await tmdb_get(
                "/search/movie",
                {
                    "query": query,
                    "include_adult": "false",
                    "language": "en-US",
                    "page": page,
                },
            )
        except Exception:
            pass

    return await _attach_verified_posters_to_raw_results(
        local_search_raw(query=query, page=page)
    )


async def tmdb_search_first(query: str) -> Optional[dict]:
    data = await tmdb_search_movies(query=query, page=1)
    results = data.get("results", [])
    return results[0] if results else None


# =========================
# TF-IDF Helpers
# =========================
def build_title_to_idx_map(indices: Any) -> Dict[str, int]:
    """
    indices.pkl can be:
    - dict(title -> index)
    - pandas Series (index=title, value=index)
    We normalize into TITLE_TO_IDX.
    """
    title_to_idx: Dict[str, int] = {}

    if isinstance(indices, dict):
        for k, v in indices.items():
            title_to_idx[_norm_title(k)] = int(v)
        return title_to_idx

    try:
        for k, v in indices.items():
            title_to_idx[_norm_title(k)] = int(v)
        return title_to_idx
    except Exception:
        raise RuntimeError(
            "indices.pkl must be dict or pandas Series-like (with .items())"
        )


def get_local_idx_by_title(title: str) -> int:
    global TITLE_TO_IDX
    if TITLE_TO_IDX is None:
        raise HTTPException(status_code=500, detail="TF-IDF index map not initialized")
    key = _norm_title(title)
    if key in TITLE_TO_IDX:
        return int(TITLE_TO_IDX[key])
    raise HTTPException(
        status_code=404, detail=f"Title not found in local dataset: '{title}'"
    )


def tfidf_recommend_titles(
    query_title: str, top_n: int = 10
) -> List[Tuple[str, float]]:
    """
    Returns list of (title, score) from local df using cosine similarity on TF-IDF matrix.
    """
    global df, tfidf_matrix
    if df is None or tfidf_matrix is None:
        raise HTTPException(status_code=500, detail="TF-IDF resources not loaded")

    idx = get_local_idx_by_title(query_title)

    qv = tfidf_matrix[idx]
    scores = (tfidf_matrix @ qv.T).toarray().ravel()
    order = np.argsort(-scores)

    out: List[Tuple[str, float]] = []
    seen = {_norm_title(query_title)}
    for i in order:
        if int(i) == int(idx):
            continue
        try:
            title_i = str(df.iloc[int(i)]["title"])
        except Exception:
            continue
        norm_i = _norm_title(title_i)
        if norm_i in seen:
            continue
        seen.add(norm_i)
        out.append((title_i, float(scores[int(i)])))
        if len(out) >= top_n:
            break
    return out


async def attach_tmdb_card_by_title(title: str) -> Optional[TMDBMovieCard]:
    """
    Uses local metadata first (fast & offline-safe), falls back to TMDB search if enabled.
    """
    rec = TITLE_TO_META.get(_norm_title(title))
    if rec:
        return _meta_to_card(rec)

    if _tmdb_allowed():
        try:
            m = await tmdb_search_first(title)
            if m:
                return TMDBMovieCard(
                    tmdb_id=int(m["id"]),
                    title=m.get("title") or title,
                    poster_url=make_img_url(m.get("poster_path")),
                    release_date=m.get("release_date"),
                    vote_average=m.get("vote_average"),
                )
        except Exception:
            pass

    return None


# =========================
# STARTUP: LOAD PICKLES & METADATA
# =========================
@app.on_event("startup")
def load_pickles():
    global df, indices_obj, tfidf_matrix, tfidf_obj, TITLE_TO_IDX

    with open(DF_PATH, "rb") as f:
        df = pickle.load(f)

    with open(INDICES_PATH, "rb") as f:
        indices_obj = pickle.load(f)

    with open(TFIDF_MATRIX_PATH, "rb") as f:
        tfidf_matrix = pickle.load(f)

    with open(TFIDF_PATH, "rb") as f:
        tfidf_obj = pickle.load(f)

    TITLE_TO_IDX = build_title_to_idx_map(indices_obj)

    if df is None or "title" not in df.columns:
        raise RuntimeError("df.pkl must contain a DataFrame with a 'title' column")

    _load_local_metadata()


# =========================
# ROUTES
# =========================
@app.get("/health")
def health():
    in_backoff = USE_TMDB and time.monotonic() < _tmdb_backoff_until
    return {
        "status": "ok",
        "mode": "tmdb" if USE_TMDB else "local",
        "tmdb_reachable": (USE_TMDB and not in_backoff),
        "tmdb_last_error": _tmdb_last_error,
        "movies_loaded": len(ID_TO_META),
    }


# ---------- HOME FEED ----------
@app.get("/home", response_model=List[TMDBMovieCard])
async def home(
    category: str = Query("popular"),
    limit: int = Query(24, ge=1, le=50),
):
    if category not in {"trending", "popular", "top_rated", "upcoming", "now_playing"}:
        raise HTTPException(status_code=400, detail="Invalid category")

    if _tmdb_allowed():
        try:
            if category == "trending":
                data = await tmdb_get("/trending/movie/day", {"language": "en-US"})
                return await tmdb_cards_from_results(data.get("results", []), limit=limit)
            data = await tmdb_get(f"/movie/{category}", {"language": "en-US", "page": 1})
            return await tmdb_cards_from_results(data.get("results", []), limit=limit)
        except Exception:
            pass

    candidates = local_home_cards(category=category, limit=min(limit * 3, 90))
    verified = await _attach_verified_posters_to_cards(candidates)
    with_posters = [c for c in verified if c.poster_url]
    if len(with_posters) >= limit:
        return with_posters[:limit]
    without_posters = [c for c in verified if not c.poster_url]
    return (with_posters + without_posters)[:limit]


# ---------- KEYWORD SEARCH (MULTIPLE RESULTS) ----------
@app.get("/tmdb/search")
async def tmdb_search(
    query: str = Query(..., min_length=1),
    page: int = Query(1, ge=1, le=10),
):
    return await tmdb_search_movies(query=query, page=page)


# ---------- MOVIE DETAILS ----------
@app.get("/movie/id/{tmdb_id}", response_model=TMDBMovieDetails)
async def movie_details_route(tmdb_id: int):
    return await tmdb_movie_details(tmdb_id)


# ---------- GENRE RECOMMENDATIONS ----------
@app.get("/recommend/genre", response_model=List[TMDBMovieCard])
async def recommend_genre(
    tmdb_id: int = Query(...),
    limit: int = Query(18, ge=1, le=50),
):
    if _tmdb_allowed():
        try:
            details = await tmdb_movie_details(tmdb_id)
            if details.genres:
                genre_id = details.genres[0]["id"]
                discover = await tmdb_get(
                    "/discover/movie",
                    {
                        "with_genres": genre_id,
                        "language": "en-US",
                        "sort_by": "popularity.desc",
                        "page": 1,
                    },
                )
                cards = await tmdb_cards_from_results(discover.get("results", []), limit=limit)
                return [c for c in cards if c.tmdb_id != tmdb_id]
        except Exception:
            pass

    candidates = await _attach_verified_posters_to_cards(
        local_genre_cards(tmdb_id=tmdb_id, limit=min(limit * 4, 60))
    )
    with_posters = [c for c in candidates if c.poster_url]
    without_posters = [c for c in candidates if not c.poster_url]
    return (with_posters + without_posters)[:limit]


# ---------- TF-IDF ONLY ----------
@app.get("/recommend/tfidf")
async def recommend_tfidf(
    title: str = Query(..., min_length=1),
    top_n: int = Query(10, ge=1, le=50),
):
    recs = tfidf_recommend_titles(title, top_n=top_n)
    return [{"title": t, "score": s} for t, s in recs]


# ---------- BUNDLE: Details + TF-IDF recs + Genre recs ----------
@app.get("/movie/search", response_model=SearchBundleResponse)
async def search_bundle(
    query: str = Query(..., min_length=1),
    tfidf_top_n: int = Query(12, ge=1, le=30),
    genre_limit: int = Query(12, ge=1, le=30),
):
    best = await tmdb_search_first(query)
    if not best:
        raise HTTPException(
            status_code=404, detail=f"No movie found for query: {query}"
        )

    tmdb_id = int(best["id"])
    details = await tmdb_movie_details(tmdb_id)

    # 1) TF-IDF recommendations (local)
    tfidf_items: List[TFIDFRecItem] = []
    recs: List[Tuple[str, float]] = []
    tfidf_pool = tfidf_top_n if _tmdb_allowed() else min(tfidf_top_n * 5, 60)
    try:
        recs = tfidf_recommend_titles(details.title, top_n=tfidf_pool)
    except Exception:
        try:
            recs = tfidf_recommend_titles(query, top_n=tfidf_pool)
        except Exception:
            recs = []

    for title, score in recs:
        card = await attach_tmdb_card_by_title(title)
        tfidf_items.append(TFIDFRecItem(title=title, score=score, tmdb=card))

    # Validate local poster URLs in parallel (cached in memory) and prioritize valid posters
    tfidf_cards = [item.tmdb for item in tfidf_items if item.tmdb is not None]
    if tfidf_cards:
        verified_tfidf = await _attach_verified_posters_to_cards(tfidf_cards)
        it = iter(verified_tfidf)
        tfidf_items = [
            item.model_copy(update={"tmdb": next(it)}) if item.tmdb is not None else item
            for item in tfidf_items
        ]
        if len(tfidf_items) > tfidf_top_n:
            with_posters = [x for x in tfidf_items if x.tmdb and x.tmdb.poster_url]
            without_posters = [x for x in tfidf_items if not (x.tmdb and x.tmdb.poster_url)]
            tfidf_items = (with_posters + without_posters)[:tfidf_top_n]
    else:
        tfidf_items = tfidf_items[:tfidf_top_n]

    # 2) Genre recommendations (TMDB if available, else local)
    genre_recs: List[TMDBMovieCard] = []
    if _tmdb_allowed() and details.genres:
        try:
            genre_id = details.genres[0]["id"]
            discover = await tmdb_get(
                "/discover/movie",
                {
                    "with_genres": genre_id,
                    "language": "en-US",
                    "sort_by": "popularity.desc",
                    "page": 1,
                },
            )
            cards = await tmdb_cards_from_results(
                discover.get("results", []), limit=genre_limit
            )
            genre_recs = [c for c in cards if c.tmdb_id != details.tmdb_id]
        except Exception:
            g_cands = await _attach_verified_posters_to_cards(
                local_genre_cards(tmdb_id=details.tmdb_id, limit=min(genre_limit * 4, 60))
            )
            g_with = [c for c in g_cands if c.poster_url]
            g_without = [c for c in g_cands if not c.poster_url]
            genre_recs = (g_with + g_without)[:genre_limit]
    else:
        g_cands = await _attach_verified_posters_to_cards(
            local_genre_cards(tmdb_id=details.tmdb_id, limit=min(genre_limit * 4, 60))
        )
        g_with = [c for c in g_cands if c.poster_url]
        g_without = [c for c in g_cands if not c.poster_url]
        genre_recs = (g_with + g_without)[:genre_limit]

    return SearchBundleResponse(
        query=query,
        movie_details=details,
        tfidf_recommendations=tfidf_items,
        genre_recommendations=genre_recs,
    )
