import html
import os
import requests
import streamlit as st

# =============================
# CONFIG
# =============================
API_BASE = (os.getenv("API_BASE") or "https://movie-recommendation-system-nd07.onrender.com").rstrip("/")
TMDB_IMG = "https://image.tmdb.org/t/p/w500"

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

# =============================
# STYLES (minimal modern + poster fallback)
# =============================
st.markdown(
    """
<style>
.block-container { padding-top: 1rem; padding-bottom: 2rem; max-width: 1400px; }
.small-muted { color:#9ca3af; font-size: 0.9rem; }
.movie-title { font-size: 0.86rem; line-height: 1.18rem; min-height: 2.4rem; max-height: 2.4rem; overflow: hidden; margin-top: 6px; margin-bottom: 6px; font-weight: 500; }
.movie-meta { font-size: 0.78rem; color: #94a3b8; margin-bottom: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.poster-wrap {
    position: relative;
    width: 100%;
    aspect-ratio: 2 / 3;
    border-radius: 12px;
    overflow: hidden;
    background: linear-gradient(145deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid rgba(255,255,255,0.08);
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
}
.poster-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.poster-fallback {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 12px;
    color: #e2e8f0;
    width: 100%;
    height: 100%;
}
.poster-fallback .pf-icon { font-size: 2rem; margin-bottom: 8px; }
.poster-fallback .pf-title { font-size: 0.85rem; font-weight: 600; line-height: 1.2rem; }
.poster-fallback .pf-meta { font-size: 0.75rem; color: #94a3b8; margin-top: 6px; }
.card {
    border: 1px solid rgba(148,163,184,0.2);
    border-radius: 16px;
    padding: 16px;
    background: rgba(30,41,59,0.35);
}
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    background: rgba(59,130,246,0.18);
    color: #93c5fd;
    border: 1px solid rgba(59,130,246,0.35);
    margin-bottom: 8px;
}
</style>
""",
    unsafe_allow_html=True,
)

# =============================
# STATE + ROUTING (single-file pages)
# =============================
if "view" not in st.session_state:
    st.session_state.view = "home"  # home | details
if "selected_tmdb_id" not in st.session_state:
    st.session_state.selected_tmdb_id = None

qp_view = st.query_params.get("view")
qp_id = st.query_params.get("id")
if qp_view in ("home", "details"):
    st.session_state.view = qp_view
if qp_id:
    try:
        st.session_state.selected_tmdb_id = int(qp_id)
        st.session_state.view = "details"
    except Exception:
        pass


def goto_home():
    st.session_state.view = "home"
    st.query_params["view"] = "home"
    if "id" in st.query_params:
        del st.query_params["id"]
    st.rerun()


def goto_details(tmdb_id: int):
    st.session_state.view = "details"
    st.session_state.selected_tmdb_id = int(tmdb_id)
    st.query_params["view"] = "details"
    st.query_params["id"] = str(int(tmdb_id))
    st.rerun()


# =============================
# API HELPERS
# =============================
@st.cache_data(ttl=30)
def api_get_json(path: str, params: dict | None = None):
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=35)
        if r.status_code >= 400:
            return None, f"HTTP {r.status_code}: {r.text[:300]}"
        return r.json(), None
    except Exception as e:
        return None, f"Request failed: {e}"


def render_poster_html(poster_url: str | None, title: str, year: str = "", rating: float | None = None):
    safe_title = html.escape(title or "Untitled")
    meta_parts = []
    if year:
        meta_parts.append(html.escape(year))
    if rating and rating > 0:
        meta_parts.append(f"★ {rating:.1f}")
    meta_text = " · ".join(meta_parts)

    fallback = (
        f"<div class='poster-fallback'>"
        f"<div class='pf-icon'>🎬</div>"
        f"<div class='pf-title'>{safe_title}</div>"
        f"<div class='pf-meta'>{meta_text}</div>"
        f"</div>"
    )
    if poster_url:
        safe_url = html.escape(poster_url, quote=True)
        inner = f"<img src='{safe_url}' alt='{safe_title}' loading='lazy' />"
    else:
        inner = fallback

    return f"<div class='poster-wrap'>{inner}</div>"


def poster_grid(cards, cols=6, key_prefix="grid"):
    if not cards:
        st.info("No movies to show.")
        return

    rows = (len(cards) + cols - 1) // cols
    idx = 0
    for r in range(rows):
        colset = st.columns(cols)
        for c in range(cols):
            if idx >= len(cards):
                break
            m = cards[idx]
            idx += 1

            tmdb_id = m.get("tmdb_id")
            title = m.get("title", "Untitled")
            poster = m.get("poster_url")
            year = (m.get("release_date") or "")[:4]
            rating = m.get("vote_average")

            with colset[c]:
                st.markdown(
                    render_poster_html(poster, title, year, rating),
                    unsafe_allow_html=True,
                )
                sub = []
                if year:
                    sub.append(year)
                if rating and rating > 0:
                    sub.append(f"★ {rating:.1f}")
                meta_line = " · ".join(sub) if sub else "—"
                st.markdown(
                    f"<div class='movie-title' title='{html.escape(title, quote=True)}'>{html.escape(title)}</div>"
                    f"<div class='movie-meta'>{html.escape(meta_line)}</div>",
                    unsafe_allow_html=True,
                )
                if st.button("Open", key=f"{key_prefix}_{r}_{c}_{idx}_{tmdb_id}", use_container_width=True):
                    if tmdb_id:
                        goto_details(tmdb_id)


def to_cards_from_tfidf_items(tfidf_items):
    cards = []
    for x in tfidf_items or []:
        tmdb = x.get("tmdb") or {}
        if tmdb.get("tmdb_id"):
            cards.append(
                {
                    "tmdb_id": tmdb["tmdb_id"],
                    "title": tmdb.get("title") or x.get("title") or "Untitled",
                    "poster_url": tmdb.get("poster_url"),
                    "release_date": tmdb.get("release_date"),
                    "vote_average": tmdb.get("vote_average"),
                }
            )
    return cards


def parse_tmdb_search_to_cards(data, keyword: str, limit: int = 24):
    keyword_l = keyword.strip().lower()

    if isinstance(data, dict) and "results" in data:
        raw = data.get("results") or []
        raw_items = []
        for m in raw:
            title = (m.get("title") or "").strip()
            tmdb_id = m.get("id") or m.get("tmdb_id")
            poster_path = m.get("poster_path")
            poster_url = m.get("poster_url") or (
                f"{TMDB_IMG}{poster_path}" if poster_path else None
            )
            if not title or not tmdb_id:
                continue
            raw_items.append(
                {
                    "tmdb_id": int(tmdb_id),
                    "title": title,
                    "poster_url": poster_url,
                    "release_date": m.get("release_date", ""),
                    "vote_average": m.get("vote_average"),
                }
            )
    elif isinstance(data, list):
        raw_items = []
        for m in data:
            tmdb_id = m.get("tmdb_id") or m.get("id")
            title = (m.get("title") or "").strip()
            if not title or not tmdb_id:
                continue
            raw_items.append(
                {
                    "tmdb_id": int(tmdb_id),
                    "title": title,
                    "poster_url": m.get("poster_url"),
                    "release_date": m.get("release_date", ""),
                    "vote_average": m.get("vote_average"),
                }
            )
    else:
        return [], []

    matched = [x for x in raw_items if keyword_l in x["title"].lower()]
    final_list = matched if matched else raw_items

    suggestions = []
    for x in final_list[:10]:
        year = (x.get("release_date") or "")[:4]
        label = f"{x['title']} ({year})" if year else x["title"]
        suggestions.append((label, x["tmdb_id"]))

    cards = final_list[:limit]
    return suggestions, cards


# =============================
# SIDEBAR
# =============================
health, _ = api_get_json("/health")

with st.sidebar:
    st.markdown("## 🎬 Menu")
    if st.button("🏠 Home", use_container_width=True):
        goto_home()

    st.markdown("---")
    st.markdown("### 🏠 Home Feed")
    home_category = st.selectbox(
        "Category",
        ["trending", "popular", "top_rated", "now_playing", "upcoming"],
        index=0,
    )
    grid_cols = st.slider("Grid columns", 4, 8, 6)

    st.markdown("---")
    if health:
        mode = health.get("mode", "local")
        reachable = health.get("tmdb_reachable", False)
        last_err = health.get("tmdb_last_error")
        count = health.get("movies_loaded", 0)
        if mode == "tmdb" and reachable:
            st.success("API Mode: TMDB Live")
        elif mode == "tmdb" and not reachable:
            st.info(
                f"Local Dataset Mode ({count:,} movies)\n\n"
                f"TMDB API (`api.themoviedb.org`) is blocked on this ISP ({last_err or 'timeout'}), "
                "so the app is using local data with verified TMDB posters. "
                "Turn on a VPN/WARP or change system DNS to enable live TMDB data."
            )
        else:
            st.info(f"API Mode: Local Dataset ({count:,} movies)\nNo TMDB API key needed.")
    else:
        st.error(f"Backend offline at {API_BASE}")

# =============================
# HEADER
# =============================
st.title("🎬 Movie Recommender")
st.markdown(
    "<div class='small-muted'>Type keyword → dropdown suggestions + matching results → open → details + recommendations</div>",
    unsafe_allow_html=True,
)
st.divider()

# ==========================================================
# VIEW: HOME
# ==========================================================
if st.session_state.view == "home":
    typed = st.text_input(
        "Search by movie title (keyword)", placeholder="Type: avenger, batman, toy story, love..."
    )

    st.divider()

    if typed.strip():
        if len(typed.strip()) < 2:
            st.caption("Type at least 2 characters for suggestions.")
        else:
            data, err = api_get_json("/tmdb/search", params={"query": typed.strip()})

            if err or data is None:
                st.error(f"Search failed: {err}")
            else:
                suggestions, cards = parse_tmdb_search_to_cards(
                    data, typed.strip(), limit=24
                )

                if suggestions:
                    labels = ["-- Select a movie --"] + [s[0] for s in suggestions]
                    selected = st.selectbox("Suggestions", labels, index=0)

                    if selected != "-- Select a movie --":
                        label_to_id = {s[0]: s[1] for s in suggestions}
                        goto_details(label_to_id[selected])
                else:
                    st.info("No suggestions found. Try another keyword.")

                st.markdown("### Results")
                poster_grid(cards, cols=grid_cols, key_prefix="search_results")

        st.stop()

    st.markdown(f"### 🏠 Home — {home_category.replace('_', ' ').title()}")

    home_cards, err = api_get_json(
        "/home", params={"category": home_category, "limit": 24}
    )
    if err or not home_cards:
        st.error(f"Home feed failed: {err or 'Unknown error'}")
        st.stop()

    poster_grid(home_cards, cols=grid_cols, key_prefix="home_feed")

# ==========================================================
# VIEW: DETAILS
# ==========================================================
elif st.session_state.view == "details":
    tmdb_id = st.session_state.selected_tmdb_id
    if not tmdb_id:
        st.warning("No movie selected.")
        if st.button("← Back to Home"):
            goto_home()
        st.stop()

    a, b = st.columns([3, 1])
    with a:
        st.markdown("### 📄 Movie Details")
    with b:
        if st.button("← Back to Home", use_container_width=True):
            goto_home()

    data, err = api_get_json(f"/movie/id/{tmdb_id}")
    if err or not data:
        st.error(f"Could not load details: {err or 'Unknown error'}")
        st.stop()

    left, right = st.columns([1, 2.4], gap="large")

    with left:
        year = (data.get("release_date") or "")[:4]
        st.markdown(
            render_poster_html(data.get("poster_url"), data.get("title", ""), year),
            unsafe_allow_html=True,
        )

    with right:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(f"## {data.get('title', '')}")
        release = data.get("release_date") or "-"
        genres = ", ".join([g["name"] for g in data.get("genres", [])]) or "-"
        st.markdown(
            f"<div class='small-muted'>Release: {html.escape(release)}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='small-muted'>Genres: {html.escape(genres)}</div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")
        st.markdown("### Overview")
        st.write(data.get("overview") or "No overview available.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    st.markdown("### ✅ Recommendations")

    title = (data.get("title") or "").strip()
    if title:
        bundle, err2 = api_get_json(
            "/movie/search",
            params={"query": title, "tfidf_top_n": 12, "genre_limit": 12},
        )

        if not err2 and bundle:
            st.markdown("#### 🔎 Similar Movies (TF-IDF)")
            tfidf_cards = to_cards_from_tfidf_items(bundle.get("tfidf_recommendations"))
            if tfidf_cards:
                poster_grid(tfidf_cards, cols=grid_cols, key_prefix="details_tfidf")
            else:
                st.info("No TF-IDF matches found for this title.")

            st.markdown("#### 🎭 More Like This (Genre)")
            genre_cards = bundle.get("genre_recommendations", [])
            if genre_cards:
                poster_grid(genre_cards, cols=grid_cols, key_prefix="details_genre")
            else:
                st.info("No genre recommendations found.")
        else:
            st.info("Showing Genre recommendations (fallback).")
            genre_only, err3 = api_get_json(
                "/recommend/genre", params={"tmdb_id": tmdb_id, "limit": 18}
            )
            if not err3 and genre_only:
                poster_grid(
                    genre_only, cols=grid_cols, key_prefix="details_genre_fallback"
                )
            else:
                st.warning("No recommendations available right now.")
    else:
        st.warning("No title available to compute recommendations.")
