# 🎬 Movie Recommendation System

[![Live App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://movie-recommendation-system-r.streamlit.app/)
[![Backend API](https://img.shields.io/badge/FastAPI-Render%20API-009688?logo=fastapi&logoColor=white)](https://movie-recommendation-system-nd07.onrender.com/docs)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)

A content-based **Movie Recommendation System** built with **FastAPI**, **Streamlit**, and **TF-IDF cosine similarity** over **45,430+ movies**. It combines live **TMDB API** data with an automatic local dataset fallback, smart poster verification, genre-based suggestions, and keyword search.

---

## 🚀 Live Demo

| Service | URL |
| :--- | :--- |
| **Frontend (Streamlit Cloud)** | [https://movie-recommendation-system-r.streamlit.app/](https://movie-recommendation-system-r.streamlit.app/) |
| **Backend API (Render)** | [https://movie-recommendation-system-nd07.onrender.com](https://movie-recommendation-system-nd07.onrender.com) |
| **Interactive API Docs (Swagger)** | [https://movie-recommendation-system-nd07.onrender.com/docs](https://movie-recommendation-system-nd07.onrender.com/docs) |

> **Note:** The Render free-tier backend may take ~30–50 seconds to wake up on the first request after inactivity.

---

## ✨ Key Features

- **Hybrid Recommendations:** Combines **TF-IDF cosine similarity** (trained on movie overviews, genres, and taglines) with **genre-based discovery**.
- **TMDB Live Mode + Automatic Local Fallback:** Uses live TMDB API data when `TMDB_API_KEY` is configured and reachable, and automatically falls back to the local dataset (`movies_metadata.csv` + precomputed `.pkl` artifacts) if the key is missing or TMDB times out.
- **Fast Circuit Breaker:** Uses a short connect timeout (`3.5s`) and `60s` cooldown on network failures so the app stays responsive instead of hanging, then auto-retries TMDB.
- **Smart Poster Verification:** Validates TMDB poster URLs asynchronously with in-memory caching, prioritizes live posters (`HTTP 200`), and displays styled fallback cards instead of broken image icons.
- **Interactive UI:** Home feed categories (`trending`, `popular`, `top_rated`, `now_playing`, `upcoming`), keyword search with dropdown suggestions, customizable grid columns, and rich movie detail pages.

---

## 🏗️ Architecture

```text
Streamlit Frontend (app.py)
        │  REST requests (API_BASE)
        ▼
FastAPI Backend (main.py)
   ├── TMDB API v3 (live movies, search, details, discover)
   └── Local Fallback Engine (df.pkl, indices.pkl, tfidf_matrix.pkl, movies_metadata.csv)
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check with active mode (`tmdb`/`local`), TMDB reachability, and loaded movie count |
| `GET` | `/home?category=trending&limit=24` | Home feed (`trending`, `popular`, `top_rated`, `now_playing`, `upcoming`) |
| `GET` | `/tmdb/search?query=batman&page=1` | Keyword movie search returning matches and poster metadata |
| `GET` | `/movie/id/{tmdb_id}` | Full movie details (overview, release date, genres, poster/backdrop) |
| `GET` | `/recommend/tfidf?title=Toy%20Story&top_n=10` | Content-based TF-IDF similarity recommendations |
| `GET` | `/recommend/genre?tmdb_id=862&limit=18` | Popular movies sharing the movie's primary genre |
| `GET` | `/movie/search?query=Toy%20Story&tfidf_top_n=12&genre_limit=12` | Combined bundle: movie details + TF-IDF recs + genre recs |

---

## 🛠️ Tech Stack

- **Backend:** FastAPI, Uvicorn, httpx, python-dotenv, Pydantic
- **Frontend:** Streamlit, Requests
- **ML & Data:** scikit-learn (TF-IDF Vectorizer & cosine similarity), pandas, NumPy, SciPy, PyArrow
- **External API:** [The Movie Database (TMDB) API v3](https://www.themoviedb.org/)
- **Deployment:** Render (Backend) & Streamlit Community Cloud (Frontend)

---

## 📂 Project Structure

```text
movie-recommendation-system/
├── app.py                 # Streamlit frontend UI
├── main.py                # FastAPI backend (TMDB live + local fallback)
├── movies.ipynb           # Data preprocessing & TF-IDF model notebook
├── movies_metadata.csv    # Local movie metadata dataset (45K+ movies)
├── df.pkl                 # Preprocessed movie DataFrame
├── indices.pkl            # Title-to-index mapping
├── tfidf.pkl              # Fitted TF-IDF vectorizer
├── tfidf_matrix.pkl       # Sparse TF-IDF feature matrix
├── requirements.txt       # Python dependencies
├── .gitignore             # Excludes .env, __pycache__, .vscode
└── README.md              # Project documentation
```

---

## 💻 Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/prince803tiwari/movie-recommendation-system.git
cd movie-recommendation-system
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables (optional)
Create a `.env` file in the project root:
```env
TMDB_API_KEY="your_tmdb_v3_api_key"
```
> Leave `TMDB_API_KEY` empty if you want to run purely in **Local Dataset Mode**.

### 4. Start the FastAPI backend
```bash
uvicorn main:app --reload
```
The API will run at `http://127.0.0.1:8000` (Swagger docs at `http://127.0.0.1:8000/docs`).

### 5. Start the Streamlit frontend
In a second terminal, point `API_BASE` to your local backend and run Streamlit:

**PowerShell (Windows):**
```powershell
$env:API_BASE="http://127.0.0.1:8000"
streamlit run app.py
```

**Bash (macOS/Linux):**
```bash
API_BASE=http://127.0.0.1:8000 streamlit run app.py
```

> If `API_BASE` is not set, `app.py` connects directly to the deployed Render backend: `https://movie-recommendation-system-nd07.onrender.com`.

---

## ☁️ Deployment

- **Backend (Render):**
  - Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
  - Environment Variable: `TMDB_API_KEY`
- **Frontend (Streamlit Community Cloud):**
  - Main file path: `app.py`
  - Optional Environment Variable / Secret: `API_BASE=https://movie-recommendation-system-nd07.onrender.com`

---

## 👤 Author

**Prince Tiwari** — [@prince803tiwari](https://github.com/prince803tiwari)
