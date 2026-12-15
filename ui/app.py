import os
import streamlit as st

# MUST run at the very top of ui/app.py BEFORE any `from app...` or `uvicorn.run("app.main:app")`!
try:
    for k, v in st.secrets.items():
        if isinstance(v, (str, int, float, bool)):
            os.environ[str(k)] = str(v)
        elif isinstance(v, dict):
            for sub_k, sub_v in v.items():
                if isinstance(sub_v, (str, int, float, bool)):
                    os.environ[str(sub_k)] = str(sub_v)
except Exception:
    pass

import sys
import threading
import time
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import requests


@st.cache_resource(show_spinner=False)
def start_embedded_backend() -> bool:
    try:
        if requests.get("http://127.0.0.1:8000/docs", timeout=0.5).status_code == 200:
            return True
    except Exception:
        pass

    def _run() -> None:
        import uvicorn
        uvicorn.run("app.main:app", host="127.0.0.1", port=8000, log_level="warning")

    threading.Thread(target=_run, daemon=True).start()
    # Brief non-blocking check (1.5s max) so landing UI renders immediately while FastAPI boots in background
    for _ in range(3):
        try:
            if requests.get("http://127.0.0.1:8000/docs", timeout=0.5).status_code == 200:
                return True
        except Exception:
            time.sleep(0.5)
    return False


start_embedded_backend()


def _get_api_base() -> str:
    for key in ("API_BASE_URL", "BACKEND_URL"):
        try:
            if key in st.secrets and st.secrets[key]:
                return str(st.secrets[key]).strip().rstrip("/")
        except Exception:
            pass
    return os.getenv("API_BASE_URL", os.getenv("BACKEND_URL", "http://127.0.0.1:8000")).strip().rstrip("/")


API_BASE = _get_api_base()
st.session_state["_api_base"] = API_BASE

st.set_page_config(
    page_title="Syllabus Gap Audit AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Clean Dark Navy & Indigo Typography Theme (Matching Reference UI) ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #090e1a;
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #0d1424;
        border-right: 1px solid #1e293b;
    }
    .hero-banner {
        background: linear-gradient(125deg, #0f172a 0%, #17153b 55%, #0f172a 100%);
        border: 1px solid #283556;
        border-radius: 16px;
        padding: 26px 30px;
        margin-bottom: 18px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-title {
        font-size: 28px;
        font-weight: 800;
        color: #7dd3fc;
        letter-spacing: -0.4px;
        margin: 0 0 6px 0;
    }
    .hero-sub {
        font-size: 13.5px;
        color: #94a3b8;
        margin: 0;
        line-height: 1.5;
    }
    .engine-pill {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.4);
        color: #34d399;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        white-space: nowrap;
    }
    .upload-card {
        background: #0d1526;
        border: 1px solid #1e293b;
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 14px;
    }
    .upload-card h3 {
        font-size: 20px;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 6px 0;
    }
    .upload-card p {
        font-size: 13.5px;
        color: #94a3b8;
        margin: 0;
    }
    .divider-label {
        text-align: center;
        color: #64748b;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.4px;
        margin: 18px 0 12px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Shared Session State Initialization ---
st.session_state.setdefault("visitor_id", f"guest_{uuid.uuid4().hex[:8]}")
st.session_state.setdefault("session_id", str(uuid.uuid4()))
st.session_state.setdefault("messages", [])
st.session_state.setdefault("selected_doc_id", None)  # Starts clean on first load!
st.session_state.setdefault("selected_doc_name", None)
st.session_state.setdefault("selected_doc_pages", None)
st.session_state.setdefault("selected_doc_chunks", None)
st.session_state.setdefault("paired_sample_video", None)
st.session_state.setdefault("uploaded_doc_id", None)
st.session_state.setdefault("suggested_questions", [])
st.session_state.setdefault("awaiting_scope", False)
st.session_state.setdefault("active_video_url", None)
st.session_state.setdefault("show_sidebar_uploader", False)
st.session_state.setdefault("guest_calls_used", 0)
st.session_state.setdefault("eval_history", [])
st.session_state.setdefault("selected_eval_turn", None)

if "cached_docs" not in st.session_state:
    try:
        r = requests.get(f"{API_BASE}/documents", timeout=2)
        st.session_state.cached_docs = r.json() if r.ok else []
    except Exception:
        st.session_state.cached_docs = []

pg = st.navigation(
    [
        st.Page("pages/workspace.py", title="Forward-RAG Workspace", icon="⚡", default=True),
        st.Page("pages/eval_dashboard.py", title="Evaluation Metrics", icon="📊"),
    ],
    position="sidebar",
)
pg.run()
