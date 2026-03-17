"""
Streamlit frontend for a RAG-based search engine.
Modern trading dashboard UI: dark fintech theme, premium typography, card-based results.
"""

import os
import time
import httpx
import streamlit as st

# --- Page Config: Wide Layout, Custom Title ---
st.set_page_config(
    page_title="RAG Trading Search",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Helper: Load Google Fonts ---
def load_fonts():
    st.markdown("""
    <link href="https://fonts.googleapis.com/css?family=Inter:400,500,600&display=swap" rel="stylesheet">
    <style>
        html, body, [class*="css"]  {
            font-family: 'Inter', sans-serif !important;
            background-color: #0B1220 !important;
            color: #F1F5F9 !important;
            font-size: 16px !important;
        }
    </style>
    """, unsafe_allow_html=True)

# --- Helper: Apply Custom Dark Theme & CSS ---
def apply_dark_theme():
    st.markdown("""
    <style>
        /* Sidebar */
        [data-testid="stSidebar"] {
            background: #0F172A !important;
            border-right: 1px solid #1E293B !important;
            padding-top: 0.2rem !important;
        }
        /* Sidebar title */
        .sidebar-title {
            font-size: 1rem;
            font-weight: 600;
            color: #3B82F6;
            margin-bottom: 0.1rem;
        }
        .sidebar-subtitle {
            font-size: 0.8rem;
            color: #94A3B8;
            margin-bottom: 0.3rem;
        }
        /* Sidebar upload button */
        .upload-btn {
            background: #2563EB !important;
            color: #F1F5F9 !important;
            border-radius: 6px !important;
            font-weight: 500 !important;
            border: none !important;
            padding: 0.15rem 0.5rem !important;
            font-size: 9px !important;
            margin-top: 0.1rem;
        }
        /* File uploader message */
        [data-testid="stFileUploader"] label {
            font-size: 6px !important;
            padding: 0.1rem 0.2rem !important;
        }
        [data-testid="stFileUploader"] {
            padding: 0.1rem 0.2rem !important;
            min-height: 24px !important;
        }
        /* Main header */
        .main-title {
            font-size: 1.8rem;
            font-weight: 600;
            color: #3B82F6;
            margin-bottom: 0.2rem;
        }
        .main-subtitle {
            font-size: 1.2rem;
            color: #94A3B8;
            margin-bottom: 1.2rem;
        }
        /* Divider */
        .divider {
            border-top: 1px solid #1E293B;
            margin: 0.5rem 0 1.2rem 0;
        }
        /* Search input and button */
        .search-row {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            margin-bottom: 1.2rem;
        }
        .search-input {
            flex: 1;
            background: #1E293B !important;
            color: #F1F5F9 !important;
            border-radius: 6px !important;
            border: 1px solid #1E293B !important;
            font-size: 16px !important;
            padding: 0.5rem !important;
        }
        .search-btn {
            background: #2563EB !important;
            color: #F1F5F9 !important;
            border-radius: 6px !important;
            font-weight: 500 !important;
            border: none !important;
            padding: 0.5rem 1.2rem !important;
            font-size: 16px !important;
        }
        .clear-btn {
            background: #1E293B !important;
            color: #94A3B8 !important;
            border-radius: 6px !important;
            font-weight: 500 !important;
            border: none !important;
            padding: 0.5rem 1.2rem !important;
            font-size: 16px !important;
            position: absolute;
            top: 0;
            right: 0;
            margin-top: 0.2rem;
            margin-right: 0.2rem;
        }
        /* Result card */
        .result-card {
            background: #111827;
            border-radius: 12px;
            border: 1px solid #1E293B;
            margin-bottom: 0.7rem;
            padding: 0.7rem 0.8rem;
            box-shadow: 0 2px 8px rgba(30,41,59,0.07);
        }
        .result-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.2rem;
        }
        .result-source {
            font-size: 0.9rem;
            color: #94A3B8;
            font-weight: 500;
        }
        .result-score {
            font-size: 0.9rem;
            color: #22C55E;
            font-weight: 600;
        }
        .result-content {
            font-size: 1rem;
            color: #F1F5F9;
            margin-top: 0.1rem;
        }
        /* Dataframe table */
        .dataframe th {
            background: #2563EB !important;
            color: #F1F5F9 !important;
            font-size: 13px !important;
        }
        .dataframe td {
            background: #1E293B !important;
            color: #F1F5F9 !important;
            font-size: 12px !important;
        }
        /* Toast/alert error */
        .alert-error {
            background: #1E293B;
            color: #F87171;
            border-radius: 8px;
            padding: 0.7rem 1rem;
            margin-bottom: 1rem;
            font-size: 1rem;
            font-weight: 500;
        }
    </style>
    """, unsafe_allow_html=True)

# --- Helper: Render Result Card ---
def render_result_card(res, idx):
    content = res["answer"] if isinstance(res, dict) and "answer" in res else str(res)
    score = res["distance"] if isinstance(res, dict) and "distance" in res else "-"
    source = res["source"] if isinstance(res, dict) and "source" in res else "-"
    page = res["page"] if isinstance(res, dict) and "page" in res else "-"
    score_str = f"{score:.2f}" if isinstance(score, (float, int)) and score != "-" else score
    st.markdown(f"""
    <div class="result-card">
        <div class="result-header">
            <div class="result-source">{source} <span style="color:#3B82F6;">Page {page}</span></div>
            <div class="result-score">Score: {score_str}</div>
        </div>
        <div class="result-content">{content}</div>
    </div>
    """, unsafe_allow_html=True)

# --- Load Fonts and Apply Theme ---
load_fonts()
apply_dark_theme()

# --- Configuration ---
BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8002")
UPLOAD_ENDPOINT = f"{BACKEND_URL}/upload"
SEARCH_ENDPOINT = f"{BACKEND_URL}/search"

# --- Helper Functions: API Calls ---
def upload_document(file):
    """Upload a document to the backend."""
    try:
        files = {"file": (file.name, file.getvalue())}
        with httpx.Client(timeout=60) as client:
            resp = client.post(UPLOAD_ENDPOINT, files=files)
        if resp.status_code == 200:
            data = resp.json()
            return data.get("status"), data.get("message"), data.get("document_id")
        else:
            return "error", f"Upload failed: {resp.text}", None
    except httpx.TimeoutException:
        return "error", "Upload timed out. Backend may be slow or unreachable.", None
    except Exception as e:
        return "error", f"Exception: {e}", None

def search_documents(query, top_k=5):
    """Search documents using the backend."""
    try:
        payload = {"query": query, "top_k": top_k}
        start = time.time()
        with httpx.Client(timeout=60) as client:
            resp = client.post(SEARCH_ENDPOINT, json=payload)
        elapsed = time.time() - start
        if resp.status_code == 200:
            data = resp.json()
            return data.get("results", []), elapsed, None
        else:
            return [], elapsed, f"Search failed: {resp.text}"
    except Exception as e:
        return [], 0, f"Exception: {e}"

# --- Sidebar: Trading Dashboard Style ---
with st.sidebar:
    # st.markdown('<div class="sidebar-title">RAG Doument Search</div>', unsafe_allow_html=True)
    # st.markdown('<div class="sidebar-subtitle">AI-powered document search</div>', unsafe_allow_html=True)
    # st.markdown("---")
    
    tab1, tab2 = st.tabs(["Upload Document", "Add Web Link"])

    with tab1:
        uploaded_file = st.file_uploader("Upload Document", type=["pdf", "txt", "docx"])
        if "upload_status" not in st.session_state:
            st.session_state.upload_status = ""
        upload_btn = st.button("Upload", key="upload_btn")
        if upload_btn:
            if uploaded_file:
                status, msg, doc_id = upload_document(uploaded_file)
                st.session_state.upload_status = msg
            else:
                st.session_state.upload_status = "Please select a file to upload."
        if st.session_state.upload_status:
            st.info(st.session_state.upload_status)

    with tab2:
        web_link = st.text_input("Paste web link (URL)", key="web_link_input")
        if "web_link_status" not in st.session_state:
            st.session_state.web_link_status = ""
        add_web_btn = st.button("Add Web Link", key="add_web_btn")
        if add_web_btn:
            if web_link.strip():
                try:
                    resp = httpx.post(f"{BACKEND_URL}/add_weblink", json={"url": web_link.strip()}, timeout=60)
                    if resp.status_code == 200:
                        msg = resp.json().get("message", "Web link added.")
                        st.session_state.web_link_status = msg
                    else:
                        err = resp.json().get("message", resp.text)
                        st.session_state.web_link_status = f"Error: {err}"
                except Exception as e:
                    st.session_state.web_link_status = f"Error: {e}"
            else:
                st.session_state.web_link_status = "Please enter a valid web link."
        if st.session_state.web_link_status:
            st.info(st.session_state.web_link_status)

    st.markdown("---")
    top_k = st.slider("Temperature", min_value=1, max_value=20, value=5, key="top_k_slider")
    # Display available documents from backend, but show nothing if no data or error
    try:
        resp = httpx.get(f"{BACKEND_URL}/documents", timeout=10)
        if resp.status_code == 200:
            docs = resp.json().get("documents", [])
            if docs:
                st.markdown("**Available Documents:**")
                st.markdown("<ul style='margin-left:0.5rem;'>" + "".join([f"<li style='font-size:12px;'>{doc}</li>" for doc in docs]) + "</ul>", unsafe_allow_html=True)
            # If docs is empty, show nothing
        # If status is not 200, show nothing
    except Exception:
        pass  # On error, show nothing

# --- Main Area: Header, Search, Results ---
st.markdown('<div class="main-title">RAG Powered Document Search Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="main-subtitle">Find relevant information from uploaded documents.</div>', unsafe_allow_html=True)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# --- Search Input Row ---
if "search_results" not in st.session_state:
    st.session_state.search_results = []
if "search_time" not in st.session_state:
    st.session_state.search_time = 0
if "search_error" not in st.session_state:
    st.session_state.search_error = ""

search_col1, search_col2, search_col3 = st.columns([8, 1, 1], vertical_alignment="bottom", gap='xsmall')
with search_col1:
    query = st.text_input("Enter your search query:", key="search_query")
with search_col2:
    search_btn = st.button("Search", key="search_btn", help="Run search", width=100)
with search_col3:
    clear_btn = st.button("Clear", key="clear_btn", help="Clear search results", width=100)

# --- Search Actions ---
if search_btn:
    if not query.strip():
        st.warning("Please enter a search query.")
    else:
        with st.spinner("Searching..."):
            results, elapsed, error = search_documents(query, top_k)
            st.session_state.search_results = results
            st.session_state.search_time = elapsed
            st.session_state.search_error = error
if clear_btn:
    st.session_state.search_results = []
    st.session_state.search_time = 0
    st.session_state.search_error = ""

# --- Error Message (Toast/Alert Style) ---
if st.session_state.search_error:
    st.markdown(f'<div class="alert-error">{st.session_state.search_error}</div>', unsafe_allow_html=True)

# --- Results Section: Card-Based ---
if st.session_state.search_results:
    # Clear Results button in right top corner
    # st.markdown(
    #     f'<div style="position:relative;height:32px;">'
    #     f'<button class="clear-btn" onclick="window.location.reload();">Clear Results</button>'
    #     f'</div>', unsafe_allow_html=True
    # )
    st.markdown(
        f'<span style="color:#22C55E;font-weight:600;">Found {len(st.session_state.search_results)} results</span> '
        f'<span style="color:#94A3B8;">in {st.session_state.search_time:.2f} seconds.</span>',
        unsafe_allow_html=True
    )
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    for i, res in enumerate(st.session_state.search_results):
        render_result_card(res, i)
elif st.session_state.search_time > 0 and not st.session_state.search_results:
    st.info("No results found.")

# --- End of app.py ---