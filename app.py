from __future__ import annotations

from html import escape
from typing import Any

from dotenv import load_dotenv
import streamlit as st

try:
    from indexer import build_index, get_indexed_sources, clear_index
    from retriever import index_exists, get_chunk_count, reload_resources
    from agent import create_agent, run_agent

    MODULAR_BACKEND = True
except Exception:
    from rag_core import RagIndex, extract_pdf_chunks, generate_answer
    from web_search import search_web

    MODULAR_BACKEND = False


load_dotenv()

st.set_page_config(page_title="Open Knowledge Assistant", page_icon="🧠", layout="wide")


def init_state() -> None:
    defaults = {
        "page": "knowledge",
        "agent": None,
        "chat_history": [],
        "last_sources": [],
        "last_steps": [],
        "last_used_web": False,
        "web_fallback": True,
        "top_k": 6,
        "confirm_clear": False,
        "prefill_query": "",
        "pending_query": "",
        "indexed_sources": [],
        "indexed_chunk_count": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    if not MODULAR_BACKEND:
        st.session_state.setdefault("rag_index", RagIndex())
        st.session_state.setdefault("chunks", [])


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@500;600;700&display=swap');

        :root {
            --bg-primary: #0f1117;
            --bg-card: #1a1d27;
            --bg-elevated: #21253a;
            --accent-primary: #e63946;
            --accent-secondary: #4a9eff;
            --accent-success: #06d6a0;
            --accent-warning: #ffd166;
            --text-primary: #f0f0f0;
            --text-secondary: #8892a4;
            --border-subtle: #2a2f45;
        }

        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(230, 57, 70, 0.13), transparent 32rem),
                radial-gradient(circle at top right, rgba(74, 158, 255, 0.12), transparent 34rem),
                var(--bg-primary);
            color: var(--text-primary);
            font-family: 'Inter', sans-serif;
        }
        h1, h2, h3, .space-heading {
            font-family: 'Space Grotesk', sans-serif !important;
            color: var(--text-primary) !important;
            letter-spacing: 0;
        }
        [data-testid="stSidebar"] {
            background: #11131c;
            border-right: 1px solid var(--border-subtle);
        }
        [data-testid="stSidebar"] * {
            color: var(--text-primary);
        }
        .hero {
            background: linear-gradient(135deg, rgba(26,29,39,0.96), rgba(33,37,58,0.92));
            border: 1px solid var(--border-subtle);
            border-radius: 18px;
            padding: 28px 32px;
            margin-bottom: 22px;
        }
        .hero-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 2.2rem;
            font-weight: 700;
            margin: 0;
        }
        .hero-subtitle, .muted {
            color: var(--text-secondary);
            margin-top: 6px;
        }
        .stat-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 20px 24px;
            min-height: 120px;
        }
        .stat-blue { border-top: 3px solid var(--accent-secondary); }
        .stat-green { border-top: 3px solid var(--accent-success); }
        .stat-red { border-top: 3px solid var(--accent-primary); }
        .stat-value {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 2rem;
            font-weight: 700;
            margin-top: 8px;
        }
        .stat-label { color: var(--text-secondary); font-size: 0.88rem; }
        .upload-zone {
            border: 1.5px dashed var(--accent-secondary);
            border-radius: 16px;
            background: rgba(26, 29, 39, 0.72);
            padding: 24px;
            margin-bottom: 16px;
        }
        .doc-card {
            background: var(--bg-card);
            border-radius: 8px;
            padding: 12px 16px;
            border-left: 3px solid var(--accent-secondary);
            margin-bottom: 8px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
        }
        .doc-name {
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            max-width: 70%;
        }
        .chat-msg {
            animation: fadeSlideIn 0.25s ease;
        }
        @keyframes fadeSlideIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .assistant-msg {
            background: var(--bg-card);
            border-radius: 12px;
            border-left: 3px solid var(--accent-primary);
            padding: 16px 20px;
            margin: 8px 0;
        }
        .user-msg {
            background: var(--bg-elevated);
            border-radius: 12px;
            padding: 12px 18px;
            text-align: right;
            margin: 8px 0;
        }
        .citation-doc {
            background: #0f1a2e;
            border-left: 4px solid var(--accent-secondary);
            border-radius: 8px;
            padding: 10px 14px;
            margin: 6px 0;
        }
        .citation-web {
            background: #0f2a1a;
            border-left: 4px solid var(--accent-success);
            border-radius: 8px;
            padding: 10px 14px;
            margin: 6px 0;
        }
        .trace-card {
            background: #12141e;
            border-radius: 6px;
            padding: 10px 14px;
            margin: 7px 0;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.82rem;
            border-left: 4px solid var(--accent-secondary);
        }
        .trace-web { border-left-color: var(--accent-success); }
        .how-strip {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            padding: 28px;
            margin-top: 34px;
        }
        .step-card {
            background: rgba(33, 37, 58, 0.55);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 18px;
            min-height: 150px;
        }
        .badge {
            display: inline-block;
            padding: 2px 10px;
            border-radius: 20px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .badge-doc { background: #0f1a2e; color: var(--accent-secondary); }
        .badge-web { background: #0f2a1a; color: var(--accent-success); }
        .badge-page {
            background: var(--bg-elevated);
            color: var(--text-secondary);
            border: 1px solid var(--border-subtle);
        }
        .badge-ready { background: rgba(6, 214, 160, 0.13); color: var(--accent-success); }
        .badge-empty { background: rgba(255, 209, 102, 0.13); color: var(--accent-warning); }
        .alert-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-left: 4px solid var(--accent-warning);
            border-radius: 14px;
            padding: 28px;
            margin: 80px auto;
            max-width: 620px;
            text-align: center;
        }
        .sidebar-logo {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 16px;
            margin-bottom: 18px;
        }
        .quick-stat {
            background: rgba(33,37,58,0.7);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 10px 12px;
            color: var(--text-secondary);
            font-size: 0.9rem;
        }
        .empty-state {
            background: rgba(26,29,39,0.72);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 30px;
            text-align: center;
        }
        .example-pill {
            background: var(--bg-elevated);
            border: 1px solid var(--border-subtle);
            border-radius: 999px;
            padding: 8px 12px;
            color: var(--text-primary);
            margin: 4px 0;
        }
        div.stButton > button {
            border-radius: 8px;
            border: 1px solid var(--border-subtle);
            font-weight: 650;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def ensure_agent() -> None:
    if st.session_state.agent is None:
        try:
            st.session_state.agent = create_agent()
        except Exception as exc:
            st.error(f"Unable to initialize agent: {exc}")


if not MODULAR_BACKEND:

    def build_index(uploaded_files: list[Any]) -> int:
        chunks = extract_pdf_chunks(uploaded_files)
        st.session_state.rag_index.build(chunks)
        st.session_state.chunks = chunks
        st.session_state.indexed_chunk_count = len(chunks)
        st.session_state.indexed_sources = sorted({chunk.source for chunk in chunks})
        return len(chunks)

    def get_indexed_sources() -> list[str]:
        if st.session_state.get("indexed_sources"):
            return st.session_state.indexed_sources
        return sorted({chunk.source for chunk in st.session_state.get("chunks", [])})

    def clear_index() -> None:
        st.session_state.rag_index = RagIndex()
        st.session_state.chunks = []
        st.session_state.indexed_sources = []
        st.session_state.indexed_chunk_count = 0
        st.session_state.agent = st.session_state.rag_index
        st.session_state.chat_history = []
        st.session_state.last_sources = []
        st.session_state.last_steps = []

    def index_exists() -> bool:
        return bool(st.session_state.get("chunks"))

    def get_chunk_count() -> int:
        return len(st.session_state.get("chunks", []))

    def reload_resources() -> None:
        return None

    def create_agent() -> RagIndex:
        return st.session_state.rag_index

    def run_agent(agent: RagIndex, question: str) -> dict[str, Any]:
        retrieved = agent.search(question, k=st.session_state.top_k)
        web_context = None
        if st.session_state.web_fallback and not retrieved:
            web_results = search_web(question)
            if web_results:
                web_context = "\n\n".join(
                    f"{item.title}\n{item.url}\n{item.snippet}" for item in web_results
                )

        result = generate_answer(question, retrieved, web_context=web_context)
        sources = [
            {
                "source": item.chunk.source,
                "page": item.chunk.page,
                "score": item.score,
                "type": "document",
            }
            for item in retrieved
        ]
        steps = [
            {
                "tool": "DocumentSearch",
                "input": question,
                "observation": step,
            }
            for step in result.trace
        ]
        if result.used_web_fallback:
            steps.append(
                {
                    "tool": "WebSearch",
                    "input": question,
                    "observation": web_context or "No web context returned.",
                }
            )
        return {
            "answer": result.answer,
            "steps": steps,
            "used_web": result.used_web_fallback,
            "sources": sources or result.citations,
        }


def docs_count() -> int:
    try:
        return len(get_indexed_sources())
    except Exception:
        return 0


def chunks_count() -> int:
    try:
        return int(get_chunk_count())
    except Exception:
        return 0


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-logo">
              <div style="font-size:2rem;">🧠</div>
              <div style="font-family:'Space Grotesk';font-weight:700;font-size:1.05rem;">Open Knowledge Assistant</div>
              <div class="muted" style="font-size:0.82rem;">Agentic RAG · Gemini · FAISS</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<h3>Navigation</h3>", unsafe_allow_html=True)
        kb_active = st.session_state.page == "knowledge"
        chat_active = st.session_state.page == "chat"
        if st.button(("● " if kb_active else "") + "📁 Knowledge Base", use_container_width=True):
            st.session_state.page = "knowledge"
            st.rerun()
        if st.button(("● " if chat_active else "") + "💬 Chat Assistant", use_container_width=True):
            st.session_state.page = "chat"
            st.rerun()

        if index_exists():
            st.markdown(
                f"""
                <div class="quick-stat">
                    📄 {docs_count()} docs · 🧩 {chunks_count()} chunks
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("<h3>Settings</h3>", unsafe_allow_html=True)
        st.session_state.web_fallback = st.toggle(
            "🌐 Enable Web Fallback",
            value=st.session_state.web_fallback,
        )
        new_top_k = st.slider(
            "Retrieved chunks (top-k)",
            min_value=3,
            max_value=10,
            value=st.session_state.top_k,
        )
        if new_top_k != st.session_state.top_k:
            st.session_state.top_k = new_top_k
            try:
                import retriever

                retriever.TOP_K = new_top_k
            except Exception:
                pass

        st.markdown("<div style='height:120px;'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="muted" style="font-size:0.78rem;">
                Built with LangChain · Streamlit · Gemini<br/>
                Version: v1.0.0
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_stat_card(icon: str, label: str, value: str, color_class: str) -> None:
    st.markdown(
        f"""
        <div class="stat-card {color_class}">
            <div style="font-size:1.6rem;">{icon}</div>
            <div class="stat-value">{escape(value)}</div>
            <div class="stat-label">{escape(label)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_knowledge_page() -> None:
    st.markdown(
        """
        <div class="hero">
            <p class="hero-title">Open Knowledge Assistant</p>
            <div class="hero-subtitle">
                Upload documents, build a semantic knowledge base, and get cited answers from your PDFs.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        render_stat_card("📄", "Total PDFs indexed", str(docs_count()), "stat-blue")
    with c2:
        render_stat_card("🧩", "Total chunks in index", str(chunks_count()), "stat-green")
    with c3:
        ready = index_exists()
        status = "Ready" if ready else "Empty"
        badge = "badge-ready" if ready else "badge-empty"
        st.markdown(
            f"""
            <div class="stat-card stat-red">
                <div style="font-size:1.6rem;">{"✅" if ready else "⚠️"}</div>
                <div class="stat-value"><span class="badge {badge}">{status}</span></div>
                <div class="stat-label">Index status</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br/>", unsafe_allow_html=True)
    left, right = st.columns([1.65, 1])

    with left:
        st.markdown("<h2>Build Knowledge Base</h2>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="upload-zone">
                <div style="font-size:2rem;">⬆️</div>
                <div style="font-family:'Space Grotesk';font-size:1.2rem;font-weight:700;">Upload PDF collection</div>
                <div class="muted">Supported: Research papers, reports, policy documents, whitepapers</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_files = st.file_uploader(
            "Drag and drop PDF files here, or click to browse",
            type=["pdf"],
            accept_multiple_files=True,
            help="Supported: Research papers, reports, policy documents, whitepapers",
        )

        if st.button("Index Documents", type="primary", use_container_width=True, disabled=not uploaded_files):
            try:
                progress = st.progress(0)
                status = st.empty()
                status.info("Parsing → Chunking → Embedding")
                progress.progress(20)
                with st.spinner("Parsing → Chunking → Embedding"):
                    added_chunks = build_index(uploaded_files)
                    progress.progress(72)
                    reload_resources()
                    st.session_state.agent = create_agent()
                    progress.progress(100)
                st.success(f"Indexed successfully. Added {added_chunks or chunks_count()} chunks.")
                st.session_state.page = "chat"
                st.rerun()
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

    with right:
        st.markdown("<h2>Indexed Documents</h2>", unsafe_allow_html=True)
        sources = get_indexed_sources()
        if sources:
            for filename in sources:
                safe_name = escape(str(filename))
                st.markdown(
                    f"""
                    <div class="doc-card">
                        <div class="doc-name">📄 <strong title="{safe_name}">{safe_name}</strong></div>
                        <span class="badge badge-doc">Indexed</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                """
                <div class="empty-state">
                    <div style="font-size:3rem;">📭</div>
                    <h3>Your knowledge base is empty</h3>
                    <div class="muted">Upload PDF files using the panel on the left to get started.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br/>", unsafe_allow_html=True)
        if st.button("Clear All Documents", use_container_width=True):
            st.session_state.confirm_clear = True
        if st.session_state.confirm_clear:
            st.warning("Are you sure? This cannot be undone.")
            yes, no = st.columns(2)
            with yes:
                if st.button("Yes, clear everything", type="primary", use_container_width=True):
                    try:
                        clear_index()
                        st.session_state.confirm_clear = False
                        st.success("Knowledge base cleared.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Unable to clear documents: {exc}")
            with no:
                if st.button("Cancel", use_container_width=True):
                    st.session_state.confirm_clear = False
                    st.rerun()

    st.markdown(
        """
        <div class="how-strip">
            <h2 style="margin-top:0;">How it works</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s1, arrow1, s2, arrow2, s3 = st.columns([1, 0.12, 1, 0.12, 1])
    with s1:
        render_step("📚", "Upload PDFs", "Add papers, reports, policies, and whitepapers.")
    with arrow1:
        st.markdown("<div style='font-size:2rem;text-align:center;margin-top:54px;'>→</div>", unsafe_allow_html=True)
    with s2:
        render_step("💬", "Ask Questions", "Use natural language to query the knowledge base.")
    with arrow2:
        st.markdown("<div style='font-size:2rem;text-align:center;margin-top:54px;'>→</div>", unsafe_allow_html=True)
    with s3:
        render_step("✅", "Get Cited Answers", "Receive grounded answers with source and page citations.")


def render_step(icon: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="step-card">
            <div style="font-size:2.4rem;">{icon}</div>
            <h3>{escape(title)}</h3>
            <div class="muted">{escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_message(message: dict[str, Any]) -> None:
    role = message.get("role")
    content = escape(str(message.get("content", ""))).replace("\n", "<br/>")
    if role == "user":
        _, right = st.columns([1, 2])
        with right:
            st.markdown(
                f"""
                <div class="chat-msg user-msg">
                    <strong>👤 You</strong><br/>{content}
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        used_web = bool(message.get("used_web"))
        badge = (
            '<span class="badge badge-web">🌐 Web search used</span>'
            if used_web
            else '<span class="badge badge-doc">📄 From documents</span>'
        )
        st.markdown(
            f"""
            <div class="chat-msg assistant-msg">
                <strong>🤖 Assistant</strong><br/><br/>
                {content}<br/><br/>
                {badge}
            </div>
            """,
            unsafe_allow_html=True,
        )


def normalize_source(source: Any) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    text = str(source)
    page = ""
    if "page" in text.lower():
        parts = text.rsplit("page", 1)
        filename = parts[0].rstrip(" ,")
        page = parts[1].strip()
    else:
        filename = text
    return {"source": filename, "page": page, "type": "document"}


def render_citations() -> None:
    st.markdown("<h3>📄 Source Citations</h3>", unsafe_allow_html=True)
    if not st.session_state.last_sources:
        st.markdown('<div class="muted">Citations appear here after a query.</div>', unsafe_allow_html=True)
        return

    for raw_source in st.session_state.last_sources:
        source = normalize_source(raw_source)
        source_type = str(source.get("type", "document")).lower()
        filename = escape(str(source.get("source") or source.get("url") or "Unknown source"))
        page = source.get("page")
        score = source.get("score")

        if source_type == "web" or filename.lower() == "web":
            st.markdown(
                f"""
                <div class="citation-web">
                    🌐 <strong>{filename}</strong><br/>
                    <span class="muted">{escape(str(source.get("url", "")))}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            score_text = f"<div class='muted'>Relevance score: {float(score):.3f}</div>" if score is not None else ""
            page_badge = f'<span class="badge badge-page">Page {escape(str(page))}</span>' if page else ""
            st.markdown(
                f"""
                <div class="citation-doc">
                    📄 <strong>{filename}</strong>
                    {page_badge}
                    {score_text}
                </div>
                """,
                unsafe_allow_html=True,
            )


def normalize_step(step: Any, number: int) -> dict[str, str]:
    if isinstance(step, dict):
        tool = str(step.get("tool") or step.get("action") or "DocumentSearch")
        step_input = str(step.get("input") or step.get("query") or "")
        observation = str(step.get("observation") or step.get("output") or step)
    else:
        text = str(step)
        tool = "WebSearch" if "web" in text.lower() else "DocumentSearch"
        step_input = ""
        observation = text
    if len(observation) > 300:
        observation = observation[:300] + "... [truncated]"
    return {"tool": tool, "input": step_input, "observation": observation, "number": str(number)}


def render_trace() -> None:
    with st.expander("🔍 Reasoning Trace", expanded=False):
        if not st.session_state.last_steps:
            st.markdown('<div class="muted">Reasoning trace appears here after a query.</div>', unsafe_allow_html=True)
            return
        for idx, raw_step in enumerate(st.session_state.last_steps, start=1):
            step = normalize_step(raw_step, idx)
            is_web = "web" in step["tool"].lower()
            card_class = "trace-card trace-web" if is_web else "trace-card"
            st.markdown(
                f"""
                <div class="{card_class}">
                    <strong>Step {idx}: {escape(step["tool"])}</strong><br/>
                    Input: {escape(step["input"])}<br/>
                    Observation: {escape(step["observation"])}
                </div>
                """,
                unsafe_allow_html=True,
            )


def process_question(question: str) -> None:
    st.session_state.chat_history.append({"role": "user", "content": question})
    try:
        ensure_agent()
        with st.status("Searching documents…", expanded=True) as status:
            status.update(label="Reasoning across sources…")
            result = run_agent(st.session_state.agent, question)
            status.update(label="Composing cited answer…", state="complete")

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": result.get("answer", "No answer returned."),
                "used_web": result.get("used_web", False),
            }
        )
        st.session_state.last_sources = result.get("sources", [])
        st.session_state.last_steps = result.get("steps", [])
        st.session_state.last_used_web = result.get("used_web", False)
        st.rerun()
    except Exception as exc:
        st.error(f"Agent failed while answering: {exc}")


def render_chat_page() -> None:
    st.markdown(
        f"""
        <div class="hero" style="padding:18px 24px;">
            <span class="muted">Chat Assistant</span>
            <span style="float:right;" class="badge badge-doc">📄 {docs_count()} indexed docs</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not index_exists():
        st.markdown(
            """
            <div class="alert-card">
                <div style="font-size:3rem;">⚠️</div>
                <h2>No documents indexed yet</h2>
                <div class="muted">Build your knowledge base before asking grounded document questions.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Go to Knowledge Base →", type="primary", use_container_width=True):
            st.session_state.page = "knowledge"
            st.rerun()
        st.stop()

    left, right = st.columns([3, 2])
    with left:
        st.markdown("<h2>Conversation</h2>", unsafe_allow_html=True)
        chat_box = st.container()
        with chat_box:
            if st.session_state.chat_history:
                for message in st.session_state.chat_history:
                    render_message(message)
            else:
                st.markdown(
                    """
                    <div class="empty-state">
                        <div style="font-size:3rem;">💡</div>
                        <h3>Ask your first question</h3>
                        <div class="muted">Try one of these examples or type your own question below.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                examples = [
                    "What are the main findings of this paper?",
                    "Summarize the key recommendations",
                    "What methodology was used?",
                ]
                for example in examples:
                    if st.button(example, use_container_width=True):
                        st.session_state.pending_query = example
                        st.rerun()

        submitted = st.chat_input("Ask anything about your documents…")
        question = st.session_state.pop("pending_query", "") or submitted
        if question:
            process_question(question)

    with right:
        if st.session_state.chat_history:
            render_citations()
            render_trace()
        else:
            st.markdown(
                """
                <div class="empty-state">
                    <div style="font-size:3rem;">🧭</div>
                    <h3>Details panel</h3>
                    <div class="muted">Citations and reasoning trace will appear here after your first answer.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


init_state()
inject_css()
render_sidebar()

if st.session_state.page == "knowledge":
    render_knowledge_page()
else:
    render_chat_page()
