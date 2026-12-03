"""
FormFix AI — Smart Government Form Assistant
Apple-inspired modern conversational AI assistant.
Focusing on simplicity, calm elegance, soft rounded surfaces, and clear typography.
"""

import os
import html
import logging
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st

# Load environment variables
load_dotenv()

# Page configuration with clean menu options
st.set_page_config(
    page_title="FormFix AI — Smart Government Form Assistant",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": None,
    },
)

# Apple-inspired Calm Design System CSS - Dark Mode
CUSTOM_CSS = """
<style>
    /* Design Tokens - Dark Theme */
    :root {
        --bg-canvas: #0F1413;
        --bg-surface: #18201E;
        --bg-sidebar: #131918;
        --bg-subtle: #202927;
        --bg-sage: #1A2823;
        --accent-emerald: #1EB88E;
        --accent-emerald-hover: #22CCA0;
        --accent-emerald-tint: rgba(30, 184, 142, 0.15);
        --accent-emerald-light: rgba(30, 184, 142, 0.08);
        --text-primary: #F1F5F3;
        --text-secondary: #9EAEA8;
        --text-tertiary: #6C7D77;
        --border-main: rgba(255, 255, 255, 0.09);
        --border-subtle: rgba(255, 255, 255, 0.05);
        --border-focus: rgba(30, 184, 142, 0.5);
        --radius-sm: 10px;
        --radius-md: 16px;
        --radius-lg: 22px;
        --radius-pill: 9999px;
        --shadow-soft: 0 2px 10px rgba(0, 0, 0, 0.25), 0 1px 3px rgba(0, 0, 0, 0.3);
        --shadow-card: 0 4px 20px -2px rgba(0, 0, 0, 0.35), 0 2px 6px -1px rgba(0, 0, 0, 0.2);
        --shadow-float: 0 10px 30px -4px rgba(0, 0, 0, 0.5), 0 4px 12px rgba(0, 0, 0, 0.3);
        --shadow-glow: 0 0 0 3px rgba(30, 184, 142, 0.22), 0 4px 16px rgba(30, 184, 142, 0.1);
    }

    /* Base Reset & Typography */
    html, body, [data-testid="stAppViewContainer"], .stApp {
        background-color: var(--bg-canvas) !important;
        color: var(--text-primary) !important;
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Segoe UI", Roboto, "Helvetica Neue", sans-serif !important;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
        letter-spacing: -0.012em;
    }

    /* Target and hide Deploy button, main menu, and footer specifically */
    #MainMenu, [data-testid="stMainMenu"], .stMainMenu {
        visibility: hidden !important;
        display: none !important;
    }
    footer, [data-testid="stFooter"], .stFooter {
        visibility: hidden !important;
        display: none !important;
    }
    [data-testid="stDeployButton"], .stDeployButton, [data-testid="stToolbarActions"], button[kind="header"] {
        display: none !important;
        visibility: hidden !important;
    }

    /* Header Container - Preserves Sidebar Toggle smoothly */
    header[data-testid="stHeader"] {
        background: transparent !important;
        z-index: 99 !important;
    }
    [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {
        display: flex !important;
        visibility: visible !important;
        color: var(--accent-emerald) !important;
        background: rgba(24, 32, 30, 0.85) !important;
        backdrop-filter: blur(12px) !important;
        border-radius: var(--radius-sm) !important;
        border: 1px solid var(--border-main) !important;
    }

    /* Main Centered Chat Container with generous bottom buffer */
    .block-container {
        max-width: 760px !important;
        padding-top: 1rem !important;
        padding-bottom: 9.5rem !important;
        margin-left: auto !important;
        margin-right: auto !important;
    }

    /* Apple-Style Sleek Sidebar - Dark */
    [data-testid="stSidebar"] {
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--border-main) !important;
        box-shadow: none !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.25rem !important;
        padding-left: 1.1rem !important;
        padding-right: 1.1rem !important;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] h5,
    [data-testid="stSidebar"] h6 {
        color: var(--text-primary) !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        margin-top: 0.75rem !important;
        margin-bottom: 0.35rem !important;
        letter-spacing: -0.015em !important;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {
        color: var(--text-secondary) !important;
        font-size: 0.85rem !important;
    }

    /* Wordmark Branding in Sidebar */
    .brand-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 1.25rem;
        padding-bottom: 0.9rem;
        border-bottom: 1px solid var(--border-subtle);
    }
    .brand-icon {
        width: 34px;
        height: 34px;
        background: linear-gradient(135deg, #1EB88E 0%, #136F58 100%);
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #FFFFFF;
        font-size: 1.1rem;
        box-shadow: 0 4px 10px rgba(30, 184, 142, 0.25);
    }
    .brand-title {
        font-size: 1.18rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.03em;
        line-height: 1;
    }
    .brand-tag {
        font-size: 0.65rem;
        font-weight: 600;
        background-color: var(--accent-emerald-tint);
        color: var(--accent-emerald);
        padding: 3px 8px;
        border-radius: var(--radius-pill);
        letter-spacing: 0.03em;
        margin-left: 6px;
    }

    /* New Chat Pill Button */
    div[data-testid="stButton"].new-chat-container button {
        width: 100% !important;
        background-color: var(--bg-surface) !important;
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-main) !important;
        color: var(--text-primary) !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
        border-radius: var(--radius-pill) !important;
        padding: 0.6rem 1rem !important;
        box-shadow: var(--shadow-soft) !important;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 8px !important;
    }
    div[data-testid="stButton"].new-chat-container button:hover {
        border-color: var(--accent-emerald) !important;
        background-color: var(--bg-subtle) !important;
        background: var(--bg-subtle) !important;
        color: var(--accent-emerald) !important;
        box-shadow: var(--shadow-card) !important;
        transform: translateY(-1px) !important;
    }

    /* Segmented Control / Radio Pill styling */
    div[data-testid="stSegmentedControl"] {
        border-radius: var(--radius-pill) !important;
        background-color: var(--bg-subtle) !important;
        padding: 3px !important;
    }

    /* Recent Chat Items */
    .recent-prompt-btn button {
        width: 100% !important;
        background: transparent !important;
        border: none !important;
        text-align: left !important;
        padding: 0.42rem 0.65rem !important;
        border-radius: var(--radius-sm) !important;
        color: var(--text-secondary) !important;
        font-size: 0.83rem !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        transition: all 0.15s ease !important;
        justify-content: flex-start !important;
    }
    .recent-prompt-btn button:hover {
        background-color: var(--bg-subtle) !important;
        color: var(--text-primary) !important;
    }

    /* Apple-Style Minimal Expander in Sidebar */
    [data-testid="stSidebar"] [data-testid="stExpander"] {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-main) !important;
        border-radius: var(--radius-md) !important;
        box-shadow: var(--shadow-soft) !important;
        margin-top: 0.4rem !important;
        margin-bottom: 0.6rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary {
        background-color: var(--bg-surface) !important;
        border-radius: var(--radius-md) !important;
        padding: 0.6rem 0.9rem !important;
    }

    /* Subtle Civic Demonstration Notice Bar */
    .apple-notice-bar {
        display: flex;
        align-items: center;
        gap: 8px;
        background: rgba(24, 32, 30, 0.85);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--border-main);
        border-radius: var(--radius-pill);
        padding: 0.45rem 1rem;
        margin-bottom: 1.25rem;
        font-size: 0.78rem;
        color: var(--text-secondary);
        box-shadow: var(--shadow-soft);
    }
    .apple-notice-bar strong {
        color: var(--text-primary);
    }

    /* Hero Section - Refined, Compact, Elegant */
    .hero-container {
        text-align: center;
        padding: 1.4rem 1rem 1.2rem 1rem;
    }
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background-color: var(--accent-emerald-tint);
        border: 1px solid rgba(30, 184, 142, 0.25);
        color: var(--accent-emerald);
        font-size: 0.74rem;
        font-weight: 600;
        padding: 4px 13px;
        border-radius: var(--radius-pill);
        letter-spacing: 0.02em;
        margin-bottom: 0.8rem;
    }
    .badge-dot {
        width: 6px;
        height: 6px;
        background-color: var(--accent-emerald);
        border-radius: 50%;
        display: inline-block;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.035em;
        line-height: 1.2;
        margin-bottom: 0.45rem;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: var(--text-secondary);
        max-width: 540px;
        margin: 0 auto 1.3rem auto;
        line-height: 1.55;
        font-weight: 400;
    }

    /* Smart Suggestion Cards - Dark Surface Cards */
    div[data-testid="stButton"].suggestion-card button {
        width: 100% !important;
        background-color: var(--bg-surface) !important;
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-main) !important;
        border-radius: var(--radius-lg) !important;
        padding: 1.1rem 1.25rem !important;
        text-align: left !important;
        min-height: 102px !important;
        box-shadow: var(--shadow-soft) !important;
        transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1) !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: flex-start !important;
        align-items: flex-start !important;
    }
    div[data-testid="stButton"].suggestion-card button:hover {
        border-color: rgba(30, 184, 142, 0.4) !important;
        box-shadow: var(--shadow-float) !important;
        transform: translateY(-2px) !important;
        background-color: var(--bg-subtle) !important;
        background: var(--bg-subtle) !important;
    }
    div[data-testid="stButton"].suggestion-card button p,
    div[data-testid="stButton"].suggestion-card button span {
        margin: 0 !important;
        text-align: left !important;
        color: var(--text-secondary) !important;
        font-size: 0.85rem !important;
        line-height: 1.45 !important;
    }
    div[data-testid="stButton"].suggestion-card button strong {
        color: var(--accent-emerald) !important;
        font-size: 0.98rem !important;
        font-weight: 600 !important;
        display: block !important;
        margin-bottom: 0.22rem !important;
    }

    /* Conversational Chat Messages - Dark Bubbles */
    [data-testid="stChatMessage"] {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-main) !important;
        border-radius: var(--radius-lg) !important;
        padding: 1.25rem 1.45rem !important;
        margin-bottom: 1.15rem !important;
        box-shadow: var(--shadow-card) !important;
    }
    /* User Message: Deep Tinted Dark Bubble */
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background-color: #172B24 !important;
        border-color: rgba(30, 184, 142, 0.25) !important;
        border-radius: 20px !important;
    }
    [data-testid="stChatMessage"],
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] span,
    [data-testid="stChatMessage"] div,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] ol,
    [data-testid="stChatMessage"] ul {
        color: var(--text-primary) !important;
        font-size: 0.95rem !important;
        line-height: 1.65 !important;
    }
    [data-testid="stChatMessage"] strong,
    [data-testid="stChatMessage"] b {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    [data-testid="stChatMessage"] h1,
    [data-testid="stChatMessage"] h2,
    [data-testid="stChatMessage"] h3 {
        color: var(--accent-emerald) !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
        letter-spacing: -0.02em !important;
        margin-top: 1.1rem !important;
        margin-bottom: 0.45rem !important;
        padding-bottom: 0.25rem !important;
        border-bottom: 1px solid rgba(30, 184, 142, 0.18) !important;
    }
    [data-testid="stChatMessage"] h4 {
        color: var(--text-primary) !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        letter-spacing: -0.015em !important;
        margin-top: 0.8rem !important;
        margin-bottom: 0.3rem !important;
    }
    [data-testid="stChatMessage"] ol,
    [data-testid="stChatMessage"] ul {
        padding-left: 1.35rem !important;
        margin-top: 0.4rem !important;
        margin-bottom: 0.85rem !important;
    }
    [data-testid="stChatMessage"] li {
        margin-bottom: 0.4rem !important;
        line-height: 1.6 !important;
    }
    [data-testid="stChatMessage"] li strong {
        color: var(--accent-emerald) !important;
    }
    /* Highlighted Warnings and Tip Callouts - Dark Mode */
    [data-testid="stChatMessage"] blockquote {
        background-color: #141C1A !important;
        border-left: 4px solid var(--accent-emerald) !important;
        border-radius: 4px 10px 10px 4px !important;
        padding: 0.65rem 1rem !important;
        margin: 0.85rem 0 !important;
        color: var(--text-primary) !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.2) !important;
    }
    [data-testid="stChatMessage"] blockquote p,
    [data-testid="stChatMessage"] blockquote span {
        font-size: 0.88rem !important;
        line-height: 1.55 !important;
        color: var(--text-primary) !important;
        margin: 0 !important;
    }
    [data-testid="stChatMessage"] blockquote strong {
        color: #FBBF24 !important; /* glowing amber for alert titles */
    }

    /* Clean Grounded Evidence Expander - Dark Mode */
    [data-testid="stExpander"],
    details {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-main) !important;
        border-radius: var(--radius-md) !important;
        margin-top: 0.6rem !important;
        margin-bottom: 0.75rem !important;
        box-shadow: var(--shadow-soft) !important;
    }
    [data-testid="stExpander"] summary,
    details summary {
        background-color: var(--bg-subtle) !important;
        color: var(--text-primary) !important;
        border-radius: var(--radius-md) !important;
        padding: 0.65rem 1rem !important;
    }
    [data-testid="stExpander"] summary * {
        color: var(--text-primary) !important;
        font-weight: 600 !important;
        font-size: 0.87rem !important;
    }
    [data-testid="stExpander"] summary svg {
        fill: var(--accent-emerald) !important;
        stroke: var(--accent-emerald) !important;
    }

    /* Verifiable Source Citation Cards - Dark UI */
    .source-panel {
        margin-top: 0.5rem;
    }
    .source-item {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-main);
        border-radius: var(--radius-sm);
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.75rem;
        font-size: 0.85rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.2);
    }
    .source-header-row {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 0.45rem;
    }
    .citation-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        background: var(--accent-emerald);
        color: #0F1413 !important;
        font-weight: 700;
        font-size: 0.75rem;
        padding: 2px 7px;
        border-radius: 6px;
        letter-spacing: -0.01em;
    }
    .source-tag {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        background-color: var(--accent-emerald-tint);
        color: var(--accent-emerald) !important;
        font-weight: 600;
        font-size: 0.74rem;
        padding: 2px 8px;
        border-radius: var(--radius-pill);
    }
    .citation-location-pill {
        display: inline-flex;
        align-items: center;
        gap: 3px;
        background: var(--bg-subtle);
        color: var(--text-secondary) !important;
        font-weight: 600;
        font-size: 0.73rem;
        padding: 2px 8px;
        border-radius: 6px;
        border: 1px solid var(--border-subtle);
    }
    .source-score-pill {
        display: inline-flex;
        align-items: center;
        background: var(--bg-subtle);
        color: var(--text-secondary) !important;
        font-size: 0.7rem;
        font-weight: 500;
        padding: 2px 6px;
        border-radius: 4px;
        margin-left: auto;
    }
    .source-meta {
        font-size: 0.82rem;
        color: var(--text-secondary);
        margin-bottom: 0.35rem;
        line-height: 1.4;
    }
    .source-excerpt-title {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-tertiary);
        margin-top: 0.45rem;
        margin-bottom: 0.2rem;
    }
    .source-quote {
        font-size: 0.84rem;
        color: #D3DFDB !important;
        line-height: 1.5;
        border-left: 3px solid var(--accent-emerald);
        background: #111716 !important;
        padding: 0.55rem 0.85rem;
        border-radius: 0 6px 6px 0;
        margin-top: 0.25rem;
        white-space: pre-line;
    }

    /* Fixed Bottom Chat Composer - Dark Glassmorphism */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {
        background: rgba(15, 20, 19, 0.90) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        border-top: 1px solid var(--border-subtle) !important;
    }
    [data-testid="stChatInput"] {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-main) !important;
        border-radius: 22px !important;
        box-shadow: 0 4px 22px rgba(0, 0, 0, 0.3) !important;
        padding: 4px 10px !important;
        transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1) !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: var(--accent-emerald) !important;
        box-shadow: var(--shadow-glow) !important;
    }
    [data-testid="stChatInput"] textarea {
        color: var(--text-primary) !important;
        background-color: transparent !important;
        font-size: 0.94rem !important;
    }
    [data-testid="stChatInput"] button svg {
        fill: var(--accent-emerald) !important;
    }

    /* Minimal Civic Footer */
    .civic-footer {
        text-align: center;
        font-size: 0.74rem;
        color: var(--text-tertiary);
        margin-top: 2.8rem;
        padding-top: 1.1rem;
        border-top: 1px solid var(--border-subtle);
        line-height: 1.6;
    }

    /* Responsive Adjustments */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 0.75rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
        }
        .hero-title {
            font-size: 1.75rem !important;
        }
        .hero-subtitle {
            font-size: 0.92rem !important;
        }
        div[data-testid="stButton"].suggestion-card button {
            min-height: auto !important;
            padding: 0.85rem !important;
        }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Lazy import backend components to preserve full pipeline functionality
try:
    from rag import FormFixRAG, is_malayalam_text
    from ingest import (
        reindex_knowledge_base,
        DEFAULT_KB_DIR,
        DEFAULT_PERSIST_DIR,
    )
except ImportError as e:
    st.error(f"Error loading system dependencies: {e}. Please ensure all packages from requirements.txt are installed.")
    st.stop()


# Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

if "recent_chats" not in st.session_state:
    st.session_state.recent_chats = []

if "language_code" not in st.session_state:
    st.session_state.language_code = "en"

if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = FormFixRAG()

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# -----------------------------------------------------------------------------
# SIDEBAR NAVIGATION (Apple-like Simplicity & Minimal Clutter)
# -----------------------------------------------------------------------------
with st.sidebar:
    # 1. Wordmark Header
    st.markdown(
        """
        <div class="brand-header">
            <div class="brand-icon">🏛️</div>
            <div>
                <span class="brand-title">FormFix</span>
                <span class="brand-tag">AI</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. New Conversation Primary Action Button
    st.markdown('<div class="new-chat-container">', unsafe_allow_html=True)
    if st.button("＋  New Conversation", use_container_width=True, key="btn_new_chat"):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # 3. Language Selector Toggle (Segmented control)
    current_lang_default = "English" if st.session_state.get("language_code", "en") == "en" else "മലയാളം"
    selected_lang = st.segmented_control(
        "Interface Language",
        options=["English", "മലയാളം"],
        default=current_lang_default,
        label_visibility="collapsed",
    )
    if selected_lang is None:
        selected_lang = current_lang_default
    is_malayalam = (selected_lang == "മലയാളം")
    st.session_state.language_code = "ml" if is_malayalam else "en"

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # 4. Recent Inquiries (Session History)
    st.markdown("##### " + ("സമീപകാല ചോദ്യങ്ങൾ" if is_malayalam else "Recent Inquiries"))
    if st.session_state.recent_chats:
        for idx, q in enumerate(reversed(st.session_state.recent_chats[-5:])):
            preview = q[:32] + ("..." if len(q) > 32 else "")
            st.markdown('<div class="recent-prompt-btn">', unsafe_allow_html=True)
            if st.button(f"💬 {preview}", key=f"rec_{idx}_{hash(q)}", use_container_width=True, help=q):
                st.session_state.pending_prompt = q
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.caption("ചോദ്യങ്ങൾ ഇവിടെ രേഖപ്പെടുത്തും." if is_malayalam else "Your queries this session will appear here.")

    st.markdown("---")

    # 5. Collapsible Knowledge Base Section
    kb_label = "📂  റഫറൻസ് രേഖകൾ (Knowledge Base)" if is_malayalam else "📂  Knowledge Base"
    with st.expander(kb_label, expanded=False):
        kb_path = Path(DEFAULT_KB_DIR)
        kb_path.mkdir(parents=True, exist_ok=True)
        existing_files = [f for f in kb_path.iterdir() if f.suffix.lower() in [".txt", ".pdf", ".docx"]]

        st.caption(f"**{len(existing_files)}** " + ("രേഖകൾ നിലവിൽ ലഭ്യമാണ്." if is_malayalam else "reference documents indexed."))

        # Drag-and-drop file uploader
        uploaded_files = st.file_uploader(
            "Upload guidelines / forms:" if not is_malayalam else "പുതിയ രേഖകൾ അപ്‌ലോഡ് ചെയ്യുക:",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            help="Supported formats: PDF, DOCX, TXT.",
        )

        if uploaded_files:
            if st.button("Save & Index Documents" if not is_malayalam else "രേഖകൾ ഇൻഡെക്സ് ചെയ്യുക", use_container_width=True):
                with st.spinner("Processing & indexing into vector store..."):
                    saved_count = 0
                    for uf in uploaded_files:
                        dest = kb_path / uf.name
                        with open(dest, "wb") as buffer:
                            buffer.write(uf.getbuffer())
                        saved_count += 1

                    docs_count, chunks_count = reindex_knowledge_base()
                    st.session_state.rag_engine = FormFixRAG()
                    st.success(f"Added {saved_count} file(s)! Indexed {chunks_count} chunks.")
                    st.rerun()

        if st.button("Re-sync Vector Index" if not is_malayalam else "സൂചിക പുതുക്കുക (Re-sync)", use_container_width=True):
            with st.spinner("Re-embedding documents..."):
                docs_count, chunks_count = reindex_knowledge_base()
                st.session_state.rag_engine = FormFixRAG()
                st.success(f"Indexed {docs_count} files ({chunks_count} chunks).")

        if existing_files:
            st.markdown("<div style='font-size: 0.8rem; font-weight: 600; margin-top: 8px;'>Active Documents:</div>", unsafe_allow_html=True)
            for f in sorted(existing_files, key=lambda x: x.name):
                st.markdown(f"<div style='font-size: 0.76rem; color: #586561;'>• <code>{f.name}</code></div>", unsafe_allow_html=True)

    # 6. Collapsible About FormFix
    about_label = "ℹ️  FormFix-നെ കുറിച്ച്" if is_malayalam else "ℹ️  About FormFix"
    with st.expander(about_label, expanded=False):
        if is_malayalam:
            st.markdown(
                """
                **FormFix AI** ഇന്ത്യൻ പൗരന്മാർക്ക് സർക്കാർ അപേക്ഷാ ഫോമുകൾ, ആവശ്യമായ രേഖകൾ, നടപടിക്രമങ്ങൾ എന്നിവ ലളിതമായി മനസ്സിലാക്കാൻ സഹായിക്കുന്ന ഒരു സിവിക് ടെക്നോളജി അസിസ്റ്റന്റാണ്.

                - **രേഖകളിൽ മാത്രം അധിഷ്ഠിതം:** മറുപടികൾ ലഭ്യമായ റഫറൻസ് രേഖകളിൽ നിന്നുള്ള വസ്തുതകൾ മാത്രം അടിസ്ഥാനമാക്കിയുള്ളതാണ്.
                - **ദ്വിഭാഷാ പിന്തുണ:** ഇംഗ്ലീഷിലും മലയാളത്തിലും ചോദിക്കാം.
                """
            )
        else:
            st.markdown(
                """
                **FormFix AI** is a civic technology platform that helps citizens navigate government applications, document checklists, and eligibility requirements without administrative friction.

                - **Document Grounded:** Answers are synthesized exclusively from verified reference documents.
                - **Bilingual Interface:** Natural support for inquiries in English and Malayalam.
                - **Private & Local:** Semantic retrieval operates locally with zero credentials exposed.
                """
            )


# -----------------------------------------------------------------------------
# MAIN CONVERSATIONAL WORKSPACE
# -----------------------------------------------------------------------------

# Friendly configuration notice if API key is not present in .env
if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    st.markdown(
        """
        <div class="apple-notice-bar">
            <span>⚠️</span>
            <span><strong>Configuration Note:</strong> Gemini API Key is missing from <code>.env</code>. Document retrieval remains functional; add <code>GEMINI_API_KEY</code> for AI answers.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 1. Subtle Civic Advisory Notice Bar
st.markdown(
    """
    <div class="apple-notice-bar">
        <span>🏛️</span>
        <span><strong>Civic Demonstration Notice:</strong> Procedural guidance is illustrative sample data. For statutory filings, verify rules directly on official portals (e-District, Passport Seva, Parivahan, DigiLocker).</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# 2. Hero & Smart Suggestion Cards (Shown only when conversation is empty)
if not st.session_state.messages:
    hero_badge = "രേഖകളിൽ അധിഷ്ഠിതമായ അസിസ്റ്റന്റ്" if is_malayalam else "Document-grounded assistant"
    hero_title = "സർക്കാർ സേവനങ്ങൾ, ഇനി എളുപ്പത്തിൽ." if is_malayalam else "Government forms, made simpler."
    hero_sub = (
        "ശരിയായ രേഖകൾ കണ്ടെത്തുക, ഔദ്യോഗിക നടപടിക്രമങ്ങൾ മനസ്സിലാക്കുക, വ്യക്തമായ ഉത്തരങ്ങൾ നേടുക."
        if is_malayalam
        else "Clear, factual guidance on required documents, eligibility, and procedures — strictly verified from reference guidelines."
    )

    st.markdown(
        f"""
        <div class="hero-container">
            <div class="hero-badge">
                <span class="badge-dot"></span>
                <span>{hero_badge}</span>
            </div>
            <h1 class="hero-title">{hero_title}</h1>
            <p class="hero-subtitle">{hero_sub}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4 Smart Suggestion Cards (2x2 Grid)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="suggestion-card">', unsafe_allow_html=True)
        if is_malayalam:
            if st.button(
                "📄  **വരുമാന സർട്ടിഫിക്കറ്റ്**\n\nആവശ്യമായ രേഖകൾ, വരുമാന പരിധി & അപേക്ഷാ രീതി",
                key="card_income_ml",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = "കേരള വരുമാന സർട്ടിഫിക്കറ്റിന് എന്തെല്ലാം രേഖകൾ വേണം?"
                st.rerun()
        else:
            if st.button(
                "📄  **Income Certificate**\n\nRequired proofs, eligibility & village office steps",
                key="card_income_en",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = "What documents are needed for Kerala Income Certificate?"
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="suggestion-card">', unsafe_allow_html=True)
        if is_malayalam:
            if st.button(
                "🛂  **പാസ്‌പോർട്ട് നടപടിക്രമങ്ങൾ**\n\nപുതിയ പാസ്‌പോർട്ട് രേഖകൾ, PSK ഷെഡ്യൂൾ & പോലീസ് വെരിഫിക്കേഷൻ",
                key="card_passport_ml",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = "പുതിയ പാസ്‌പോർട്ടിന് അപേക്ഷിക്കാനുള്ള നടപടിക്രമങ്ങൾ എന്തൊക്കെയാണ്?"
                st.rerun()
        else:
            if st.button(
                "🛂  **Passport Application**\n\nFresh application workflow, PSK day guide & police verification",
                key="card_passport_en",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = "What is the step-by-step procedure for a fresh passport?"
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="suggestion-card">', unsafe_allow_html=True)
        if is_malayalam:
            if st.button(
                "🚗  **ഡ്രൈവിംഗ് ലൈസൻസ്**\n\nലേണേഴ്‌സ് നിബന്ധനകൾ, ഫോം 1A മെഡിക്കൽ സർട്ടിഫിക്കറ്റ് & ടെസ്റ്റ്",
                key="card_driving_ml",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = "ലേണേഴ്സ് ലൈസൻസുമായി തനിച്ച് വാഹനം ഓടിക്കാൻ അനുവാദമുണ്ടോ?"
                st.rerun()
        else:
            if st.button(
                "🚗  **Driving Licence**\n\nLearner's permit rules, Form 1A medical cert & test workflow",
                key="card_driving_en",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = "Can I drive alone with a Learner's Driving Licence?"
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="suggestion-card">', unsafe_allow_html=True)
        if is_malayalam:
            if st.button(
                "🔒  **ഡിജിലോക്കർ സാധുത**\n\nഡിജിറ്റൽ രേഖകളുടെ നിയമസാധുത & സർക്കാർ അംഗീകാരം",
                key="card_digilocker_ml",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = "ഡിജിലോക്കറിലെ ഡ്രൈവിംഗ് ലൈസൻസ് ട്രാഫിക് പോലീസ് സ്വീകരിക്കുമോ?"
                st.rerun()
        else:
            if st.button(
                "🔒  **DigiLocker Validity**\n\nLegal acceptance of digital documents & government verification",
                key="card_digilocker_en",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = "Are documents in DigiLocker legally accepted by government authorities?"
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


def render_source_evidence(sources: list, is_malayalam: bool = False):
    """
    Renders verifiable citation evidence cards inside an expandable accordion.
    Displays numbered citation badges ([1], [2]), document filename, exact section or page,
    and verbatim supporting excerpt.
    """
    if not sources:
        return

    sources_title = (
        "📚  തെളിവ് രേഖകൾ (Verifiable Source Evidence)"
        if is_malayalam
        else "📚  Verifiable Source Evidence & Exact Excerpts"
    )

    with st.expander(sources_title, expanded=False):
        st.markdown('<div class="source-panel">', unsafe_allow_html=True)
        for idx, s in enumerate(sources, 1):
            cite_id = s.get("citation_id", idx)
            file_name = html.escape(str(s.get("file_name", "Document")))
            doc_title = html.escape(str(s.get("doc_title", file_name)))
            location = html.escape(
                str(s.get("page_or_section", s.get("location", f"Section {s.get('chunk_index', 0) + 1}")))
            )
            raw_excerpt = str(s.get("excerpt", s.get("snippet", ""))).strip()
            excerpt = html.escape(raw_excerpt)
            score = s.get("score")
            score_pill = ""
            if score is not None and score > 0:
                score_pct = int(round(score * 100))
                score_pill = f'<span class="source-score-pill">Match: {score_pct}%</span>'

            st.markdown(
                f"""
                <div class="source-item">
                    <div class="source-header-row">
                        <span class="citation-badge">[{cite_id}]</span>
                        <span class="source-tag">📄 {file_name}</span>
                        <span class="citation-location-pill">📍 {location}</span>
                        {score_pill}
                    </div>
                    <div class="source-meta"><strong>Document:</strong> {doc_title}</div>
                    <div class="source-excerpt-title">Exact Supporting Excerpt:</div>
                    <div class="source-quote">"{excerpt}"</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)


# 3. Conversational Message Stream
for idx, msg in enumerate(st.session_state.messages):
    is_user = (msg["role"] == "user")
    avatar = "👤" if is_user else "🏛️"

    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

        # Display Verifiable Source Evidence Accordion for assistant responses
        if not is_user and msg.get("sources"):
            render_source_evidence(msg["sources"], is_malayalam)


# 4. Handle Incoming Prompts (Quick Cards or Direct Chat Input)
chat_placeholder = (
    "സർക്കാർ ഫോമുകൾ, രേഖകൾ, നടപടികൾ എന്നിവയെക്കുറിച്ച് ചോദിക്കുക..."
    if is_malayalam
    else "Ask about required documents, eligibility, or procedures (English or മലയാളം)..."
)
prompt_input = st.chat_input(chat_placeholder)

active_prompt = None
if st.session_state.pending_prompt:
    active_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
elif prompt_input:
    active_prompt = prompt_input.strip()


# 5. Execute RAG Query Pipeline
if active_prompt:
    # Record recent inquiry in session history
    if active_prompt not in st.session_state.recent_chats:
        st.session_state.recent_chats.append(active_prompt)

    # Append user question
    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(active_prompt)

    # Generate assistant answer
    with st.chat_message("assistant", avatar="🏛️"):
        spinner_msg = "റഫറൻസ് രേഖകൾ പരിശോധിച്ച് വിവരങ്ങൾ കണ്ടെത്തുന്നു..." if is_malayalam else "Reviewing government guidelines and verifying requirements..."
        with st.spinner(spinner_msg):
            user_lang = st.session_state.get("language_code", "en")
            try:
                result = st.session_state.rag_engine.ask(active_prompt, user_lang=user_lang)
                answer_text = result["answer"]
                sources = result.get("sources", [])
            except Exception as e:
                logging.error(f"Error during RAG execution: {e}", exc_info=True)
                answer_text = (
                    "⚠️ ക്ഷമിക്കണം, മറുപടി തയ്യാറാക്കുന്നതിൽ ഒരു സാങ്കേതിക തടസ്സം നേരിട്ടു. ദയവായി അല്പം കഴിഞ്ഞ് വീണ്ടും ശ്രമിക്കുക."
                    if is_malayalam
                    else "⚠️ An unexpected error occurred while generating the response. Please try again or rephrase your question."
                )
                sources = []

            # Render answer text
            st.markdown(answer_text)

            # Render evidence references
            if sources:
                render_source_evidence(sources, is_malayalam)

            # Persist to message history
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "sources": sources,
                }
            )


# 6. Minimal Civic Footer
st.markdown(
    """
    <div class="civic-footer">
        FormFix AI is an independent civic research and public information assistant.<br>
        All statutory decisions, fee revisions, and official filings remain subject to competent government authority review.
    </div>
    """,
    unsafe_allow_html=True,
)
