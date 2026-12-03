"""Streamlit UI for the manuscript translation project.

This file only draws the screen and keeps state. All the real work lives in src/:
  src/input_handler.py  Step 1 - load + validate the upload
  src/preprocessing.py  Step 2 - clean the image
  src/ocr.py            Step 3 - image -> text
  src/language_id.py    Step 4 - which language is it?
  src/translate.py      Step 5 - text -> English
  src/metrics.py        evaluation scores for your report
"""
from __future__ import annotations

import hashlib
import html
from dataclasses import asdict
from datetime import datetime

import cv2
import numpy as np
import streamlit as st

from src import config
from src.input_handler import InputError, LoadedInput, get_pdf_page_count, load_input
from src.language_id import LANGUAGE_NAMES, detect_language
from src.metrics import score_all
from src.ocr import OcrError, OcrResult, engine_status, run_ocr
from src.postprocessing import PostprocessOptions, postprocess_english
from src.preprocessing import PreprocessOptions, PreprocessResult, preprocess
from src.rag import RagError, answer_question
from src.supabase_store import (
    AuthSession,
    SupabaseError,
    delete_manuscript_session,
    download_image,
    format_timestamp,
    is_configured as supabase_is_configured,
    list_conversations_with_summary,
    list_qa_messages,
    save_manuscript_session,
    save_qa_message,
    sign_in,
    sign_out,
    sign_up,
    upload_image,
)
from src.translate import (TranslationError, TranslationResult, backend_status,
                           translate)
try:
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass
st.set_page_config(page_title="Manuscript Translation & Analysis System", layout="wide")
st.markdown(
    """
    <style>
    /* Global academic palette */
    .stApp {
        background-color: #f6f7fb;
    }
    section[data-testid="stSidebar"] {
        background-color: #eef1f7;
        border-right: 1px solid #dbe1ec;
    }
    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 55%, #4c1d95 100%);
        color: #ffffff;
        padding: 1.75rem 2rem;
        border-radius: 0.85rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(30, 27, 75, 0.14);
    }
    .hero-title {
        font-family: Georgia, "Times New Roman", serif;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        margin: 0 0 0.4rem 0;
        color: #ffffff;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #e0e7ff;
        margin: 0 0 0.9rem 0;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #f8fafc;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        letter-spacing: 0.02em;
    }
    /* Section headers */
    .stApp h2 {
        font-family: Georgia, "Times New Roman", serif;
        color: #1e1b4b;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 0.35rem;
        margin-top: 1.5rem;
        margin-bottom: 0.85rem;
    }
    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 0.65rem;
        padding: 0.75rem 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    /* Translation output card */
    .translation-box {
        background-color: #ffffff;
        color: #111827;
        border: 1px solid #cbd5e1;
        border-left: 5px solid #4f46e5;
        border-radius: 0.65rem;
        padding: 1.15rem 1.35rem;
        font-size: 1.06rem;
        line-height: 1.7;
        white-space: pre-wrap;
        user-select: text;
        -webkit-user-select: text;
        margin-bottom: 0.6rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }
    .translation-box::selection, .translation-box *::selection {
        background-color: #ddd6fe;
        color: #111827;
    }
    [data-testid="stTextArea"] textarea:disabled {
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
        opacity: 1 !important;
        background-color: #f8fafc !important;
    }
    /* Buttons & Expanders */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5 0%, #6d28d9 100%);
        border: none;
        border-radius: 0.5rem;
        font-weight: 600;
        box-shadow: 0 2px 6px rgba(79, 70, 229, 0.25);
    }
    .stButton > button[kind="primary"]:hover {
        filter: brightness(1.06);
    }
    /* Sidebar pipeline status items */
    .step-item {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.35rem 0.6rem;
        margin-bottom: 0.3rem;
        border-radius: 0.45rem;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        font-size: 0.86rem;
    }
    .step-done {
        border-left: 3px solid #059669;
        color: #0f172a;
        font-weight: 600;
    }
    .step-pending {
        border-left: 3px solid #cbd5e1;
        color: #64748b;
    }
    .step-badge-done {
        font-size: 0.72rem;
        color: #065f46;
        background: #d1fae5;
        padding: 0.1rem 0.45rem;
        border-radius: 999px;
    }
    .step-badge-pending {
        font-size: 0.72rem;
        color: #64748b;
        background: #f1f5f9;
        padding: 0.1rem 0.45rem;
        border-radius: 999px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LANG_CHOICES = {
    "Auto (try all three)": None,
    "Kannada (ಕನ್ನಡ)": "kn",
    "Telugu (తెలుగు)": "te",
    "Tamil (தமிழ்)": "ta",
}
BACKEND_LABELS = {
    "auto": "Auto (best available)",
    "gemini": "Gemini (cloud, best quality)",
    "google_web": "Google Translate web endpoint (no key)",
    "dictionary": "Offline glossary (baseline)",
}

if "ocr_text" not in st.session_state:
    st.session_state["ocr_text"] = ""
if "ocr_editor_version" not in st.session_state:
    st.session_state["ocr_editor_version"] = 0
if "ocr_meta" not in st.session_state:
    st.session_state["ocr_meta"] = {}
if "translation" not in st.session_state:
    st.session_state["translation"] = None
if "postprocessed_text" not in st.session_state:
    st.session_state["postprocessed_text"] = ""
if "auth_session" not in st.session_state:
    st.session_state["auth_session"] = None
if "active_session_id" not in st.session_state:
    st.session_state["active_session_id"] = None
if "saved_translation_sig" not in st.session_state:
    st.session_state["saved_translation_sig"] = ""
if "qa_messages" not in st.session_state:
    st.session_state["qa_messages"] = []
if "last_retrieved" not in st.session_state:
    st.session_state["last_retrieved"] = []
if "history_image" not in st.session_state:
    st.session_state["history_image"] = None
if "history_meta" not in st.session_state:
    st.session_state["history_meta"] = None


# ------------------------------------------------------------------ cached work
@st.cache_data(show_spinner=False, max_entries=8)
def cached_load(filename: str, data: bytes, page_index: int) -> LoadedInput:
    return load_input(filename, data, page_index)


@st.cache_data(show_spinner=False, max_entries=2)
def cached_preprocess(image_id: str, options: dict, _image) -> PreprocessResult:
    return preprocess(_image, PreprocessOptions(**options))


@st.cache_data(show_spinner=False, max_entries=12,
               hash_funcs={np.ndarray: lambda a: hashlib.md5(a.tobytes()).hexdigest()})
def cached_ocr(image: np.ndarray, engine: str, lang_hint: str | None,
               variant: str) -> OcrResult:
    return run_ocr(image, engine=engine, language_hint=lang_hint, image_variant=variant)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_translate(text: str, source_lang: str, backend: str) -> TranslationResult:
    return translate(text, source_lang=source_lang, backend=backend)


def to_png_bytes(arr: np.ndarray) -> bytes:
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", arr)
    return buf.tobytes() if ok else b""


# --------------------------------------------------------------------- sidebar
st.sidebar.title("Pipeline Progress")
status_box = st.sidebar.empty()

with st.sidebar.expander("Account & History", expanded=supabase_is_configured() and st.session_state["auth_session"] is None):
    if not supabase_is_configured():
        st.info(
            "Configure `SUPABASE_URL` and `SUPABASE_ANON_KEY` in `.env` and execute `supabase_schema.sql` "
            "to enable user authentication, manuscript storage, and Q&A history."
        )
    else:
        auth_session: AuthSession | None = st.session_state.get("auth_session")
        if auth_session is None:
            tab_in, tab_up = st.tabs(["Sign in", "Sign up"])
            with tab_in:
                with st.form("supabase_signin"):
                    in_email = st.text_input("Email", key="signin_email")
                    in_pass = st.text_input("Password", type="password", key="signin_pass")
                    if st.form_submit_button("Sign in"):
                        try:
                            st.session_state["auth_session"] = sign_in(in_email, in_pass)
                            st.rerun()
                        except SupabaseError as err:
                            st.error(str(err))
            with tab_up:
                with st.form("supabase_signup"):
                    up_email = st.text_input("Email", key="signup_email")
                    up_pass = st.text_input("Password (6+ chars)", type="password", key="signup_pass")
                    if st.form_submit_button("Create account"):
                        try:
                            new_sess, msg = sign_up(up_email, up_pass)
                            if new_sess is not None:
                                st.session_state["auth_session"] = new_sess
                                st.rerun()
                            else:
                                st.success(msg)
                        except SupabaseError as err:
                            st.error(str(err))
        else:
            st.success(f"Signed in as **{auth_session.email}**")
            if st.button("Sign out", key="supabase_signout"):
                sign_out(auth_session)
                st.session_state["auth_session"] = None
                st.session_state["active_session_id"] = None
                st.session_state["qa_messages"] = []
                st.session_state["history_image"] = None
                st.session_state["history_meta"] = None
                st.rerun()

            st.divider()
            st.subheader("Conversation History")
            if st.button("New Conversation", key="new_convo_btn", use_container_width=True):
                st.session_state["active_session_id"] = None
                st.session_state["saved_translation_sig"] = ""
                st.session_state["ocr_text"] = ""
                st.session_state["ocr_meta"] = {}
                st.session_state["translation"] = None
                st.session_state["postprocessed_text"] = ""
                st.session_state["history_image"] = None
                st.session_state["history_meta"] = None
                st.session_state["qa_messages"] = []
                st.session_state["last_retrieved"] = []
                st.session_state["ocr_editor_version"] += 1
                st.rerun()
            try:
                sessions = list_conversations_with_summary(auth_session)
                if not sessions:
                    st.caption("No saved conversations yet.")
                for item in sessions:
                    ts = format_timestamp(item.get("last_activity") or item.get("created_at"))
                    msg_count = item.get("message_count", 0)
                    title = item.get("title") or item.get("filename", "manuscript")
                    sub = f"{msg_count} msg{'s' if msg_count != 1 else ''} · {ts}"
                    c_open, c_del = st.columns([5, 1])
                    if c_open.button(f"{title}\n{sub}", key=f"hist_{item['id']}", use_container_width=True):
                        st.session_state["active_session_id"] = item["id"]
                        st.session_state["ocr_text"] = item.get("ocr_text", "")
                        st.session_state["ocr_editor_version"] += 1
                        st.session_state["translation"] = TranslationResult(
                            text=item.get("translated_text", ""),
                            backend="saved",
                            source_lang=item.get("source_lang", "kn"),
                        )
                        st.session_state["postprocessed_text"] = item.get("postprocessed_text", "")
                        st.session_state["history_meta"] = item
                        st.session_state["history_image"] = download_image(auth_session, item.get("image_path", ""))
                        st.session_state["qa_messages"] = item.get("qa_messages") or list_qa_messages(auth_session, item["id"])
                        st.session_state["last_retrieved"] = []
                        st.rerun()
                    if c_del.button("Del", key=f"del_{item['id']}", help="Delete conversation"):
                        delete_manuscript_session(auth_session, item["id"], item.get("image_path"))
                        if st.session_state.get("active_session_id") == item["id"]:
                            st.session_state["active_session_id"] = None
                            st.session_state["history_meta"] = None
                            st.session_state["history_image"] = None
                            st.session_state["qa_messages"] = []
                        st.rerun()
            except SupabaseError as err:
                st.warning(str(err))

options = PreprocessOptions()

# ------------------------------------------------------------------- main page
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">Handwritten Manuscript Translation &amp; Analysis System</div>
        <div class="hero-sub">End-to-end Indic manuscript digitization, neural &amp; classical OCR, language identification, translation, postprocessing, and retrieval-augmented Q&amp;A.</div>
        <div class="hero-pills">
            <span class="hero-pill">Kannada</span>
            <span class="hero-pill">Telugu</span>
            <span class="hero-pill">Tamil</span>
            <span class="hero-pill">English Postprocessing</span>
            <span class="hero-pill">RAG Assistant</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ======================================================= Step 1: Input
st.header("Step 1 · Manuscript Input")
tab_upload, tab_camera = st.tabs(["Upload File", "Camera Capture"])
with tab_upload:
    uploaded = st.file_uploader(
        "Upload a manuscript image or PDF",
        type=[e.lstrip(".") for e in sorted(config.ALLOWED_EXTENSIONS)],
        help=f"Maximum {config.MAX_FILE_MB} MB.",
    )
with tab_camera:
    photo = st.camera_input("Take a photo of the manuscript")

source = uploaded or photo
loaded: LoadedInput | None = None
image_id = ""
raw_upload_bytes: bytes | None = None
raw_upload_name: str = ""

if source is not None:
    name = getattr(source, "name", None) or "camera_photo.jpg"
    data = source.getvalue()
    raw_upload_bytes = data
    raw_upload_name = name
    st.session_state["history_image"] = None
    st.session_state["history_meta"] = None
    try:
        page_index = 0
        if name.lower().endswith(".pdf"):
            pages = get_pdf_page_count(data)
            if pages > 1:
                page_index = st.selectbox("PDF page", range(pages),
                                          format_func=lambda i: f"Page {i + 1} of {pages}")
        loaded = cached_load(name, data, page_index)
        image_id = f"{hashlib.md5(data).hexdigest()[:12]}-p{page_index}"
    except InputError as err:
        st.error(str(err))

if loaded is not None:
    st.session_state["loaded_input"] = loaded
    for warning in loaded.warnings:
        st.warning(warning)
    left, right = st.columns([3, 2])
    with left:
        st.image(loaded.image, caption="Uploaded image")
    with right:
        st.subheader("File details")
        st.write(f"**Name:** {loaded.filename}")
        st.write(f"**Format:** {loaded.file_format}")
        st.write(f"**Size:** {loaded.width} × {loaded.height} px")
        st.write(f"**File size:** {loaded.file_size_bytes / 1024:.0f} KB")
        st.write(f"**Colour mode:** {loaded.mode}")
        if loaded.page_count > 1:
            st.write(f"**PDF page:** {loaded.page_index + 1} of {loaded.page_count}")
elif st.session_state.get("history_meta") is not None:
    h_meta = st.session_state["history_meta"]
    st.info(
        f"Viewing saved manuscript: **{h_meta.get('filename', 'manuscript')}** "
        f"({format_timestamp(h_meta.get('created_at'))})"
    )
    if st.session_state.get("history_image"):
        st.image(st.session_state["history_image"], caption="Saved original manuscript", width=450)
else:
    st.session_state.pop("loaded_input", None)
    st.session_state.pop("preprocessed", None)
    if st.session_state.get("ocr_text"):
        # The upload was removed, so clear text from the previous image.
        st.session_state["ocr_text"] = ""
        st.session_state["ocr_meta"] = {}
        st.session_state["translation"] = None
        st.session_state["postprocessed_text"] = ""
        st.session_state["active_session_id"] = None
        st.session_state["qa_messages"] = []
        st.session_state["ocr_editor_version"] += 1
    st.info("Upload an image or PDF (or take a photo) to begin.")

# ====================================================== Step 2: Preprocessing
result: PreprocessResult | None = None
if loaded is not None:
    st.header("Step 2 · Image Preprocessing")
    try:
        with st.spinner("Preparing manuscript image for OCR..."):
            result = cached_preprocess(image_id, asdict(options), loaded.image)
        st.session_state["preprocessed"] = result
    except MemoryError:
        st.error(
            "Insufficient memory to process this image. Please crop or resize the image "
            "below 2000 px before uploading, or close other memory-intensive applications."
        )
        st.stop()
    except Exception as err:                      # never leave a blank red screen
        st.error(f"Preprocessing failed: {err}")
        st.exception(err)
        st.stop()

    view = st.radio("Processed image view", ["Clean grayscale", "Binary (black & white)"],
                    horizontal=True, key="preview_view")
    processed = result.gray_clean if view.startswith("Clean") else result.binary

    col_a, col_b = st.columns(2)
    with col_a:
        st.image(loaded.image, caption="Original")
    with col_b:
        st.image(processed, caption=f"Processed · {view}", clamp=True)

    dl1, dl2 = st.columns(2)
    dl1.download_button("Download clean grayscale", to_png_bytes(result.gray_clean),
                        file_name="clean_gray.png", mime="image/png")
    dl2.download_button("Download binary", to_png_bytes(result.binary),
                        file_name="binary.png", mime="image/png")

# ============================================================ Step 3 · OCR
ocr_text = st.session_state.get("ocr_text", "")
has_active_doc = loaded is not None or st.session_state.get("history_meta") is not None
if has_active_doc:
    st.header("Step 3 · OCR (image → text)")
    engines = engine_status()
    preferred_order = ["gemini", "easyocr", "tesseract"]
    usable = [name for name in preferred_order if engines.get(name) and engines[name].available]
    c1, c2, c3 = st.columns([2, 2, 1])
    engine = c1.selectbox(
        "OCR engine",
        usable + (["manual"] if not usable else []),
        format_func=lambda n: engines[n].label,
        help="Tesseract is a good baseline, Vision OCR is best on handwriting, "
             "manual lets you type text to test the later steps.",
    )
    lang_label = c2.selectbox("Manuscript language hint ?", list(LANG_CHOICES),
                              help="Telling the engine the script improves accuracy.")
    default_variant_idx = 1 if engine == "tesseract" else 0
    variant_label = c3.radio("Input image", ["Clean grayscale", "Binary"],
                             index=default_variant_idx, key="ocr_variant")

    if not usable:
        st.info("No OCR engine found yet. Install Tesseract (free, offline) or add a "
                "GEMINI_API_KEY, as described in the sidebar. Meanwhile use the manual box below.")
    if result is not None and engine != "manual" and st.button("Extract Text", type="primary", key="run_ocr"):
        chosen = result.binary if variant_label == "Binary" else result.gray_clean
        try:
            with st.spinner(f"Running {engines[engine].label}..."):
                ocr_result = cached_ocr(chosen, engine, LANG_CHOICES[lang_label], variant_label)
            st.session_state["ocr_text"] = ocr_result.text
            st.session_state["ocr_meta"] = {
                "engine": ocr_result.engine,
                "variant": ocr_result.image_variant,
                "confidence": ocr_result.confidence,
                "elapsed_s": round(ocr_result.elapsed_s, 2),
            }
            st.session_state["ocr_editor_version"] += 1
            st.session_state["translation"] = None
            for warning in ocr_result.warnings:
                st.warning(warning)
        except OcrError as err:
            st.error(str(err))

    with st.expander("Manual / Pasted Text Input"):
        with st.form("manual_text_form"):
            manual = st.text_area("Paste or type the manuscript text", height=140,
                                  placeholder="ಇದು ಒಂದು ಹಳೆಯ ಹಸ್ತಪ್ರತಿ.")
            if st.form_submit_button("Use this text"):
                st.session_state["ocr_text"] = manual
                st.session_state["ocr_meta"] = {"engine": "manual", "variant": "-",
                                                "confidence": None, "elapsed_s": 0}
                st.session_state["ocr_editor_version"] += 1
                st.session_state["translation"] = None

    editor_key = f"ocr_editor_{st.session_state['ocr_editor_version']}"
    edited = st.text_area("Extracted text — correct any mistakes before translating",
                          value=st.session_state["ocr_text"], height=220, key=editor_key)
    st.session_state["ocr_text"] = edited            # keep edits in state
    ocr_text = edited

    meta = st.session_state.get("ocr_meta") or {}
    if ocr_text:
        m1, m2, m3 = st.columns(3)
        m1.metric("Characters", len(ocr_text))
        engine_display = {
            "gemini": "Vision OCR",
            "tesseract": "Tesseract",
            "easyocr": "EasyOCR",
            "manual": "Manual",
        }.get(meta.get("engine", "manual"), meta.get("engine", "manual"))
        m2.metric("OCR engine", engine_display)
        confidence = meta.get("confidence")
        m3.metric("OCR confidence", f"{confidence:.0%}" if isinstance(confidence, float) else "n/a")
        st.download_button("Download OCR text", ocr_text, file_name="ocr_text.txt",
                           mime="text/plain")

        with st.expander("OCR Evaluation Metrics (CER / WER)"):
            st.caption("Paste the correct transcription (ground truth) to measure accuracy. "
                       "Lower CER is better; 0 means perfect.")
            reference = st.text_area("Ground-truth transcription", height=150, key="ocr_reference")
            if reference.strip():
                scores = score_all(reference, ocr_text)
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("CER", f"{scores['CER']:.1%}")
                s2.metric("WER", f"{scores['WER']:.1%}")
                s3.metric("BLEU", scores["BLEU"])
                s4.metric("chrF", scores["chrF"])
    else:
        st.caption("No text yet. Run OCR, or paste text manually.")

# ================================================ Step 4 · LANGUAGE IDENTIFICATION
prediction = None
if ocr_text.strip():
    st.header("Step 4 · Language identification")
    prediction = detect_language(ocr_text)
    if prediction.language == "unknown":
        st.warning(f"Language not recognised. {prediction.warnings[0] if prediction.warnings else ''}")
    else:
        st.success(f"Detected: **{prediction.name}** ({prediction.language}) · "
                   f"confidence {prediction.confidence:.1%}")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Model probabilities")
            for code, prob in sorted(prediction.probabilities.items(),
                                     key=lambda item: item[1], reverse=True):
                st.progress(min(max(prob, 0.0), 1.0),
                            text=f"{LANGUAGE_NAMES[code]} — {prob:.1%}")
            st.caption(f"Script-rule baseline: {LANGUAGE_NAMES.get(prediction.baseline, prediction.baseline)}")
        with col2:
            st.subheader("Script character counts")
            st.dataframe(
                [{"Language": LANGUAGE_NAMES[code], "Characters": count}
                 for code, count in prediction.script_counts.items()],
                hide_index=True,
            )
    for warning in prediction.warnings:
        st.warning(warning)

# ========================================================= Step 5 · TRANSLATION
if ocr_text.strip() and prediction is not None and prediction.language != "unknown":
    st.header("Step 5 · Translation to English")
    known = prediction.language
    col1, col2 = st.columns([3, 2])
    backend_choice = col1.selectbox("Translation backend", list(BACKEND_LABELS),
                                    format_func=lambda b: BACKEND_LABELS[b],
                                    help="Gemini needs an API key. The web endpoint needs internet. "
                                         "The glossary works offline but is word-by-word.")
    col2.metric("Source language", LANGUAGE_NAMES[known])

    if st.button("Translate to English", type="primary", key="run_translate"):
        try:
            with st.spinner("Translating..."):
                st.session_state["translation"] = cached_translate(ocr_text, known, backend_choice)
        except TranslationError as err:
            st.error(str(err))
            st.session_state["translation"] = None

    translation = st.session_state.get("translation")
    if translation is not None and translation.source_lang == known:
        for warning in translation.warnings:
            st.warning(warning)
        with st.expander("English Postprocessing Settings"):
            pp_c1, pp_c2 = st.columns(2)
            pp_ws = pp_c1.checkbox("Normalize whitespace", True, key="pp_ws")
            pp_punct = pp_c1.checkbox("Fix punctuation spacing", True, key="pp_punct")
            pp_caps = pp_c2.checkbox("Fix sentence capitalization", True, key="pp_caps")
            pp_merge = pp_c2.checkbox("Merge wrapped lines", False, key="pp_merge")
            pp_markers = pp_c1.checkbox("Standardize [unclear] markers", True, key="pp_markers")

        postprocessed = postprocess_english(
            translation.text,
            PostprocessOptions(
                fix_whitespace=pp_ws,
                fix_punctuation_spacing=pp_punct,
                fix_capitalization=pp_caps,
                merge_broken_lines=pp_merge,
                normalize_markers=pp_markers,
            ),
        )
        st.session_state["postprocessed_text"] = postprocessed.text
        st.markdown("**English translation (postprocessed)**")
        escaped = html.escape(postprocessed.text)
        st.markdown(f'<div class="translation-box">{escaped}</div>', unsafe_allow_html=True)
        applied_note = (
            f" · postprocessing: {', '.join(postprocessed.changes_applied)}"
            if postprocessed.changes_applied
            else " · postprocessing: no changes needed"
        )
        st.caption(f"Backend: {BACKEND_LABELS.get(translation.backend, translation.backend)} · "
                   f"{translation.elapsed_s:.1f}s · source: {LANGUAGE_NAMES[translation.source_lang]}{applied_note}")
        st.download_button("Download translation", postprocessed.text,
                           file_name="translation_en.txt", mime="text/plain")

        # Auto-save to Supabase when signed in and this translation hasn't been saved yet
        auth_session = st.session_state.get("auth_session")
        sig = hashlib.md5(
            f"{known}|{ocr_text}|{postprocessed.text}|{image_id}".encode("utf-8")
        ).hexdigest()
        if auth_session is not None and translation.backend != "saved" and st.session_state.get("saved_translation_sig") != sig:
            try:
                img_path = None
                if raw_upload_bytes is not None:
                    img_path = upload_image(auth_session, raw_upload_name or "manuscript.png", raw_upload_bytes)
                saved = save_manuscript_session(
                    auth_session,
                    filename=raw_upload_name or "manual_text.txt",
                    source_lang=known,
                    ocr_text=ocr_text,
                    translated_text=translation.text,
                    postprocessed_text=postprocessed.text,
                    image_path=img_path,
                )
                st.session_state["active_session_id"] = saved["id"]
                st.session_state["saved_translation_sig"] = sig
                st.session_state["qa_messages"] = []
                st.success(f"Saved to history ({format_timestamp(saved.get('created_at'))}).")
            except SupabaseError as err:
                st.warning(f"Could not save to history: {err}")

    with st.expander("Translation Evaluation Metrics (BLEU / chrF)"):
        st.caption("Paste a human English translation as the reference. Higher BLEU/chrF is better.")
        ref_en = st.text_area("Reference English translation", height=140, key="translation_reference")
        if ref_en.strip() and st.session_state.get("translation"):
            eval_text = st.session_state.get("postprocessed_text") or st.session_state["translation"].text
            scores = score_all(ref_en, eval_text)
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("BLEU", scores["BLEU"])
            b2.metric("chrF", scores["chrF"])
            b3.metric("CER", f"{scores['CER']:.1%}")
            b4.metric("WER", f"{scores['WER']:.1%}")

# ========================================================= Step 6 · MANUSCRIPT Q&A (RAG)
postprocessed_doc = st.session_state.get("postprocessed_text", "").strip()
if postprocessed_doc:
    st.header("Step 6 · Ask questions about this manuscript (RAG)")
    st.caption("Ask anything about the translated & postprocessed document or related context.")

    for msg in st.session_state.get("qa_messages", []):
        role = msg.get("role", "user")
        ts = format_timestamp(msg.get("created_at"))
        with st.chat_message(role):
            st.markdown(msg.get("content", ""))
            if ts:
                st.caption(ts)

    with st.form("rag_qa_form", clear_on_submit=True):
        question = st.text_input(
            "Ask a question about this manuscript",
            placeholder="What is the main subject of this manuscript?",
        )
        ask_submitted = st.form_submit_button("Ask assistant", type="primary")

    if ask_submitted and question.strip():
        now_iso = datetime.now().astimezone().isoformat()
        user_msg = {"role": "user", "content": question.strip(), "created_at": now_iso}
        try:
            with st.spinner("Searching manuscript and generating answer..."):
                rag_res = answer_question(
                    question=question.strip(),
                    postprocessed_text=postprocessed_doc,
                    ocr_text=st.session_state.get("ocr_text", ""),
                    source_lang=LANGUAGE_NAMES.get(
                        prediction.language if prediction else "", ""
                    ),
                    chat_history=st.session_state.get("qa_messages", []),
                )
            ans_iso = datetime.now().astimezone().isoformat()
            bot_msg = {"role": "assistant", "content": rag_res.answer, "created_at": ans_iso}

            auth_session = st.session_state.get("auth_session")
            active_sid = st.session_state.get("active_session_id")
            if auth_session is not None and active_sid:
                try:
                    user_msg = save_qa_message(auth_session, active_sid, "user", user_msg["content"])
                    bot_msg = save_qa_message(auth_session, active_sid, "assistant", bot_msg["content"])
                except SupabaseError as err:
                    st.warning(f"Could not save Q&A message: {err}")

            st.session_state["qa_messages"].extend([user_msg, bot_msg])
            st.session_state["last_retrieved"] = rag_res.retrieved_chunks
            st.rerun()
        except RagError as err:
            st.error(str(err))

    if st.session_state.get("last_retrieved"):
        with st.expander("Retrieved Manuscript Excerpts"):
            for idx, (chunk, score) in enumerate(st.session_state["last_retrieved"], start=1):
                st.markdown(f"**Excerpt {idx}** (similarity: `{score:.2f}`)\n\n{chunk}")

# ---------------------------------------------------------- sidebar status
done = {
    "Input": loaded is not None or st.session_state.get("history_meta") is not None,
    "Preprocessing": result is not None,
    "OCR": bool(st.session_state.get("ocr_text")),
    "Language identification": bool(prediction and prediction.language != "unknown"),
    "Translation": st.session_state.get("translation") is not None,
    "Postprocessing": bool(st.session_state.get("postprocessed_text")),
    "Manuscript Q&A": bool(st.session_state.get("qa_messages")),
}
with status_box.container():
    for step in config.PIPELINE_STEPS:
        if done.get(step):
            st.markdown(
                f'<div class="step-item step-done"><span>{html.escape(step)}</span>'
                f'<span class="step-badge-done">Done</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="step-item step-pending"><span>{html.escape(step)}</span>'
                f'<span class="step-badge-pending">Pending</span></div>',
                unsafe_allow_html=True,
            )
    if st.session_state.get("ocr_text"):
        st.caption(f"{len(st.session_state['ocr_text'])} characters of text loaded.")
