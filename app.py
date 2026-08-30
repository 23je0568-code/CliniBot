import re
import streamlit as st

from src.pdf_processor import extract_text_from_pdf
from src.chunker import create_chunks
from src.vector_store import VectorStore
from src.llm import generate_answer


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CliniBot",
    page_icon="💊",
    layout="wide"
)


# ============================================================
# DARK THEME
# ============================================================

st.markdown(
    """
    <style>

    /* ======================================================
       GLOBAL
       ====================================================== */

    .stApp {
        background-color: #0e1117;
        color: #f1f5f9;
    }

    .main .block-container {
        max-width: 1450px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    /* ======================================================
       TEXT
       ====================================================== */

    h1, h2, h3, h4, h5, h6 {
        color: #f8fafc !important;
    }

    p, span, label {
        color: #e2e8f0;
    }

    /* ======================================================
       CLINIBOT HEADER
       ====================================================== */

    .clinibot-subtitle {
        color: #94a3b8;
        font-size: 1rem;
        margin-top: -10px;
        margin-bottom: 20px;
    }

    /* ======================================================
       STATUS
       ====================================================== */

    .status-badge {
        background: #172033;
        color: #93c5fd !important;
        padding: 8px 15px;
        border-radius: 20px;
        font-size: 0.85rem;
        border: 1px solid #263653;
    }

    /* ======================================================
       DOCUMENT CARDS
       ====================================================== */

    .document-card {
        background: #172033;
        border: 1px solid #263653;
        border-radius: 12px;
        padding: 12px 15px;
        margin-bottom: 10px;
        color: #dbeafe !important;
        font-size: 0.95rem;
    }

    .upload-description {
        color: #94a3b8 !important;
        font-size: 0.9rem;
        margin-bottom: 12px;
    }

    /* ======================================================
       CHAT WINDOW
       ====================================================== */

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #0b0f15;
        border-color: #303746 !important;
        border-radius: 14px;
    }

    /* ======================================================
       CHAT MESSAGES
       ====================================================== */

    [data-testid="stChatMessage"] {
        background: transparent !important;
        border: none !important;
    }

    [data-testid="stChatMessageContent"] {
        color: #e2e8f0;
    }

    /* ======================================================
       EMPTY CHAT
       ====================================================== */

    .empty-title {
        font-size: 1.4rem;
        font-weight: 700;
        color: #f8fafc !important;
        text-align: center;
        margin-top: 100px;
    }

    .empty-text {
        color: #94a3b8 !important;
        text-align: center;
        max-width: 500px;
        margin: 10px auto;
        line-height: 1.6;
    }

    /* ======================================================
       SOURCE BOX
       ====================================================== */

    .source-title {
        color: #cbd5e1 !important;
        font-weight: 700;
        font-size: 0.95rem;
        margin-top: 8px;
        margin-bottom: 5px;
    }

    .source-box {
        background: #141923;
        border: 1px solid #252d3a;
        border-radius: 8px;
        padding: 7px 10px;
        margin-top: 5px;
        color: #cbd5e1 !important;
        font-size: 0.85rem;
    }

    /* ======================================================
       UPLOAD AREA
       ====================================================== */

    [data-testid="stFileUploader"] {
        background: #141923;
        border-radius: 12px;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #171a23 !important;
        border-color: #303746 !important;
    }

    /* ======================================================
       CHAT INPUT
       ====================================================== */

    [data-testid="stChatInput"] {
        margin-top: 12px;
    }

    [data-testid="stChatInput"] textarea {
        background-color: #171a23 !important;
        color: #f8fafc !important;
        border: 1px solid #303746 !important;
        border-radius: 12px !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #64748b !important;
    }

    /* ======================================================
       BUTTONS
       ====================================================== */

    .stButton button {
        border-radius: 8px;
        border: 1px solid #303746;
        background: #171a23;
        color: #e2e8f0;
    }

    .stButton button:hover {
        border-color: #3b82f6;
        color: #ffffff;
    }

    /* ======================================================
       INFO / SUCCESS / WARNING
       ====================================================== */

    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    /* ======================================================
       EXPANDER
       ====================================================== */

    [data-testid="stExpander"] {
        background: #11151d;
        border: 1px solid #252d3a;
        border-radius: 10px;
    }

    /* ======================================================
       SCROLLBAR
       ====================================================== */

    ::-webkit-scrollbar {
        width: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #0e1117;
    }

    ::-webkit-scrollbar-thumb {
        background: #303746;
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: #475569;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SESSION STATE
# ============================================================

if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()

if "all_chunks" not in st.session_state:
    st.session_state.all_chunks = []

if "documents" not in st.session_state:
    st.session_state.documents = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

# Used to show a newly submitted question inside the
# chatbot while the LLM is generating the answer.
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ============================================================
# HEADER
# ============================================================

header_col1, header_col2 = st.columns([4, 1])

with header_col1:

    st.title("💊 CliniBot")

    st.markdown(
        '<div class="clinibot-subtitle">Drug Information Assistant</div>',
        unsafe_allow_html=True
    )

with header_col2:

    if st.session_state.documents:

        st.markdown(
            f"""
            <div style="text-align:right;">
                <span class="status-badge">
                    ● {len(st.session_state.documents)} document(s)
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            """
            <div style="text-align:right;">
                <span class="status-badge">
                    ● No documents
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# MAIN LAYOUT
# ============================================================

left_column, right_column = st.columns(
    [1, 2.8],
    gap="large"
)


# ============================================================
# LEFT COLUMN
# ============================================================

with left_column:

    st.subheader("📚 Documents")

    if st.session_state.documents:

        for document in st.session_state.documents:

            st.markdown(
                f"""
                <div class="document-card">
                    📄 {document}
                </div>
                """,
                unsafe_allow_html=True
            )

    else:

        st.markdown(
            '<div class="upload-description">Upload drug documentation to begin.</div>',
            unsafe_allow_html=True
        )

        st.info("No documents loaded yet.")

    st.markdown("### Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="visible"
    )

    if uploaded_files:

        new_files_processed = False

        for uploaded_file in uploaded_files:

            file_id = (
                uploaded_file.name,
                uploaded_file.size
            )

            if file_id in st.session_state.processed_files:
                continue

            with st.spinner(
                f"Processing {uploaded_file.name}..."
            ):

                try:

                    # ----------------------------------------
                    # Extract text
                    # ----------------------------------------

                    pages = extract_text_from_pdf(
                        uploaded_file
                    )

                    # ----------------------------------------
                    # Create chunks
                    # ----------------------------------------

                    chunks = create_chunks(
                        pages
                    )

                    # ----------------------------------------
                    # Add source
                    # ----------------------------------------

                    for chunk in chunks:
                        chunk["source"] = uploaded_file.name

                    # ----------------------------------------
                    # Save chunks
                    # ----------------------------------------

                    st.session_state.all_chunks.extend(
                        chunks
                    )

                    # ----------------------------------------
                    # Save document
                    # ----------------------------------------

                    if uploaded_file.name not in st.session_state.documents:

                        st.session_state.documents.append(
                            uploaded_file.name
                        )

                    st.session_state.processed_files.add(
                        file_id
                    )

                    new_files_processed = True

                    st.success(
                        f"{uploaded_file.name}: "
                        f"{len(pages)} pages, "
                        f"{len(chunks)} chunks"
                    )

                except Exception as e:

                    st.error(
                        f"Could not process "
                        f"{uploaded_file.name}: {e}"
                    )

        # ----------------------------------------------------
        # Rebuild vector database
        # ----------------------------------------------------

        if new_files_processed:

            with st.spinner(
                "Updating document database..."
            ):

                st.session_state.vector_store.create_index(
                    st.session_state.all_chunks
                )

            st.success(
                "Document database updated."
            )


# ============================================================
# RIGHT COLUMN - CHATBOT
# ============================================================

with right_column:

    st.subheader("💬 CliniBot")

    # --------------------------------------------------------
    # FIXED SCROLLABLE CHAT WINDOW
    # --------------------------------------------------------

    chat_container = st.container(
        height=580,
        border=True
    )

    with chat_container:

        # ====================================================
        # EMPTY STATE
        # ====================================================

        if (
            not st.session_state.chat_history
            and not st.session_state.pending_question
        ):

            st.write("")

            st.markdown(
                '<div class="empty-title">💊 Welcome to CliniBot</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <div class="empty-text">
                    Upload drug documentation and ask questions
                    about dosage, warnings, contraindications,
                    precautions, adverse reactions, and other
                    information contained in your documents.
                </div>
                """,
                unsafe_allow_html=True
            )

        # ====================================================
        # PREVIOUS CONVERSATIONS
        # ====================================================

        for item in st.session_state.chat_history:

            # ------------------------------------------------
            # USER
            # ------------------------------------------------

            with st.chat_message(
                "user",
                avatar="👤"
            ):

                st.write(
                    item["question"]
                )

            # ------------------------------------------------
            # ASSISTANT
            # ------------------------------------------------

            with st.chat_message(
                "assistant",
                avatar="💊"
            ):

                st.write(
                    item["answer"]
                )

                # --------------------------------------------
                # SOURCES BELONG TO THIS ANSWER
                # --------------------------------------------

                stored_sources = item.get(
                    "sources",
                    []
                )

                if stored_sources:

                    st.markdown(
                        '<div class="source-title">📚 Sources used</div>',
                        unsafe_allow_html=True
                    )

                    for source in stored_sources:

                        st.markdown(
                            f"""
                            <div class="source-box">
                                📄 <b>{source["source"]}</b>
                                — Page {source["page"]}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

        # ====================================================
        # CURRENT QUESTION WHILE GENERATING
        # ====================================================

        if st.session_state.pending_question:

            current_question = (
                st.session_state.pending_question
            )

            with st.chat_message(
                "user",
                avatar="👤"
            ):

                st.write(
                    current_question
                )

            with st.chat_message(
                "assistant",
                avatar="💊"
            ):

                # Native Streamlit spinner.
                # This avoids rendering raw HTML.
                with st.spinner(
                    "Generating answer..."
                ):

                    # ----------------------------------------
                    # Retrieve chunks
                    # ----------------------------------------

                    results = (
                        st.session_state.vector_store.search(
                            current_question,
                            top_k=8
                        )
                    )

                    # ----------------------------------------
                    # Relevance threshold
                    # ----------------------------------------

                    RELEVANCE_THRESHOLD = 0.30

                    relevant_results = [
                        result
                        for result in results
                        if result["score"] >= RELEVANCE_THRESHOLD
                    ]

                    # ----------------------------------------
                    # Generate answer
                    # ----------------------------------------

                    if not relevant_results:

                        answer = (
                            "I couldn't find enough information "
                            "in the provided document to answer "
                            "this question reliably."
                        )

                        used_source_ids = []

                    else:

                        raw_answer = generate_answer(
                            current_question,
                            relevant_results,
                            st.session_state.chat_history
                        )

                        # ------------------------------------
                        # Extract USED_SOURCES
                        # ------------------------------------

                        source_match = re.search(
                            r"USED_SOURCES:\s*(.*)",
                            raw_answer,
                            flags=re.IGNORECASE
                        )

                        used_source_ids = []

                        if source_match:

                            source_text = (
                                source_match.group(1)
                                .strip()
                            )

                            if source_text.upper() != "NONE":

                                used_source_ids = [
                                    source.strip()
                                    for source in source_text.split(",")
                                    if source.strip()
                                ]

                        # ------------------------------------
                        # Remove source marker
                        # ------------------------------------

                        answer = re.sub(
                            r"\s*USED_SOURCES:\s*.*$",
                            "",
                            raw_answer,
                            flags=re.IGNORECASE | re.DOTALL
                        ).strip()

                    # ----------------------------------------
                    # Map SOURCE_IDs to actual chunks
                    # ----------------------------------------

                    selected_sources = []

                    for source_id in used_source_ids:

                        match = re.match(
                            r"SOURCE_(\d+)",
                            source_id,
                            flags=re.IGNORECASE
                        )

                        if not match:
                            continue

                        source_index = (
                            int(match.group(1)) - 1
                        )

                        if (
                            source_index >= 0
                            and source_index < len(relevant_results)
                        ):

                            result = (
                                relevant_results[source_index]
                            )

                            source = result.get(
                                "source",
                                "Unknown document"
                            )

                            page = result.get(
                                "page",
                                "Unknown"
                            )

                            source_key = (
                                source,
                                page
                            )

                            # ------------------------------
                            # Remove duplicate pages
                            # ------------------------------

                            already_exists = any(
                                item["source"] == source
                                and item["page"] == page
                                for item in selected_sources
                            )

                            if not already_exists:

                                selected_sources.append(
                                    {
                                        "source": source,
                                        "page": page
                                    }
                                )

                    # ----------------------------------------
                    # Display answer
                    # ----------------------------------------

                    st.write(
                        answer
                    )

                    # ----------------------------------------
                    # Display ONLY relevant sources
                    # ----------------------------------------

                    if selected_sources:

                        st.markdown(
                            '<div class="source-title">📚 Sources used</div>',
                            unsafe_allow_html=True
                        )

                        for source in selected_sources:

                            st.markdown(
                                f"""
                                <div class="source-box">
                                    📄 <b>{source["source"]}</b>
                                    — Page {source["page"]}
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

            # =================================================
            # SAVE COMPLETED CONVERSATION
            # =================================================

            st.session_state.chat_history.append(
                {
                    "question": current_question,
                    "answer": answer,
                    "sources": selected_sources
                }
            )

            # Remove pending question
            st.session_state.pending_question = None

            # Rerun so the completed conversation becomes
            # part of the permanent chat history.
            st.rerun()


# ============================================================
# QUESTION INPUT
# ============================================================

question = st.chat_input(
    "Ask CliniBot about your documents..."
)


# ============================================================
# HANDLE NEW QUESTION
# ============================================================

if question:

    if not st.session_state.all_chunks:

        st.warning(
            "Please upload at least one drug document first."
        )

    else:

        # Store the question temporarily.
        #
        # On the next Streamlit run it will be rendered
        # INSIDE the chatbot window before generation.
        st.session_state.pending_question = question

        st.rerun()


# ============================================================
# DOCUMENT INFORMATION
# ============================================================

if st.session_state.documents:

    st.markdown("---")

    with st.expander(
        "📄 Document Information"
    ):

        st.write(
            f"**Documents loaded:** "
            f"{len(st.session_state.documents)}"
        )

        st.write(
            f"**Total text chunks:** "
            f"{len(st.session_state.all_chunks)}"
        )

        st.write(
            f"**Conversation messages:** "
            f"{len(st.session_state.chat_history)}"
        )


# ============================================================
# CLEAR CHAT
# ============================================================

if st.session_state.chat_history:

    if st.button(
        "🗑️ Clear Conversation"
    ):

        st.session_state.chat_history = []

        st.rerun()