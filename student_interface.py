from __future__ import annotations

import os
import re
from datetime import datetime

import streamlit as st
from PIL import Image

from contextualchathandler import ChatMemory
from question_analytics import (
    QuestionAnalyticsClassifier,
    QuestionAnalyticsStore,
    append_legacy_query_log,
    build_question_event,
)
from response import Response
from student_profiles import STUDENT_PROFILES, get_student_profile

# UI-level debug toggle.
# response.py owns the debug logic; this file only controls whether it is shown.
DEBUG = False


def initialise_session_state() -> None:
    if "chat_handler" not in st.session_state:
        st.session_state.chat_handler = ChatMemory()

    if "response_instance" not in st.session_state:
        st.session_state.response_instance = Response(st.session_state.chat_handler)

    if st.session_state.chat_handler.current_conversation_id is None:
        st.session_state.chat_handler.create_new_conversation()


def split_concatenated_words(text: str) -> str:
    word_list = [
        "displacement", "acceleration", "consumption", "coefficient", "volumetric",
        "aerodynamic", "resistance", "efficiency", "effective", "gradient",
        "required", "tractive", "traction", "velocity", "friction", "pressure",
        "heating", "density", "frontal", "rolling", "torque", "volume",
        "engine", "energy", "active", "brake", "force", "power", "inlet",
        "total", "speed", "value", "weight", "mass", "area", "load", "lost",
        "mean", "drag", "fuel", "due", "arm", "air", "net", "length", "of", "to",
    ]

    text_lower = text.lower()
    n = len(text_lower)
    dp = [None] * (n + 1)
    dp[0] = []

    for i in range(1, n + 1):
        for word in word_list:
            word_len = len(word)
            if i >= word_len:
                start = i - word_len
                if dp[start] is not None and text_lower[start:i] == word:
                    dp[i] = dp[start] + [word]
                    break

    if dp[n] is not None:
        result = " ".join(dp[n])
        if text and text[0].isupper() and result:
            result = result[0].upper() + result[1:]
        return result

    return text


def fix_single_equation(line: str):
    pattern = r"^(\s*[-–•*]?\s*\(?[a-z]?\)?\s*)([A-Za-z]{10,})\s*(:)\s*(.+)$"
    match = re.match(pattern, line.strip())

    if match:
        prefix = match.group(1)
        concatenated_label = match.group(2)
        separator = match.group(3)
        equation_part = match.group(4)

        fixed_label = split_concatenated_words(concatenated_label)

        prefix = prefix.strip()
        if prefix:
            prefix = prefix + " "

        return f"{prefix}{fixed_label}{separator} $${equation_part}$$"

    return None


def fix_label_in_equation(line: str):
    parts = re.split(r"\s+[-–]\s+(?=\(?[a-z]\)?)", line)

    if len(parts) > 1:
        fixed_parts = []
        for part in parts:
            fixed = fix_single_equation(part.strip())
            fixed_parts.append(fixed if fixed else part)

        if any(fix_single_equation(p.strip()) for p in parts):
            return "\n\n".join(fixed_parts)
        return None

    return fix_single_equation(line)


def fix_text_in_latex(equation: str) -> str:
    text_patterns = [
        (r"\b(When|Where|For|If|Then|Note|Here|Thus|Hence|Therefore|Since|Given|Let|Assume|Consider)\b", r"\\text{\1}"),
        (r"\(([a-zA-Z][a-zA-Z\s\-]+)\)", r"\\text{(\1)}"),
        (r"\b(straight\s*motion|non[\-\s]?zero|steering\s*angle)\b", r"\\text{\1}"),
    ]

    for pattern, replacement in text_patterns:
        equation = re.sub(pattern, replacement, equation, flags=re.IGNORECASE)

    equation = re.sub(r"\\text\{\\text\{([^}]+)\}\}", r"\\text{\1}", equation)
    return equation


def render_response_with_latex(response_text: str) -> None:
    segments = []
    current_pos = 0

    code_pattern = r"```[\s\S]*?```"
    display_latex_pattern = r"\$\$[\s\S]*?\$\$"
    bare_env_pattern = r"\\begin\{(cases|align|aligned|matrix|pmatrix|bmatrix|equation|gather)\}[\s\S]*?\\end\{\1\}"
    combined_pattern = f"({code_pattern})|({display_latex_pattern})|({bare_env_pattern})"

    for match in re.finditer(combined_pattern, response_text):
        if match.start() > current_pos:
            text_segment = response_text[current_pos:match.start()]
            if text_segment.strip():
                segments.append(("text", text_segment))

        matched_text = match.group(0)

        if matched_text.startswith("```"):
            segments.append(("code", matched_text))
        elif matched_text.startswith("$$"):
            latex_content = matched_text[2:-2].strip()
            segments.append(("display_latex", latex_content))
        elif matched_text.startswith("\\begin{"):
            segments.append(("display_latex", matched_text))

        current_pos = match.end()

    if current_pos < len(response_text):
        text_segment = response_text[current_pos:]
        if text_segment.strip():
            segments.append(("text", text_segment))

    for seg_type, content in segments:
        if seg_type == "text":
            st.markdown(content, unsafe_allow_html=False)
        elif seg_type == "code":
            st.markdown(content, unsafe_allow_html=False)
        elif seg_type == "display_latex":
            try:
                st.latex(content)
            except Exception:
                st.markdown(f"$${content}$$", unsafe_allow_html=False)


def build_chat_history(chat_handler: ChatMemory, max_entries: int = 10) -> str:
    full_history = chat_handler.get_full_history()
    recent_entries = full_history[-max_entries:] if len(full_history) > max_entries else full_history
    return "\n".join(
        [f"User: {entry['user']}\nAssistant: {entry['assistant']}" for entry in recent_entries]
    )


def main() -> None:
    initialise_session_state()

    chat_handler: ChatMemory = st.session_state.chat_handler
    response_instance: Response = st.session_state.response_instance

    current_dir = os.path.dirname(__file__)
    querylog_path = os.path.join(current_dir, "saved_data", "query_record.txt")
    analytics_db_path = os.path.join(current_dir, "saved_data", "question_analytics.db")

    module_name_path = os.path.join(current_dir, "prompts", "module", "module_name.txt")
    with open(module_name_path, "r", encoding="utf-8") as f:
        module_name = f.read().strip()

    st.set_page_config(
        page_title=f"Virtual Helper – {module_name}",
        page_icon="✨",
        layout="wide",
    )

    st.markdown("""
    <style>
    [data-testid="stAppViewContainer"] > .main {
      background-color: #f5f5f5 !important;
    }

    [data-testid="stSidebar"] {
      background-color: #0e1117 !important;
    }

    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
      color: #e0e0e0 !important;
    }

    [data-testid="stSidebar"] button {
      background-color: #262730 !important;
      color: #ffffff !important;
      border: 1px solid #4a4a4a !important;
    }

    [data-testid="stSidebar"] button:hover {
      background-color: #3a3a4a !important;
      border-color: #6a6a6a !important;
    }

    [data-testid="stFileUploader"] {
      width: 40px !important;
      height: 40px !important;
    }

    [data-testid="stFileUploader"] section {
      border: none !important;
      padding: 0 !important;
      background: transparent !important;
    }

    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
      position: relative !important;
      display: flex !important;
      align-items: centre !important;
      justify-content: centre !important;
      width: 40px !important;
      height: 40px !important;
      min-height: 40px !important;
      border: 1px solid #d1d5db !important;
      border-radius: 8px !important;
      background: #ffffff !important;
      box-shadow: none !important;
      cursor: pointer !important;
      transition: all 0.2s ease !important;
    }

    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] * {
      color: transparent !important;
      font-size: 0 !important;
      text-indent: -9999px !important;
    }

    [data-testid="stFileUploader"] button,
    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] label {
      display: none !important;
    }

    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"]::before {
      content: "📎";
      font-size: 20px !important;
      line-height: 1 !important;
      position: absolute !important;
      left: 50% !important;
      top: 50% !important;
      transform: translate(-50%, -50%) !important;
      text-indent: 0 !important;
      color: #6b7280 !important;
    }

    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"]:hover {
      background: #f9fafb !important;
      border-color: #9ca3af !important;
    }

    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"]:focus-within {
      border-color: #3b82f6 !important;
      box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1) !important;
    }
    </style>
    """, unsafe_allow_html=True)

    if os.path.exists("uos-logo.svg"):
        st.sidebar.image("uos-logo.svg", width="stretch")

    st.sidebar.markdown("## 🎓 Student Profile")
    student_options = {urn: profile.display_label for urn, profile in STUDENT_PROFILES.items()}
    default_urn = st.session_state.get("selected_student_urn", next(iter(student_options.keys()), None))

    selected_urn = st.sidebar.selectbox(
        "Select your student profile",
        options=list(student_options.keys()),
        index=list(student_options.keys()).index(default_urn) if default_urn in student_options else 0,
        format_func=lambda urn: student_options.get(urn, urn),
        help="Responses are personalised to the selected student's background and current academic performance.",
    )

    st.session_state["selected_student_urn"] = selected_urn
    selected_student_profile = get_student_profile(selected_urn)

    # Critical link: keep the active student attached to the active conversation state.
    chat_handler.set_student_urn(selected_urn)

    if selected_student_profile:
        first_name = selected_student_profile.get("first_name", "Student")
        stage = selected_student_profile.get("academic_stage", "")
        band = selected_student_profile.get("overall_band", "")
        st.sidebar.caption(f"Active learner: {first_name}")
        st.sidebar.caption(stage)
        st.sidebar.caption(f"Profile: {band}")

    st.sidebar.markdown("---")
    st.sidebar.markdown("## 💬 Conversations")

    if st.sidebar.button("➕ New Chat", use_container_width=True):
        new_conv_id = chat_handler.create_new_conversation(student_urn=selected_urn)
        chat_handler.switch_conversation(new_conv_id)
        st.rerun()

    conversations = chat_handler.get_all_conversations()
    if conversations:
        st.sidebar.markdown("### Your Chats")
        conversations.sort(key=lambda x: x["created_at"], reverse=True)

        for idx, conv in enumerate(conversations):
            is_current = conv["id"] == chat_handler.current_conversation_id
            col1, col2 = st.sidebar.columns([4, 1])

            with col1:
                time_str = conv["created_at"].strftime("%m/%d %H:%M")
                msg_count = conv["message_count"]
                label = f"{'🟢' if is_current else '⚪'} Chat {idx + 1} ({msg_count} msgs) - {time_str}"

                if st.button(label, key=f"conv_{conv['id']}", use_container_width=True, disabled=is_current):
                    chat_handler.switch_conversation(conv["id"])
                    st.rerun()

            with col2:
                if len(conversations) > 1:
                    if st.button("🗑️", key=f"del_{conv['id']}", help="Delete this chat"):
                        chat_handler.delete_conversation(conv["id"])
                        if chat_handler.current_conversation_id is None:
                            chat_handler.create_new_conversation(student_urn=selected_urn)
                        st.rerun()

    st.sidebar.markdown("---")

    if DEBUG:
        st.sidebar.markdown("## ⚙️ Retrieval Settings")

        retrieval_mode = st.sidebar.selectbox(
            "Search Strategy",
            options=["bm25", "semantic", "hybrid"],
            index=0,
            help="""
            - **BM25**: Traditional keyword-based search
            - **Semantic**: Embedding-based meaning search
            - **Hybrid**: Combines keyword and semantic search
            """,
        )

        top_k = st.sidebar.slider(
            "Top K Results",
            min_value=3,
            max_value=20,
            value=10,
            step=1,
            help="Number of document chunks to retrieve for context",
        )

        if retrieval_mode == "hybrid":
            alpha = st.sidebar.slider(
                "Hybrid Weight (α)",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.1,
                help="0.0 = pure BM25, 1.0 = pure semantic",
            )
        else:
            alpha = 0.5

        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🔬 Query Processing")

        enable_query_rewriting = st.sidebar.checkbox(
            "Enable Query Rewriting",
            value=True,
            help="Rewrites follow-up questions with conversation context for better retrieval",
        )

        enable_hyde = st.sidebar.checkbox(
            "Enable HyDE",
            value=False,
            help="Generate a hypothetical answer first, then use it for retrieval.",
        )

        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🤖 Model Selection")

        model_selection = st.sidebar.selectbox(
            "LLM Model",
            options=["gpt-4.1-mini", "gpt-5.1"],
            index=1,
        )

        temperature = st.sidebar.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=1.0,
            step=0.1,
        )
    else:
        retrieval_mode = "bm25"
        top_k = 10
        alpha = 0.5
        enable_query_rewriting = True
        enable_hyde = False
        model_selection = "gpt-5.1"
        temperature = 1.0

    st.session_state.retrieval_settings = {
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,
        "alpha": alpha,
        "enable_query_rewriting": enable_query_rewriting,
        "enable_hyde": enable_hyde,
        "model": model_selection,
        "temperature": temperature,
    }

    st.sidebar.markdown("""
    ## Tips for Best Results:
    - Be clear and specific with your questions.
    - Mention relevant lecture topics or research papers when possible.
    - Avoid asking vague or overly broad questions.
    - Use the "New Chat" button to start fresh conversations for different topics.
    - Attach images or PDFs to ask questions about specific diagrams, equations, or module content.
    - Attach an image or PDF of your solutions to get feedback on them.
    """)

    st.title(f"💡 {module_name} Virtual Helper")
    st.markdown(
        f"""
        This tool leverages Retrieval-Augmented Generation (RAG) to answer your questions based on the {module_name} module content and trusted external resources. Ask your question below.
        """
    )

    conversation_history = chat_handler.get_full_history()
    if conversation_history:
        st.markdown("### 📜 Conversation History")
        for entry in conversation_history:
            with st.chat_message("user"):
                st.markdown(entry["user"])

            with st.chat_message("assistant"):
                render_response_with_latex(entry["assistant"])

    with st.form(key="query_form", clear_on_submit=True):
        col1, col2 = st.columns([12, 1])

        with col1:
            inner_col1, inner_col2 = st.columns([1, 11])

            with inner_col1:
                uploaded_file = st.file_uploader(
                    "attach",
                    type=["png", "jpg", "jpeg", "gif", "bmp", "PNG", "JPG", "JPEG", "GIF", "BMP", "webp", "WEBP", "pdf", "PDF"],
                    label_visibility="collapsed",
                )

            with inner_col2:
                user_query = st.text_input(
                    "query",
                    placeholder="Ask anything...",
                    key="user_query",
                    label_visibility="collapsed",
                )

        with col2:
            submit_button = st.form_submit_button("➤")

    if uploaded_file is not None:
        file_extension = uploaded_file.name.split(".")[-1].lower()
        with st.container():
            if file_extension == "pdf":
                st.markdown(f"**📄 Attached PDF:** {uploaded_file.name}")
            else:
                image = Image.open(uploaded_file)
                st.markdown("**📷 Attached Image:**")
                st.image(image, use_container_width=True)

    if submit_button and user_query.strip():
        with st.spinner("Answering the question based on the module..."):
            chat_history = build_chat_history(chat_handler, max_entries=10)
            settings = st.session_state.get("retrieval_settings", {
                "retrieval_mode": "bm25",
                "top_k": 10,
                "alpha": 0.5,
                "enable_query_rewriting": True,
                "enable_hyde": False,
                "model": "gpt-5.1",
                "temperature": 1.0,
            })

            if uploaded_file is not None:
                response_to_query = response_instance.get_multimodal_completion(
                    user_prompt=user_query,
                    uploaded_file=uploaded_file,
                    chat_history=chat_history,
                    model=settings["model"],
                    retrieval_mode=settings["retrieval_mode"],
                    top_k=settings["top_k"],
                    alpha=settings["alpha"],
                    enable_query_rewriting=settings["enable_query_rewriting"],
                    enable_hyde=settings["enable_hyde"],
                    temperature=settings["temperature"],
                    debug=DEBUG,
                    student_profile=selected_student_profile,
                )
            else:
                response_to_query = response_instance.get_RAG_completion(
                    query=user_query,
                    chat_history=chat_history,
                    retrieval_mode=settings["retrieval_mode"],
                    top_k=settings["top_k"],
                    alpha=settings["alpha"],
                    enable_query_rewriting=settings["enable_query_rewriting"],
                    enable_hyde=settings["enable_hyde"],
                    model=settings["model"],
                    temperature=settings["temperature"],
                    debug=DEBUG,
                    student_profile=selected_student_profile,
                )

        if response_to_query:
            chat_handler.add_to_memory(user_query, response_to_query)

            append_legacy_query_log(querylog_path, user_query, uploaded_file=uploaded_file)

            try:
                analytics_store = QuestionAnalyticsStore(analytics_db_path)
                analytics_classifier = QuestionAnalyticsClassifier(streamlit_module=st)

                analytics_event = build_question_event(
                    query_text=user_query,
                    response_text=response_to_query,
                    module_name=module_name,
                    conversation_id=chat_handler.current_conversation_id or "unknown",
                    retrieval_mode=settings["retrieval_mode"],
                    model_name=settings["model"],
                    uploaded_file=uploaded_file,
                    classifier=analytics_classifier,
                    student_urn=selected_urn,
                )
                analytics_store.insert_event(analytics_event)
            except Exception as exc:
                if DEBUG:
                    st.warning(f"Analytics logging failed: {exc}")

            st.rerun()
        else:
            st.error("No relevant information found. Please try rephrasing your query.")

    st.markdown("""
    ---
    *Powered by the University of Surrey. Designed by Prof Saber Fallah to enhance students' learning outcomes and information accessibility.*
    """)


if __name__ == "__main__":
    main()