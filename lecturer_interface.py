import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import altair as alt
import pandas as pd
import streamlit as st
from openai import AzureOpenAI

import generate_prompt
from pipeline_helpers import (
    build_vector_db,
    count_files,
    ensure_module_dirs,
    format_duration,
    get_saved_module_name,
    list_files,
    process_all_resources,
    update_processed_database_incrementally,
    utc_now_iso,
)
from question_analytics import (
    QuestionAnalyticsClassifier,
    QuestionAnalyticsStore,
    import_legacy_log_into_db,
    summarise_question_data,
)

DEFAULT_PROMPT_MODEL = "gpt-5.1"
prompt_model = DEFAULT_PROMPT_MODEL

APP_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = APP_DIR / "module_workspaces"
ALLOWED_EXTENSIONS = {"pdf", "docx", "pptx", "txt", "py", "ipynb"}
PIPELINE_STEPS = [
    ("document_post_processing", "Prepare teaching materials"),
    ("prompt_generation", "Create teaching prompts"),
    ("vectorisation", "Build search database"),
]

st.set_page_config(page_title="Lecturer RAG Pipeline Builder", layout="wide")

st.markdown(
    """
    <style>
        [data-testid="stSidebar"] {
            background-color: #000000;
        }
        [data-testid="stSidebar"] * {
            color: #FFFFFF !important;
        }
        .app-hero {
            padding: 0.5rem 0 1.25rem 0;
        }
        .app-hero h1 {
            font-size: 3rem;
            font-weight: 800;
            letter-spacing: -0.04em;
            margin-bottom: 0.35rem;
            color: #111827;
        }
        .app-hero p {
            font-size: 1.06rem;
            line-height: 1.65;
            color: #4b5563;
            max-width: 980px;
            margin-bottom: 0;
        }
        .analytics-shell {
            background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
            border: 1px solid #e5e7eb;
            border-radius: 22px;
            padding: 1.25rem 1.35rem 1.4rem 1.35rem;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.06);
            margin-bottom: 1rem;
        }
        .analytics-header h2 {
            font-size: 2.1rem;
            font-weight: 750;
            letter-spacing: -0.03em;
            color: #0f172a;
            margin: 0;
        }
        .analytics-header p {
            margin: 0.45rem 0 0 0;
            color: #475569;
            font-size: 1rem;
            line-height: 1.7;
            max-width: 920px;
        }
        .metric-card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 18px;
            padding: 1rem 1rem 0.95rem 1rem;
            min-height: 126px;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
        }
        .metric-label {
            font-size: 0.84rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            color: #64748b;
            margin-bottom: 0.8rem;
        }
        .metric-value {
            font-size: 2.15rem;
            line-height: 1.05;
            font-weight: 800;
            letter-spacing: -0.04em;
            color: #0f172a;
            margin-bottom: 0.45rem;
        }
        .metric-note {
            font-size: 0.88rem;
            line-height: 1.45;
            color: #64748b;
        }
        .section-card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 20px;
            padding: 1rem 1rem 0.75rem 1rem;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.05);
            margin-bottom: 1rem;
        }
        .section-title {
            font-size: 1.03rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.2rem;
        }
        .section-subtitle {
            font-size: 0.9rem;
            color: #64748b;
            margin-bottom: 0.85rem;
            line-height: 1.5;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid #e5e7eb;
            border-radius: 18px;
            overflow: hidden;
        }
        .nav-shell {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin: 0.35rem 0 1.1rem 0;
            padding: 0.95rem 1rem;
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 18px;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.04);
        }
        .nav-copy {
            min-width: 0;
        }
        .nav-eyebrow {
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #64748b;
            margin-bottom: 0.2rem;
        }
        .nav-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0;
        }
        div[role="radiogroup"] {
            display: flex;
            justify-content: flex-end;
            gap: 0.5rem;
            padding: 0;
            background: transparent;
        }
        div[role="radiogroup"] > label {
            background: #f8fafc !important;
            border: 1px solid #e2e8f0 !important;
            border-radius: 999px !important;
            padding: 0.55rem 1rem !important;
            min-height: auto !important;
            box-shadow: none !important;
            transition: all 0.2s ease;
        }
        div[role="radiogroup"] > label:hover {
            border-color: #cbd5e1 !important;
            background: #f1f5f9 !important;
        }
        div[role="radiogroup"] > label p {
            font-size: 0.95rem !important;
            font-weight: 700 !important;
            color: #334155 !important;
        }
        div[role="radiogroup"] > label[data-selected="true"] {
            background: #0f172a !important;
            border-color: #0f172a !important;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.16) !important;
        }
        div[role="radiogroup"] > label[data-selected="true"] p {
            color: #ffffff !important;
        }
        [data-testid="stRadio"] {
            margin-bottom: 0 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def sanitise_module_name(name: str) -> str:
    return " ".join(name.strip().split())


def resolve_module_name() -> str:
    if "module_name" not in st.session_state:
        st.session_state["module_name"] = get_saved_module_name(WORKSPACE_ROOT) or ""
    return sanitise_module_name(st.session_state["module_name"])


def slugify(value: str) -> str:
    value = value.strip().lower()
    import re
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = re.sub(r"-+", "-", value).strip("-")
    return value or "module"


def write_manifest(paths: dict, manifest: Dict) -> None:
    paths["manifest"].write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def initialise_manifest(
    module_name: str,
    paths: dict,
    action: str,
    uploaded_files,
    files_to_remove: List[str] | None = None,
    replace_existing: bool = False,
) -> Dict:
    upload_names = [f.name for f in uploaded_files] if uploaded_files else []
    files_to_remove = files_to_remove or []
    return {
        "module_name": module_name,
        "module_slug": slugify(module_name),
        "action": action,
        "run_started_at": utc_now_iso(),
        "run_finished_at": None,
        "replace_existing": replace_existing,
        "uploaded_files": {
            "requested": upload_names,
            "saved": [],
            "skipped": [],
            "removed": [],
            "unchanged": [],
            "requested_for_removal": files_to_remove,
            "current_resources": list_files(paths["resources"]),
        },
        "last_update": {
            "added_files": [],
            "removed_files": [],
            "timestamp": utc_now_iso(),
            "rebuild_triggered": True,
        },
        "pipeline": {
            key: {
                "label": label,
                "enabled": False,
                "status": "pending",
                "started_at": None,
                "finished_at": None,
            }
            for key, label in PIPELINE_STEPS
        },
        "outputs": {
            "processed_text_files": [],
            "prompt_files": [],
            "search_database_path": str(paths["chroma"]),
        },
        "file_hashes_before": {},
        "file_hashes_after": {},
        "overall_status": "running",
        "error": None,
    }


def mark_stage_started(manifest: Dict, stage_name: str, paths: dict) -> None:
    manifest["pipeline"][stage_name]["enabled"] = True
    manifest["pipeline"][stage_name]["status"] = "running"
    manifest["pipeline"][stage_name]["started_at"] = utc_now_iso()
    write_manifest(paths, manifest)


def mark_stage_finished(manifest: Dict, stage_name: str, paths: dict, status: str) -> None:
    manifest["pipeline"][stage_name]["status"] = status
    manifest["pipeline"][stage_name]["finished_at"] = utc_now_iso()
    write_manifest(paths, manifest)


def compute_file_hash(file_path: Path) -> str:
    import hashlib
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def compute_uploaded_file_hash(uploaded_file) -> str:
    import hashlib
    sha256 = hashlib.sha256()
    sha256.update(uploaded_file.getbuffer())
    return sha256.hexdigest()


def get_current_resource_hashes(resources_dir: Path) -> Dict[str, str]:
    hashes: Dict[str, str] = {}
    if not resources_dir.exists():
        return hashes
    for path in resources_dir.iterdir():
        if path.is_file():
            hashes[path.name] = compute_file_hash(path)
    return hashes


def split_uploaded_files_by_change(uploaded_files, existing_hashes: Dict[str, str]):
    files_to_save = []
    unchanged_files = []
    skipped_unsupported = []

    for uploaded in uploaded_files or []:
        suffix = uploaded.name.rsplit(".", 1)[-1].lower() if "." in uploaded.name else ""
        if suffix not in ALLOWED_EXTENSIONS:
            skipped_unsupported.append(uploaded.name)
            continue

        uploaded_hash = compute_uploaded_file_hash(uploaded)
        existing_hash = existing_hashes.get(uploaded.name)

        if existing_hash == uploaded_hash:
            unchanged_files.append(uploaded.name)
        else:
            files_to_save.append(uploaded)

    return files_to_save, unchanged_files, skipped_unsupported


def clear_directory(path: Path) -> None:
    import shutil
    if not path.exists():
        return
    for item in path.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink(missing_ok=True)


def save_uploaded_files(
    uploaded_files,
    resources_dir: Path,
    replace_existing: bool,
) -> Tuple[int, List[str], List[str]]:
    if replace_existing:
        clear_directory(resources_dir)

    resources_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    skipped: List[str] = []
    saved_names: List[str] = []

    for uploaded in uploaded_files or []:
        suffix = uploaded.name.rsplit(".", 1)[-1].lower() if "." in uploaded.name else ""
        if suffix not in ALLOWED_EXTENSIONS:
            skipped.append(uploaded.name)
            continue

        destination = resources_dir / uploaded.name
        with open(destination, "wb") as f:
            f.write(uploaded.getbuffer())
        saved += 1
        saved_names.append(uploaded.name)

    return saved, skipped, saved_names


def remove_selected_files(resources_dir: Path, files_to_remove: List[str]) -> List[str]:
    removed = []
    for filename in files_to_remove:
        target = resources_dir / filename
        if target.exists() and target.is_file():
            target.unlink()
            removed.append(filename)
    return removed


def generate_prompts_for_module(module_name: str, resources_dir: Path, prompts_dir: Path, model_name: str) -> Tuple[Path, Path, Path]:
    titles = generate_prompt.collect_document_titles(str(resources_dir))

    # Prefer simpler, lower-risk generation paths if available in generate_prompt.py
    if hasattr(generate_prompt, "load_equation_formatting") and hasattr(generate_prompt, "build_system_prompt") and hasattr(generate_prompt, "build_rag_prompt"):
        formatting_rules = generate_prompt.load_equation_formatting()
        topic_scope = "- Core topics derived from the uploaded module materials"

        if hasattr(generate_prompt, "infer_module_scope"):
            api_key = st.secrets["AZURE_OPENAI_API_KEY"]
            endpoint = st.secrets["AZURE_OPENAI_ENDPOINT"]
            client = AzureOpenAI(
                api_key=api_key,
                azure_endpoint=endpoint,
                api_version="2025-01-01-preview",
                default_headers={"api-key": api_key},
            )
            try:
                topic_scope = generate_prompt.infer_module_scope(client, model_name, module_name, titles)
            except Exception:
                topic_scope = "- Core topics derived from the uploaded module materials"

        system_prompt = generate_prompt.build_system_prompt(module_name, topic_scope, formatting_rules)
        rag_prompt = generate_prompt.build_rag_prompt(module_name, topic_scope, formatting_rules)
    else:
        gen_prompt = generate_prompt.build_generation_prompt(module_name, titles)
        api_key = st.secrets["AZURE_OPENAI_API_KEY"]
        endpoint = st.secrets["AZURE_OPENAI_ENDPOINT"]
        client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version="2025-01-01-preview",
            default_headers={"api-key": api_key},
        )
        response = client.chat.completions.create(
            model=model_name,
            temperature=0.3,
            messages=[
                {"role": "system", "content": "You are an expert at writing prompts for RAG-based educational chatbots."},
                {"role": "user", "content": gen_prompt},
            ],
        )
        raw_output = response.choices[0].message.content
        system_prompt, rag_prompt = generate_prompt.parse_generated_output(raw_output)

    prompts_dir.mkdir(parents=True, exist_ok=True)
    system_path = prompts_dir / "system_prompt.txt"
    rag_path = prompts_dir / "rag_prompt.txt"
    module_name_path = prompts_dir / "module_name.txt"
    system_path.write_text(system_prompt, encoding="utf-8")
    rag_path.write_text(rag_prompt, encoding="utf-8")
    module_name_path.write_text(module_name, encoding="utf-8")
    return system_path, rag_path, module_name_path


def show_overview(paths: dict) -> None:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Module files", count_files(paths["resources"]))
    with c2:
        st.metric("Prepared texts", count_files(paths["database"], ".txt"))
    with c3:
        st.metric("Prompt files", count_files(paths["prompts"], ".txt"))
    with c4:
        ready = paths["chroma"].exists() and any(paths["chroma"].iterdir())
        st.metric("Search database", "Ready" if ready else "Not built")


def render_progress(progress_placeholder, pipeline_state: Dict, current_activity: str, elapsed_seconds: float, progress_value: float) -> None:
    with progress_placeholder.container():
        info1, info2 = st.columns([2, 1])
        with info1:
            st.subheader("Build progress")
            st.progress(max(0.0, min(progress_value, 1.0)))
            st.caption(f"Current activity: {current_activity}")
        with info2:
            st.metric("Elapsed time", format_duration(elapsed_seconds))

        for key, label in PIPELINE_STEPS:
            status = pipeline_state[key]["status"]
            if status == "success":
                icon, text = "🟢", "Complete"
            elif status == "running":
                icon, text = "🟡", "In progress"
            elif status == "failed":
                icon, text = "🔴", "Failed"
            else:
                icon, text = "⚪", "Not started"
            st.markdown(f"{icon} **{label}** — {text}")


def execute_pipeline(
    module_name: str,
    prompt_model: str,
    paths: dict,
    manifest: Dict,
    run_processing: bool,
    run_prompt_generation: bool,
    run_vectorisation: bool,
    progress_placeholder,
    processing_mode: str = "full",
    added_files: List[str] | None = None,
    removed_files: List[str] | None = None,
) -> None:
    run_started = time.time()
    total_enabled_steps = int(run_processing) + int(run_prompt_generation) + int(run_vectorisation)
    completed_steps = 0
    current_activity = "Starting build"
    added_files = added_files or []
    removed_files = removed_files or []

    def refresh_progress() -> None:
        progress_value = completed_steps / total_enabled_steps if total_enabled_steps else 1.0
        render_progress(progress_placeholder, manifest["pipeline"], current_activity, time.time() - run_started, progress_value)

    refresh_progress()

    if run_processing:
        current_activity = "Preparing teaching materials"
        mark_stage_started(manifest, "document_post_processing", paths)
        refresh_progress()

        if processing_mode == "incremental":
            update_processed_database_incrementally(paths=paths, added_files=added_files, removed_files=removed_files)
        else:
            process_all_resources(paths)

        manifest["outputs"]["processed_text_files"] = list_files(paths["database"])
        mark_stage_finished(manifest, "document_post_processing", paths, "success")
        completed_steps += 1
        refresh_progress()

    if run_prompt_generation:
        current_activity = "Creating teaching prompts"
        mark_stage_started(manifest, "prompt_generation", paths)
        refresh_progress()

        generate_prompts_for_module(module_name=module_name, resources_dir=paths["resources"], prompts_dir=paths["prompts"], model_name=prompt_model)
        manifest["outputs"]["prompt_files"] = list_files(paths["prompts"])
        mark_stage_finished(manifest, "prompt_generation", paths, "success")
        completed_steps += 1
        refresh_progress()

    if run_vectorisation:
        current_activity = "Building search database"
        mark_stage_started(manifest, "vectorisation", paths)
        refresh_progress()

        build_vector_db(paths["database"], paths["chroma"])
        mark_stage_finished(manifest, "vectorisation", paths, "success")
        completed_steps += 1
        refresh_progress()

    manifest["overall_status"] = "success"
    manifest["run_finished_at"] = utc_now_iso()
    manifest["file_hashes_after"] = get_current_resource_hashes(paths["resources"])
    write_manifest(paths, manifest)

    render_progress(progress_placeholder, manifest["pipeline"], "Build complete", time.time() - run_started, 1.0)
    st.success(f"Your module assistant is ready. Total build time: {format_duration(time.time() - run_started)}.")




def render_phase_1_analytics(module_name: str) -> None:
    def _normalise_label(value: str, fallback: str = "Unknown") -> str:
        value = str(value or "").replace("_", " ").strip()
        if not value:
            return fallback
        return value[:1].upper() + value[1:]

    def _truncate_label(value: str, limit: int = 42) -> str:
        value = str(value or "")
        return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"

    def _format_topic_list(items: list[str]) -> str:
        cleaned = [item for item in items if item]
        if not cleaned:
            return "No dominant topics are visible yet."
        return ", ".join(cleaned[:-1]) + (f" and {cleaned[-1]}" if len(cleaned) > 1 else cleaned[0])

    def _render_briefing_card(title: str, body: str) -> None:
        st.markdown(
            f"""
            <div class="section-card" style="padding: 1.1rem 1.15rem 1.05rem 1.15rem; min-height: 185px;">
                <div class="section-title" style="font-size: 1.02rem; margin-bottom: 0.55rem;">{title}</div>
                <div class="section-subtitle" style="font-size: 0.98rem; line-height: 1.75; color: #334155; margin-bottom: 0;">{body}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    analytics_db_path = APP_DIR / "saved_data" / "question_analytics.db"
    raw_log_path = APP_DIR / "saved_data" / "query_record.txt"
    store = QuestionAnalyticsStore(analytics_db_path)

    auto_imported = 0
    auto_import_error = None
    if raw_log_path.exists():
        try:
            auto_imported = import_legacy_log_into_db(
                db_path=analytics_db_path,
                raw_log_path=raw_log_path,
                module_name=module_name,
                classifier=QuestionAnalyticsClassifier(streamlit_module=st),
                model_name="gpt-4.1-mini",
            )
        except Exception as exc:
            auto_import_error = exc

    st.markdown('<div class="analytics-shell">', unsafe_allow_html=True)
    action_col , _ = st.columns([4.8, 1.2])
    with action_col:
        st.write("")
        st.write("")
        if st.button("Refresh analytics", use_container_width=True):
            st.rerun()

    if auto_import_error is not None:
        st.error(f"Automatic analytics synchronisation failed: {auto_import_error}")
    elif not raw_log_path.exists():
        st.info("Student activity has not been recorded yet. Analytics will appear automatically once questions begin to arrive.")

    df = store.fetch_dataframe()
    if module_name and not df.empty and "module_name" in df.columns:
        module_df = df[(df["module_name"].fillna("") == module_name) | (df["module_name"].fillna("") == "")].copy()
        df = module_df if not module_df.empty else df

    if df.empty:
        st.info("No structured analytics are available yet for this module. The dashboard will populate automatically after the first student questions are captured.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    summary = summarise_question_data(df)
    analysis_df = df.copy()
    analysis_df["timestamp"] = pd.to_datetime(analysis_df["timestamp"], errors="coerce")
    analysis_df = analysis_df.dropna(subset=["timestamp"]).copy()
    analysis_df["date"] = analysis_df["timestamp"].dt.date
    analysis_df["topic_clean"] = analysis_df["topic"].apply(lambda x: _normalise_label(x, "Unknown topic"))
    analysis_df["intent_clean"] = analysis_df["intent"].apply(lambda x: _normalise_label(x, "Unknown intent"))
    analysis_df["question_type_clean"] = analysis_df["question_type"].apply(lambda x: _normalise_label(x, "Unknown type"))
    analysis_df["difficulty_clean"] = analysis_df["difficulty"].apply(lambda x: _normalise_label(x, "Unknown"))
    analysis_df["frustration_clean"] = analysis_df["frustration_level"].apply(lambda x: _normalise_label(x, "Unknown"))

    topic_counts = analysis_df["topic_clean"].value_counts()
    intent_counts = analysis_df["intent_clean"].value_counts()
    difficulty_counts = analysis_df["difficulty_clean"].value_counts()
    frustration_counts = analysis_df["frustration_clean"].value_counts()

    leading_topics = [_truncate_label(topic, 34) for topic in topic_counts.head(3).index.tolist()]
    assessment_share = summary["assessment_share"]
    repeat_topic_count = int((topic_counts > 1).sum())
    high_difficulty_share = float((analysis_df["difficulty_clean"].str.lower() == "high").mean() * 100.0) if not analysis_df.empty else 0.0
    elevated_frustration_share = float((analysis_df["frustration_clean"].str.lower().isin(["medium", "high"])).mean() * 100.0) if not analysis_df.empty else 0.0
    latest_window_days = 7 if len(analysis_df) >= 7 else max(1, len(analysis_df))
    recent_df = analysis_df.sort_values("timestamp", ascending=False).head(latest_window_days)
    recent_topics = recent_df["topic_clean"].value_counts().head(2).index.tolist()
    top_reference = analysis_df[analysis_df["assessment_related"].fillna(0).astype(int) == 1]["referenced_material"].replace("", pd.NA).dropna()
    top_reference_text = top_reference.mode().iloc[0] if not top_reference.empty else "No single worksheet or tutorial reference dominates yet"
    example_question = analysis_df.sort_values("timestamp", ascending=False)["query_text"].iloc[0]
    common_insight = analysis_df["lecturer_insight"].dropna()
    common_insight_text = common_insight.iloc[0] if not common_insight.empty else "Review recent student queries for patterns in understanding."

    briefing_cols = st.columns(3, gap="large")
    with briefing_cols[0]:
        _render_briefing_card(
            "Learning overview",
            f"{summary['total_questions']} student question(s) have been captured so far. The strongest current demand is around {_format_topic_list(leading_topics)}. The most common request pattern is {_normalise_label(summary['top_intent'], 'general support').lower()}, which indicates the kind of help students are seeking most often.",
        )
    with briefing_cols[1]:
        _render_briefing_card(
            "Assessment and performance signals",
            f"{assessment_share:.0f}% of recorded questions are linked to assessed work, tutorials, or specific question parts. {high_difficulty_share:.0f}% of questions are currently tagged as high difficulty, while {elevated_frustration_share:.0f}% show medium or high frustration signals. This gives an early indication of where learners may be struggling to progress independently.",
        )
    with briefing_cols[2]:
        _render_briefing_card(
            "Recommended lecturer attention",
            f"There are {repeat_topic_count} repeat topic cluster(s) at present. Recent activity is concentrated on {_format_topic_list([_truncate_label(t, 30) for t in recent_topics])}. The most visible assessment reference is {top_reference_text}. A useful immediate action would be to review whether this area needs a clearer explanation, a worked example, or a short recap in the next teaching interaction.",
        )

    st.markdown(
        f"""
        <div class="section-card" style="padding: 1.1rem 1.2rem 1.05rem 1.2rem; margin-top: 0.25rem;">
            <div class="section-title" style="font-size: 1.04rem; margin-bottom: 0.45rem;">Lecturer briefing</div>
            <div class="section-subtitle" style="font-size: 0.98rem; color: #334155; line-height: 1.8; margin-bottom: 0;">
                Current question activity suggests that students are primarily requesting <strong>{_normalise_label(summary['top_intent'], 'general support').lower()}</strong> rather than broad exploratory help.
                The most prominent topic is <strong>{_truncate_label(_normalise_label(summary['top_topic'], 'Unknown topic'), 42)}</strong>, and the present question profile points to <strong>{difficulty_counts.index[0].lower() if not difficulty_counts.empty else 'mixed'}</strong>-level demand overall.
                The latest student query was: <em>“{_truncate_label(example_question, 120)}”</em>. Lecturer-facing interpretation: {common_insight_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    chart_theme = {
        "view": {"stroke": None},
        "axis": {
            "labelColor": "#475569",
            "titleColor": "#334155",
            "gridColor": "#e2e8f0",
            "domain": False,
            "tickColor": "#cbd5e1",
            "labelFontSize": 12,
            "titleFontSize": 12,
            "labelPadding": 8,
            "titlePadding": 10,
        },
        "legend": {
            "labelColor": "#475569",
            "titleColor": "#334155",
            "labelFontSize": 12,
            "titleFontSize": 12,
            "orient": "bottom",
        },
        "title": {
            "fontSize": 15,
            "fontWeight": 700,
            "color": "#0f172a",
            "anchor": "start",
        },
    }

    top_row_left, top_row_right = st.columns(2, gap="large")

    with top_row_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Topic demand</div><div class="section-subtitle">Most frequently raised themes across current student activity.</div>', unsafe_allow_html=True)
        topic_chart_df = topic_counts.head(6).rename_axis("topic").reset_index(name="questions")
        topic_chart_df["topic_short"] = topic_chart_df["topic"].apply(lambda x: _truncate_label(x, 34))
        topic_chart = alt.Chart(topic_chart_df).mark_bar(size=24, cornerRadius=6).encode(
            x=alt.X("questions:Q", title="Questions", axis=alt.Axis(tickMinStep=1, grid=True)),
            y=alt.Y("topic_short:N", sort='-x', title=None, axis=alt.Axis(labelLimit=240)),
            color=alt.value("#1d4ed8"),
            tooltip=[alt.Tooltip("topic:N", title="Topic"), alt.Tooltip("questions:Q", title="Questions")],
        ).properties(height=280)
        st.altair_chart(topic_chart.configure(**chart_theme), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with top_row_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Question volume over time</div><div class="section-subtitle">Daily question traffic to help spot peaks in support demand.</div>', unsafe_allow_html=True)
        daily_counts = analysis_df.groupby("date", dropna=True).size().reset_index(name="questions")
        daily_counts["date"] = pd.to_datetime(daily_counts["date"], errors="coerce")
        line_chart = alt.Chart(daily_counts).mark_line(point=alt.OverlayMarkDef(filled=True, size=70), strokeWidth=3).encode(
            x=alt.X("date:T", title="Date", axis=alt.Axis(format="%d %b", labelAngle=0, grid=False)),
            y=alt.Y("questions:Q", title="Questions", axis=alt.Axis(tickMinStep=1, grid=True)),
            color=alt.value("#0f172a"),
            tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("questions:Q", title="Questions")],
        ).properties(height=280)
        st.altair_chart(line_chart.configure(**chart_theme), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    bottom_row_left, bottom_row_right = st.columns(2, gap="large")

    with bottom_row_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Support profile</div><div class="section-subtitle">Question intent segmented by question type.</div>', unsafe_allow_html=True)
        intent_question = pd.crosstab(analysis_df["intent_clean"], analysis_df["question_type_clean"])
        intent_long = intent_question.reset_index().melt(id_vars="intent_clean", var_name="question_type", value_name="count")
        intent_long = intent_long[intent_long["count"] > 0]
        intent_long["intent_short"] = intent_long["intent_clean"].apply(lambda x: _truncate_label(x, 28))
        grouped_chart = alt.Chart(intent_long).mark_bar(size=24, cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("intent_short:N", title="Intent", axis=alt.Axis(labelAngle=0, labelLimit=180)),
            y=alt.Y("count:Q", title="Questions", axis=alt.Axis(tickMinStep=1, grid=True)),
            color=alt.Color(
                "question_type:N",
                title="Question type",
                scale=alt.Scale(domain=sorted(intent_long["question_type"].unique().tolist()), range=["#1d4ed8", "#60a5fa", "#93c5fd", "#cbd5e1", "#0f172a"][:len(intent_long["question_type"].unique())]),
            ),
            xOffset="question_type:N",
            tooltip=[
                alt.Tooltip("intent_clean:N", title="Intent"),
                alt.Tooltip("question_type:N", title="Question type"),
                alt.Tooltip("count:Q", title="Questions"),
            ],
        ).properties(height=300)
        st.altair_chart(grouped_chart.configure(**chart_theme), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with bottom_row_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Topic activity by week</div><div class="section-subtitle">Weekly concentration of question activity to highlight developing pressure points.</div>', unsafe_allow_html=True)
        topic_week = analysis_df.copy()
        topic_week["week"] = topic_week["timestamp"].dt.to_period("W").astype(str)
        heatmap_long = topic_week.groupby(["topic_clean", "week"], dropna=False).size().reset_index(name="count").rename(columns={"topic_clean": "topic"})
        heatmap_long["topic_short"] = heatmap_long["topic"].apply(lambda x: _truncate_label(x, 26))
        heatmap = alt.Chart(heatmap_long).mark_rect().encode(
            x=alt.X("week:N", title="Week", axis=alt.Axis(labelAngle=0, labelLimit=120)),
            y=alt.Y("topic_short:N", title=None, sort='-x', axis=alt.Axis(labelLimit=180)),
            color=alt.Color("count:Q", title="Questions", scale=alt.Scale(range=["#dbeafe", "#93c5fd", "#2563eb"])),
            tooltip=[alt.Tooltip("topic:N", title="Topic"), alt.Tooltip("week:N", title="Week"), alt.Tooltip("count:Q", title="Questions")],
        ).properties(height=max(220, min(320, 40 * heatmap_long["topic_short"].nunique())))
        st.altair_chart(heatmap.configure(**chart_theme), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    lower_table_left, lower_table_right = st.columns(2, gap="large")
    with lower_table_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Recent representative questions</div><div class="section-subtitle">Recent student queries with structured interpretation for the lecturer.</div>', unsafe_allow_html=True)
        representative = (
            analysis_df[["timestamp", "topic_clean", "intent_clean", "difficulty_clean", "query_text", "lecturer_insight"]]
            .sort_values("timestamp", ascending=False)
            .head(8)
            .rename(columns={
                "timestamp": "Time",
                "topic_clean": "Topic",
                "intent_clean": "Intent",
                "difficulty_clean": "Difficulty",
                "query_text": "Student question",
                "lecturer_insight": "Lecturer insight",
            })
        )
        representative["Time"] = representative["Time"].dt.strftime("%d %b %Y, %H:%M")
        st.dataframe(representative, use_container_width=True, hide_index=True, height=320)
        st.markdown('</div>', unsafe_allow_html=True)

    with lower_table_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Topic priorities</div><div class="section-subtitle">Structured summary of topics that may merit clarification or reinforcement.</div>', unsafe_allow_html=True)
        topic_summary = (
            analysis_df.groupby("topic_clean", dropna=False)
            .agg(
                Questions=("event_id", "count"),
                Primary_intent=("intent_clean", lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"),
                Typical_difficulty=("difficulty_clean", lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"),
                Example_question=("query_text", "first"),
            )
            .reset_index()
            .sort_values(["Questions", "topic_clean"], ascending=[False, True])
            .head(8)
            .rename(columns={"topic_clean": "Topic", "Primary_intent": "Primary intent", "Typical_difficulty": "Typical difficulty", "Example_question": "Example question"})
        )
        st.dataframe(topic_summary, use_container_width=True, hide_index=True, height=320)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ---------- UI ----------
st.markdown("""
<div class="app-hero">
    <h1>Teaching App Module Builder</h1>
    <p>Configure, maintain, and monitor your module assistant from a single academic workspace, with integrated analytics designed to reveal how students are engaging with teaching content and where additional support may be required.</p>
</div>
""", unsafe_allow_html=True)

nav_left, nav_right = st.columns([1.55, 1.15])
with nav_left:
    view_mode = st.radio(
        "Workspace view",
        ["Module builder", "Module analytics"],
        horizontal=True,
        label_visibility="collapsed",
    )

if view_mode == "Module analytics":
    current_module_name = resolve_module_name()
    render_phase_1_analytics(current_module_name)
else:

    with st.sidebar:
        st.title("📘 How to use")
        st.markdown(
            """
            <div style="background-color: #111111; padding: 12px; border-radius: 8px; margin-bottom: 12px;">
                <b>Step 1 — Build your assistant</b><br><br>
                - Enter your module name<br>
                - Upload your teaching materials<br>
                - Click <b>Build Module Assistant</b><br><br>
                <i>Use this when creating your assistant for the first time or making major changes.</i>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div style="background-color: #111111; padding: 12px; border-radius: 8px; margin-bottom: 12px;">
                <b>Step 2 — Update your assistant</b><br><br>
                - Add or remove materials<br>
                - Click <b>Update Module Assistant</b><br><br>
                <i>Use this to keep your assistant up to date during the semester.</i>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div style="background-color: #111111; padding: 12px; border-radius: 8px; margin-bottom: 12px;">
                <b>What the system does</b><br><br>
                • Organises your materials<br>
                • Prepares them for AI use<br>
                • Builds a searchable knowledge base<br>
                • Builds prompts during the initial build
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div style="background-color: #111111; padding: 12px; border-radius: 8px;">
                <b>Tips</b><br><br>
                • Upload clear, well-structured materials<br>
                • Keep file names simple and descriptive<br>
                • Avoid duplicate files<br>
                • Rebuild if you make major changes
            </div>
            """,
            unsafe_allow_html=True,
        )

    module_name = resolve_module_name()

    st.markdown("### Module")
    if module_name:
        st.success(f"Current module: {module_name}")
    else:
        st.info("Enter the module name below before building the assistant for the first time.")

    module_name_input = st.text_input(
        "Module name",
        value=module_name,
        placeholder="e.g. Intelligent Vehicle Design",
        help="Enter the module name when building the assistant for the first time. It will be saved and reused for future updates.",
    )
    module_name = sanitise_module_name(module_name_input)
    st.session_state["module_name"] = module_name

    paths = ensure_module_dirs(module_name, WORKSPACE_ROOT) if module_name else None
    if paths is not None:
        show_overview(paths)
    else:
        st.warning("Please enter a module name to continue.")

    st.markdown("### Teaching materials")
    uploaded_files = st.file_uploader(
        "Upload teaching materials",
        type=sorted(ALLOWED_EXTENSIONS),
        accept_multiple_files=True,
        help="Upload lecture notes, slides, handouts, notebooks, code, or other module materials.",
    )

    st.markdown("### Remove existing materials")
    if paths is not None:
        existing_files = list_files(paths["resources"])
        if existing_files:
            files_to_remove = st.multiselect(
                "Select materials to remove",
                existing_files,
                help="Choose any existing files you want to remove before rebuilding the assistant.",
            )
        else:
            files_to_remove = []
            st.info("No existing materials found for this module yet.")
    else:
        files_to_remove = []
        st.info("Enter a module name first to view or remove existing materials.")

    col_a, col_b = st.columns(2)
    with col_a:
        build_button = st.button("Build Module Assistant", type="primary", use_container_width=True)
    with col_b:
        update_button = st.button("Update Module Assistant", use_container_width=True)

    progress_placeholder = st.empty()
    result_placeholder = st.empty()

    if build_button:
        module_name = sanitise_module_name(st.session_state.get("module_name", ""))

        if not module_name:
            st.error("Please enter the module name before building the assistant.")
        elif not uploaded_files:
            st.error("Please upload at least one file to build the module assistant.")
        else:
            paths = ensure_module_dirs(module_name, WORKSPACE_ROOT)
            manifest = initialise_manifest(
                module_name=module_name,
                paths=paths,
                action="build",
                uploaded_files=uploaded_files,
                files_to_remove=[],
                replace_existing=True,
            )
            write_manifest(paths, manifest)

            try:
                saved, skipped, saved_names = save_uploaded_files(uploaded_files, paths["resources"], replace_existing=True)
                manifest["uploaded_files"]["saved"] = saved_names
                manifest["uploaded_files"]["skipped"] = skipped
                manifest["uploaded_files"]["current_resources"] = list_files(paths["resources"])
                manifest["last_update"]["added_files"] = saved_names
                write_manifest(paths, manifest)

                if skipped:
                    st.warning("Skipped unsupported files: " + ", ".join(skipped))

                execute_pipeline(
                    module_name=module_name,
                    prompt_model=prompt_model,
                    paths=paths,
                    manifest=manifest,
                    run_processing=True,
                    run_prompt_generation=True,
                    run_vectorisation=True,
                    progress_placeholder=progress_placeholder,
                    processing_mode="full",
                    added_files=saved_names,
                    removed_files=[],
                )

                with result_placeholder.container():
                    show_overview(paths)

            except Exception as exc:
                for stage_name, _ in PIPELINE_STEPS:
                    if manifest["pipeline"][stage_name]["status"] == "running":
                        mark_stage_finished(manifest, stage_name, paths, "failed")
                manifest["overall_status"] = "failed"
                manifest["error"] = str(exc)
                manifest["run_finished_at"] = utc_now_iso()
                write_manifest(paths, manifest)
                st.exception(exc)

    if update_button:
        module_name = resolve_module_name()

        if not module_name:
            st.error("No saved module name was found. Please build the module assistant first.")
        else:
            paths = ensure_module_dirs(module_name, WORKSPACE_ROOT)

            if count_files(paths["resources"]) == 0:
                st.error("No existing module assistant was found. Please use Build Module Assistant first.")
            elif not uploaded_files and not files_to_remove:
                st.error("Please upload files to add/update or select files to remove before updating the module assistant.")
            else:
                manifest = initialise_manifest(
                    module_name=module_name,
                    paths=paths,
                    action="update",
                    uploaded_files=uploaded_files,
                    files_to_remove=files_to_remove,
                    replace_existing=False,
                )
                manifest["file_hashes_before"] = get_current_resource_hashes(paths["resources"])
                write_manifest(paths, manifest)

                try:
                    existing_hashes = manifest["file_hashes_before"]
                    files_to_save, unchanged_files, skipped_unsupported = split_uploaded_files_by_change(uploaded_files, existing_hashes)

                    removed_files = remove_selected_files(paths["resources"], files_to_remove)
                    manifest["uploaded_files"]["removed"] = removed_files
                    manifest["last_update"]["removed_files"] = removed_files

                    saved_names: List[str] = []
                    skipped = list(skipped_unsupported)

                    if files_to_save:
                        _, save_skipped, saved_names = save_uploaded_files(files_to_save, paths["resources"], replace_existing=False)
                        skipped.extend(save_skipped)

                    manifest["uploaded_files"]["saved"] = saved_names
                    manifest["uploaded_files"]["skipped"] = skipped
                    manifest["uploaded_files"]["unchanged"] = unchanged_files
                    manifest["last_update"]["added_files"] = saved_names
                    manifest["uploaded_files"]["current_resources"] = list_files(paths["resources"])
                    manifest["file_hashes_after"] = get_current_resource_hashes(paths["resources"])

                    if not saved_names and not removed_files:
                        manifest["overall_status"] = "success"
                        manifest["run_finished_at"] = utc_now_iso()
                        manifest["last_update"]["rebuild_triggered"] = False
                        write_manifest(paths, manifest)

                        if unchanged_files:
                            st.info("No material changes detected. Unchanged files skipped: " + ", ".join(unchanged_files))
                        else:
                            st.info("No material changes detected. The pipeline was not rebuilt.")

                        with result_placeholder.container():
                            show_overview(paths)
                    else:
                        write_manifest(paths, manifest)

                        if unchanged_files:
                            st.info("Unchanged files skipped: " + ", ".join(unchanged_files))
                        if skipped:
                            st.warning("Skipped unsupported files: " + ", ".join(skipped))

                        execute_pipeline(
                            module_name=module_name,
                            prompt_model=prompt_model,
                            paths=paths,
                            manifest=manifest,
                            run_processing=True,
                            run_prompt_generation=False,
                            run_vectorisation=True,
                            progress_placeholder=progress_placeholder,
                            processing_mode="incremental",
                            added_files=saved_names,
                            removed_files=removed_files,
                        )

                        with result_placeholder.container():
                            show_overview(paths)

                except Exception as exc:
                    for stage_name, _ in PIPELINE_STEPS:
                        if manifest["pipeline"][stage_name]["status"] == "running":
                            mark_stage_finished(manifest, stage_name, paths, "failed")
                    manifest["overall_status"] = "failed"
                    manifest["error"] = str(exc)
                    manifest["run_finished_at"] = utc_now_iso()
                    write_manifest(paths, manifest)
                    st.exception(exc)
