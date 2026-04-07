from __future__ import annotations

import json
import os
import re
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = APP_DIR / "saved_data"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "question_analytics.db"
DEFAULT_RAW_LOG_PATH = DEFAULT_DATA_DIR / "query_record.txt"


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS student_question_events (
    event_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    module_name TEXT,
    conversation_id TEXT,
    student_urn TEXT,
    query_text TEXT NOT NULL,
    response_text TEXT,
    has_attachment INTEGER NOT NULL DEFAULT 0,
    attachment_type TEXT,
    retrieval_mode TEXT,
    llm_model TEXT,
    assistant_response_length INTEGER,
    topic TEXT,
    intent TEXT,
    question_type TEXT,
    blooms_level TEXT,
    difficulty TEXT,
    assessment_related INTEGER NOT NULL DEFAULT 0,
    referenced_material TEXT,
    frustration_level TEXT,
    misconception_tags TEXT,
    lecturer_insight TEXT,
    confidence_score REAL,
    analytics_source TEXT NOT NULL DEFAULT 'live',
    raw_payload_json TEXT,
    created_at TEXT NOT NULL
);
"""


@dataclass
class AnalyticsConfig:
    db_path: Path = DEFAULT_DB_PATH
    raw_log_path: Path = DEFAULT_RAW_LOG_PATH


@dataclass(frozen=True)
class QuestionEvent:
    event_id: str
    timestamp: str
    module_name: str
    conversation_id: str
    student_urn: Optional[str]
    query_text: str
    response_text: Optional[str]
    has_attachment: int
    attachment_type: Optional[str]
    retrieval_mode: str
    llm_model: str
    assistant_response_length: Optional[int]
    topic: str
    intent: str
    question_type: str
    blooms_level: str
    difficulty: str
    assessment_related: int
    referenced_material: str
    frustration_level: str
    misconception_tags: str
    lecturer_insight: str
    confidence_score: Optional[float] = None
    analytics_source: str = "live"
    raw_payload_json: Optional[str] = None
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        if not payload["created_at"]:
            payload["created_at"] = datetime.utcnow().isoformat(timespec="seconds")
        if not payload["raw_payload_json"]:
            payload["raw_payload_json"] = json.dumps(payload, ensure_ascii=False)
        return payload


@dataclass(frozen=True)
class TopicInsight:
    topic: str
    volume: int
    frustration_rate: float
    assessment_share: float
    likely_misconceptions: List[str]


class QuestionAnalyticsStore:
    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            self._ensure_optional_columns(conn)

    def _ensure_optional_columns(self, conn: sqlite3.Connection) -> None:
        existing_columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(student_question_events)").fetchall()
        }

        required_columns = {
            "student_urn": "TEXT",
            "response_text": "TEXT",
            "confidence_score": "REAL",
        }

        for column_name, column_type in required_columns.items():
            if column_name not in existing_columns:
                conn.execute(
                    f"ALTER TABLE student_question_events ADD COLUMN {column_name} {column_type}"
                )

    def insert_event(self, event: Dict[str, Any] | QuestionEvent) -> None:
        if isinstance(event, QuestionEvent):
            payload = event.to_dict()
        else:
            payload = dict(event)
            payload.setdefault("event_id", str(uuid.uuid4()))
            payload.setdefault("created_at", datetime.utcnow().isoformat(timespec="seconds"))
            payload.setdefault("analytics_source", "live")
            payload.setdefault("raw_payload_json", json.dumps(payload, ensure_ascii=False))

        columns = [
            "event_id", "timestamp", "module_name", "conversation_id", "student_urn",
            "query_text", "response_text", "has_attachment", "attachment_type",
            "retrieval_mode", "llm_model", "assistant_response_length", "topic",
            "intent", "question_type", "blooms_level", "difficulty",
            "assessment_related", "referenced_material", "frustration_level",
            "misconception_tags", "lecturer_insight", "confidence_score",
            "analytics_source", "raw_payload_json", "created_at"
        ]
        values = [payload.get(col) for col in columns]
        placeholders = ", ".join(["?"] * len(columns))

        with self._connect() as conn:
            conn.execute(
                f"INSERT OR REPLACE INTO student_question_events ({', '.join(columns)}) VALUES ({placeholders})",
                values,
            )

    def fetch_dataframe(self):
        import pandas as pd

        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT * FROM student_question_events ORDER BY datetime(timestamp) DESC, created_at DESC",
                conn,
            )
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        return df

    def get_total_events(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM student_question_events").fetchone()
        return int(row["c"]) if row else 0

    def get_topic_rollup(self, days: int = 30):
        import pandas as pd

        df = self.fetch_dataframe()
        if df.empty:
            return df

        cutoff = pd.Timestamp.now() - pd.Timedelta(days=days)
        if "timestamp" in df.columns:
            df = df[df["timestamp"] >= cutoff]

        if df.empty:
            return df

        grouped = (
            df.groupby("topic", dropna=False)
            .agg(
                volume=("topic", "size"),
                avg_response_length=("assistant_response_length", "mean"),
                assessment_share=("assessment_related", "mean"),
            )
            .reset_index()
            .sort_values("volume", ascending=False)
        )
        return grouped

    def get_student_rollup(self, student_urn: str):
        df = self.fetch_dataframe()
        if df.empty or "student_urn" not in df.columns:
            return df
        return df[df["student_urn"] == student_urn].copy()

    def get_material_reference_rollup(self):
        df = self.fetch_dataframe()
        if df.empty:
            return df
        df = df[df["referenced_material"].fillna("").astype(str).str.strip() != ""].copy()
        if df.empty:
            return df
        return (
            df.groupby("referenced_material", dropna=False)
            .size()
            .reset_index(name="volume")
            .sort_values("volume", ascending=False)
        )


class QuestionAnalyticsClassifier:
    def __init__(self, streamlit_module=None):
        self.st = streamlit_module

    def _get_azure_client(self):
        if self.st is None:
            return None
        try:
            from openai import AzureOpenAI
            api_key = self.st.secrets["AZURE_OPENAI_API_KEY"]
            endpoint = self.st.secrets["AZURE_OPENAI_ENDPOINT"]
            return AzureOpenAI(
                api_key=api_key,
                azure_endpoint=endpoint,
                api_version="2025-01-01-preview",
                default_headers={"api-key": api_key},
            )
        except Exception:
            return None

    def classify(self, query_text: str, module_name: str = "", model_name: str = "gpt-4.1-mini") -> Dict[str, Any]:
        query_text = (query_text or "").strip()
        if not query_text:
            return self._fallback(query_text)

        client = self._get_azure_client()
        if client is None:
            return self._fallback(query_text)

        schema = {
            "type": "object",
            "properties": {
                "topic": {"type": "string"},
                "intent": {"type": "string"},
                "question_type": {"type": "string"},
                "blooms_level": {"type": "string"},
                "difficulty": {"type": "string"},
                "assessment_related": {"type": "boolean"},
                "referenced_material": {"type": "string"},
                "frustration_level": {"type": "string"},
                "misconception_tags": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "lecturer_insight": {"type": "string"}
            },
            "required": [
                "topic", "intent", "question_type", "blooms_level", "difficulty",
                "assessment_related", "referenced_material", "frustration_level",
                "misconception_tags", "lecturer_insight"
            ],
            "additionalProperties": False
        }

        prompt = f"""
You are analysing student learning questions for a lecturer dashboard.
Return a compact JSON object only.

Module: {module_name or 'Unknown module'}
Student question: {query_text}

Use these label sets where possible:
- intent: concept_explanation, worked_solution, clarification, revision_support, coding_help, mathematical_derivation, administrative, other
- question_type: conceptual, procedural, mathematical, coding, factual, other
- blooms_level: remember, understand, apply, analyse, evaluate, create
- difficulty: low, medium, high
- frustration_level: low, medium, high

Rules:
- topic should be a short phrase.
- referenced_material should capture tutorial, worksheet, question number, or part number when mentioned; otherwise use an empty string.
- lecturer_insight should be one sentence explaining what the lecturer should notice.
- misconception_tags should be a short list and may be empty.
""".strip()
        try:
            response = client.responses.create(
                model=model_name,
                input=[
                    {"role": "system", "content": "You produce strict JSON for analytics."},
                    {"role": "user", "content": prompt},
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "question_analytics",
                        "schema": schema,
                        "strict": True,
                    }
                },
            )
            content = getattr(response, "output_text", "") or ""
            if not content:
                return self._fallback(query_text)
            parsed = json.loads(content)
            parsed["misconception_tags"] = ", ".join(parsed.get("misconception_tags", []))
            return parsed
        except Exception:
            return self._fallback(query_text)

    def classify_batch(
        self,
        queries: List[str],
        module_name: str = "",
        model_name: str = "gpt-4.1-mini",
    ) -> List[Dict[str, Any]]:
        return [
            self.classify(query_text=q, module_name=module_name, model_name=model_name)
            for q in queries
        ]

    def _fallback(self, query_text: str) -> Dict[str, Any]:
        text = (query_text or "").lower()
        referenced_material = self._extract_material_reference(query_text)

        if any(token in text for token in ["solve", "calculate", "derive", "part", "question", "tutorial"]):
            intent = "worked_solution"
            question_type = "procedural"
            blooms_level = "apply"
            difficulty = "medium"
        elif any(token in text for token in ["what is", "define", "explain", "difference between", "why"]):
            intent = "concept_explanation"
            question_type = "conceptual"
            blooms_level = "understand"
            difficulty = "low"
        elif any(token in text for token in ["code", "python", "bug", "error"]):
            intent = "coding_help"
            question_type = "coding"
            blooms_level = "apply"
            difficulty = "medium"
        else:
            intent = "other"
            question_type = "other"
            blooms_level = "understand"
            difficulty = "medium"

        frustration_level = "medium" if any(token in text for token in ["stuck", "confused", "don't understand", "hard"]) else "low"
        topic = self._extract_topic(query_text)
        insight = f"Students are asking about {topic}; review whether this area needs a clearer explanation or worked example."

        return {
            "topic": topic,
            "intent": intent,
            "question_type": question_type,
            "blooms_level": blooms_level,
            "difficulty": difficulty,
            "assessment_related": bool(referenced_material),
            "referenced_material": referenced_material,
            "frustration_level": frustration_level,
            "misconception_tags": "",
            "lecturer_insight": insight,
        }

    @staticmethod
    def _extract_material_reference(query_text: str) -> str:
        patterns = [
            r"(tutorial\s*\d+(?:\s*question\s*\d+)?(?:\s*part\s*\d+)?)",
            r"(worksheet\s*\d+(?:\s*question\s*\d+)?)",
            r"(question\s*\d+(?:\s*part\s*\d+)?)",
            r"(lecture\s*\d+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, query_text, flags=re.IGNORECASE)
            if match:
                return match.group(1)
        return ""

    @staticmethod
    def _extract_topic(query_text: str) -> str:
        cleaned = re.sub(r"\s+", " ", (query_text or "").strip())
        cleaned = re.sub(r"^(what is|explain|solve|help me with|can you|please)\s+", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"[?.!]+$", "", cleaned).strip()
        if len(cleaned) <= 60:
            return cleaned or "general question"
        return cleaned[:57].rstrip() + "..."


class LecturerInsightEngine:
    def summarise_question_data(self, df) -> Dict[str, Any]:
        return summarise_question_data(df)

    def detect_struggling_topics(self, df, min_volume: int = 3) -> List[TopicInsight]:
        if df is None or df.empty:
            return []

        working = df.copy()
        working["topic"] = working["topic"].fillna("Unknown")
        working["frustration_level"] = working["frustration_level"].fillna("low")
        working["assessment_related"] = working["assessment_related"].fillna(0).astype(int)
        working["misconception_tags"] = working["misconception_tags"].fillna("")

        insights: List[TopicInsight] = []

        for topic, group in working.groupby("topic"):
            volume = len(group)
            if volume < min_volume:
                continue

            frustration_rate = float((group["frustration_level"].str.lower() == "high").mean())
            assessment_share = float(group["assessment_related"].mean())

            misconceptions: List[str] = []
            for raw in group["misconception_tags"]:
                for tag in str(raw).split(","):
                    clean = tag.strip()
                    if clean:
                        misconceptions.append(clean)

            misconception_counts: Dict[str, int] = {}
            for tag in misconceptions:
                misconception_counts[tag] = misconception_counts.get(tag, 0) + 1

            likely_misconceptions = sorted(
                misconception_counts,
                key=misconception_counts.get,
                reverse=True,
            )[:5]

            insights.append(
                TopicInsight(
                    topic=topic,
                    volume=volume,
                    frustration_rate=frustration_rate,
                    assessment_share=assessment_share,
                    likely_misconceptions=likely_misconceptions,
                )
            )

        insights.sort(
            key=lambda item: (
                item.frustration_rate,
                item.volume,
                item.assessment_share,
            ),
            reverse=True,
        )
        return insights

    def detect_material_gaps(self, df) -> List[Dict[str, Any]]:
        if df is None or df.empty:
            return []

        working = df.copy()
        working["referenced_material"] = working["referenced_material"].fillna("").astype(str)
        working["frustration_level"] = working["frustration_level"].fillna("low").astype(str)

        filtered = working[working["referenced_material"].str.strip() != ""]
        if filtered.empty:
            return []

        output: List[Dict[str, Any]] = []
        for material, group in filtered.groupby("referenced_material"):
            volume = len(group)
            high_frustration = float((group["frustration_level"].str.lower() == "high").mean())
            topics = sorted(set(group["topic"].fillna("Unknown").astype(str).tolist()))

            output.append(
                {
                    "referenced_material": material,
                    "volume": volume,
                    "high_frustration_rate": high_frustration,
                    "topics": topics[:5],
                }
            )

        output.sort(
            key=lambda item: (item["high_frustration_rate"], item["volume"]),
            reverse=True,
        )
        return output

    def detect_student_risk_flags(self, df) -> List[Dict[str, Any]]:
        if df is None or df.empty or "student_urn" not in df.columns:
            return []

        working = df.copy()
        working["student_urn"] = working["student_urn"].fillna("").astype(str)
        working["frustration_level"] = working["frustration_level"].fillna("low").astype(str)

        filtered = working[working["student_urn"].str.strip() != ""]
        if filtered.empty:
            return []

        output: List[Dict[str, Any]] = []
        for student_urn, group in filtered.groupby("student_urn"):
            volume = len(group)
            high_frustration_rate = float((group["frustration_level"].str.lower() == "high").mean())
            difficult_share = float((group["difficulty"].fillna("").astype(str).str.lower() == "high").mean())
            repeated_topics = int(group["topic"].fillna("Unknown").value_counts().gt(1).sum())

            if volume < 3:
                continue

            output.append(
                {
                    "student_urn": student_urn,
                    "volume": volume,
                    "high_frustration_rate": high_frustration_rate,
                    "difficult_share": difficult_share,
                    "repeated_topics": repeated_topics,
                }
            )

        output.sort(
            key=lambda item: (
                item["high_frustration_rate"],
                item["difficult_share"],
                item["repeated_topics"],
                item["volume"],
            ),
            reverse=True,
        )
        return output


def build_question_event(
    query_text: str,
    response_text: str,
    module_name: str,
    conversation_id: str,
    retrieval_mode: str,
    model_name: str,
    uploaded_file=None,
    classifier: Optional[QuestionAnalyticsClassifier] = None,
    student_urn: Optional[str] = None,
    confidence_score: Optional[float] = None,
) -> Dict[str, Any]:
    timestamp = datetime.now().isoformat(timespec="seconds")
    has_attachment = uploaded_file is not None
    attachment_type = None
    if uploaded_file is not None and getattr(uploaded_file, "name", None):
        attachment_type = uploaded_file.name.rsplit(".", 1)[-1].lower() if "." in uploaded_file.name else "file"

    classifier = classifier or QuestionAnalyticsClassifier()
    labels = classifier.classify(query_text=query_text, module_name=module_name, model_name=model_name)

    return {
        "event_id": str(uuid.uuid4()),
        "timestamp": timestamp,
        "module_name": module_name,
        "conversation_id": conversation_id,
        "student_urn": student_urn,
        "query_text": query_text,
        "response_text": response_text,
        "has_attachment": int(has_attachment),
        "attachment_type": attachment_type,
        "retrieval_mode": retrieval_mode,
        "llm_model": model_name,
        "assistant_response_length": len(response_text or ""),
        "topic": labels.get("topic", "general question"),
        "intent": labels.get("intent", "other"),
        "question_type": labels.get("question_type", "other"),
        "blooms_level": labels.get("blooms_level", "understand"),
        "difficulty": labels.get("difficulty", "medium"),
        "assessment_related": int(bool(labels.get("assessment_related", False))),
        "referenced_material": labels.get("referenced_material", ""),
        "frustration_level": labels.get("frustration_level", "low"),
        "misconception_tags": labels.get("misconception_tags", ""),
        "lecturer_insight": labels.get("lecturer_insight", ""),
        "confidence_score": confidence_score,
    }


def append_legacy_query_log(raw_log_path: Path | str, query_text: str, uploaded_file=None) -> None:
    raw_log_path = Path(raw_log_path)
    raw_log_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    file_indicator = ""
    if uploaded_file is not None:
        ext = uploaded_file.name.rsplit(".", 1)[-1].lower() if "." in uploaded_file.name else "file"
        file_indicator = f" [with {ext.upper()}]"
    with raw_log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"[{timestamp}] {query_text}{file_indicator}\n")


def parse_legacy_query_log(raw_log_path: Path | str) -> List[Dict[str, Any]]:
    raw_log_path = Path(raw_log_path)
    if not raw_log_path.exists():
        return []

    rows: List[Dict[str, Any]] = []
    pattern = re.compile(r"^\[(?P<timestamp>[^\]]+)\]\s*(?P<query>.*?)(?:\s*\[with\s+(?P<attachment>[^\]]+)\])?\s*$")
    for line in raw_log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        match = pattern.match(line)
        if not match:
            continue
        rows.append(
            {
                "timestamp": match.group("timestamp"),
                "query_text": match.group("query"),
                "attachment_type": (match.group("attachment") or "").lower(),
                "has_attachment": int(bool(match.group("attachment"))),
            }
        )
    return rows


def import_legacy_log_into_db(
    db_path: Path | str = DEFAULT_DB_PATH,
    raw_log_path: Path | str = DEFAULT_RAW_LOG_PATH,
    module_name: str = "",
    classifier: Optional[QuestionAnalyticsClassifier] = None,
    model_name: str = "gpt-4.1-mini",
) -> int:
    store = QuestionAnalyticsStore(db_path)
    classifier = classifier or QuestionAnalyticsClassifier()
    rows = parse_legacy_query_log(raw_log_path)
    imported = 0

    existing_keys = set()
    with store._connect() as conn:
        for row in conn.execute("SELECT timestamp, query_text FROM student_question_events").fetchall():
            existing_keys.add((row["timestamp"], row["query_text"]))

    for row in rows:
        key = (row["timestamp"], row["query_text"])
        if key in existing_keys:
            continue
        labels = classifier.classify(row["query_text"], module_name=module_name, model_name=model_name)
        event = {
            "event_id": str(uuid.uuid4()),
            "timestamp": row["timestamp"],
            "module_name": module_name,
            "conversation_id": "legacy-import",
            "student_urn": None,
            "query_text": row["query_text"],
            "response_text": None,
            "has_attachment": row["has_attachment"],
            "attachment_type": row["attachment_type"] or None,
            "retrieval_mode": "unknown",
            "llm_model": model_name,
            "assistant_response_length": None,
            "topic": labels.get("topic", "general question"),
            "intent": labels.get("intent", "other"),
            "question_type": labels.get("question_type", "other"),
            "blooms_level": labels.get("blooms_level", "understand"),
            "difficulty": labels.get("difficulty", "medium"),
            "assessment_related": int(bool(labels.get("assessment_related", False))),
            "referenced_material": labels.get("referenced_material", ""),
            "frustration_level": labels.get("frustration_level", "low"),
            "misconception_tags": labels.get("misconception_tags", ""),
            "lecturer_insight": labels.get("lecturer_insight", ""),
            "confidence_score": None,
            "analytics_source": "legacy_import",
        }
        store.insert_event(event)
        imported += 1
    return imported


def summarise_question_data(df) -> Dict[str, Any]:
    if df is None or df.empty:
        return {
            "total_questions": 0,
            "top_topic": "None",
            "assessment_share": 0.0,
            "top_intent": "None",
            "repeat_topics": 0,
        }

    topic_counts = df["topic"].fillna("Unknown").value_counts()
    intent_counts = df["intent"].fillna("Unknown").value_counts()
    assessment_share = float(df["assessment_related"].fillna(0).astype(int).mean() * 100.0)

    return {
        "total_questions": int(len(df)),
        "top_topic": str(topic_counts.index[0]) if not topic_counts.empty else "None",
        "assessment_share": assessment_share,
        "top_intent": str(intent_counts.index[0]) if not intent_counts.empty else "None",
        "repeat_topics": int((topic_counts > 1).sum()),
    }