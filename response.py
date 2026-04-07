from __future__ import annotations

import base64
import os
import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import chromadb
import numpy as np
import pymupdf as fitz
import streamlit as st
from openai import AzureOpenAI, OpenAI
from rank_bm25 import BM25Okapi

from student_profiles import (
    StudentPersonalisationService,
    build_student_personalisation_context,
)


@dataclass(frozen=True)
class ResponseControlPolicy:
    style: str = "balanced"
    scaffolding: str = "medium"
    challenge: str = "balanced"
    revision_mode: str = "general_support"
    include_worked_example: bool = False
    include_check_for_understanding: bool = False
    include_revision_priorities: bool = False
    include_extension_prompt: bool = False
    include_misconception_warning: bool = False


class EmbeddingProvider:
    """
    OpenAI embeddings for retrieval/query-time search.
    Keeps Azure for generation.
    """

    def __init__(self, model_name: str = "text-embedding-3-large"):
        api_key = st.secrets.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in Streamlit secrets.")
        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name

    def embed_query(self, text: str) -> List[float]:
        response = self.client.embeddings.create(
            model=self.model_name,
            input=text,
        )
        return response.data[0].embedding


class Response:
    """
    Accuracy-preserving version:
    - keeps the original retrieval/generation flow as intact as possible
    - adds student profile + conversation state as a light prompt overlay
    """

    def __init__(self, chat_handler):
        self.query_collection = {}
        current_dir = os.path.dirname(__file__)
        module_dir = os.path.join(current_dir, "prompts", "module")
        general_dir = os.path.join(current_dir, "prompts", "general")

        with open(os.path.join(module_dir, "system_prompt.txt"), "r", encoding="utf-8") as f:
            self._system_prompt = f.read()
        with open(os.path.join(module_dir, "rag_prompt.txt"), "r", encoding="utf-8") as f:
            self._rag_prompt_template = f.read()
        with open(os.path.join(module_dir, "module_name.txt"), "r", encoding="utf-8") as f:
            self._module_name = f.read().strip()
        with open(os.path.join(general_dir, "multimodal_template.txt"), "r", encoding="utf-8") as f:
            self._multimodal_template = f.read()
        with open(os.path.join(general_dir, "hyde_template.txt"), "r", encoding="utf-8") as f:
            self._hyde_template = f.read()

        chromadb_dir = os.path.join(current_dir, "chroma_db")
        self.client = chromadb.PersistentClient(chromadb_dir)
        self.collection = self.client.get_collection("RAG_Assistant")
        self.chat_handler = chat_handler

        azure_api_key = st.secrets["AZURE_OPENAI_API_KEY"]
        azure_endpoint = st.secrets["AZURE_OPENAI_ENDPOINT"]
        if not azure_api_key:
            raise ValueError("Azure OpenAI API key not found.")

        self.openai_client = AzureOpenAI(
            api_key=azure_api_key,
            azure_endpoint=azure_endpoint,
            api_version="2025-01-01-preview",
            default_headers={"api-key": azure_api_key}
        )

        # OpenAI embeddings for semantic retrieval.
        self.embedding_provider = EmbeddingProvider()

        self.personalisation_service = StudentPersonalisationService()

        # Build BM25 index for keyword search
        self._build_bm25_index()

    def _get_conversation_state_summary(self) -> Dict[str, object]:
        if self.chat_handler is None:
            return {}

        getter = getattr(self.chat_handler, "get_state_summary", None)
        if callable(getter):
            try:
                return getter() or {}
            except Exception:
                return {}
        return {}

    def _build_response_control_policy(
        self,
        student_profile=None,
        conversation_state: Optional[Dict[str, object]] = None,
    ) -> ResponseControlPolicy:
        """
        Conservative policy:
        only nudges delivery style; does not aggressively override the academic prompt.
        """
        controls = self.personalisation_service.infer_response_controls(student_profile)

        style = controls.get("style", "balanced")
        scaffolding = controls.get("scaffolding", "medium")
        challenge = controls.get("challenge", "balanced")

        policy = ResponseControlPolicy(
            style=style,
            scaffolding=scaffolding,
            challenge=challenge,
            revision_mode="general_support",
            include_worked_example=(scaffolding == "high"),
            include_check_for_understanding=False,
            include_revision_priorities=(scaffolding == "high"),
            include_extension_prompt=(challenge == "stretch"),
            include_misconception_warning=(scaffolding == "high"),
        )

        state = conversation_state or {}
        requested_simplification = bool(state.get("requested_simplification", False))
        recent_confusion = bool(state.get("recent_confusion", False))
        successful_last_turn = state.get("successful_last_turn", None)
        topic_repetition_count = int(state.get("topic_repetition_count", 0) or 0)

        # Only gentle overrides.
        if requested_simplification:
            policy = ResponseControlPolicy(
                style="intuitive_first",
                scaffolding="high",
                challenge="supportive",
                revision_mode="general_support",
                include_worked_example=True,
                include_check_for_understanding=True,
                include_revision_priorities=True,
                include_extension_prompt=False,
                include_misconception_warning=True,
            )

        elif recent_confusion or topic_repetition_count >= 3 or successful_last_turn is False:
            policy = ResponseControlPolicy(
                style="balanced" if style == "rigorous_first" else style,
                scaffolding="high",
                challenge="supportive",
                revision_mode="targeted_topic_reinforcement",
                include_worked_example=True,
                include_check_for_understanding=True,
                include_revision_priorities=True,
                include_extension_prompt=False,
                include_misconception_warning=True,
            )

        elif successful_last_turn is True and challenge in {"balanced", "stretch"}:
            policy = ResponseControlPolicy(
                style=style,
                scaffolding="medium" if scaffolding == "high" else scaffolding,
                challenge=challenge,
                revision_mode="general_support",
                include_worked_example=(scaffolding == "high"),
                include_check_for_understanding=False,
                include_revision_priorities=False,
                include_extension_prompt=(challenge in {"balanced", "stretch"}),
                include_misconception_warning=False,
            )

        return policy

    def _build_adaptive_overlay(
        self,
        student_profile=None,
        conversation_state: Optional[Dict[str, object]] = None,
    ) -> str:
        """
        Lightweight overlay only.
        Keeps the original system prompt dominant.
        """
        personalisation_context = build_student_personalisation_context(student_profile).strip()
        policy = self._build_response_control_policy(student_profile, conversation_state)
        current_topic = (conversation_state or {}).get("current_topic", "") or ""

        lines = [
            "### DELIVERY ADAPTATION GUIDANCE:",
            f"- Preferred explanation style: {policy.style}",
            f"- Preferred scaffolding level: {policy.scaffolding}",
            f"- Preferred challenge level: {policy.challenge}",
        ]

        if current_topic:
            lines.append(f"- Current conversation topic: {current_topic}")

        if policy.include_worked_example:
            lines.append("- Where appropriate, include a short worked example or guided reasoning path.")

        if policy.include_check_for_understanding:
            lines.append("- Include a brief check-for-understanding question if it fits naturally.")

        if policy.include_revision_priorities:
            lines.append("- End with a concise next-step revision suggestion when useful.")

        if policy.include_extension_prompt:
            lines.append("- Where appropriate, add a small extension or stretch prompt.")

        if policy.include_misconception_warning:
            lines.append("- Surface likely misconceptions clearly if they are relevant.")

        lines.append("- Keep academic correctness, technical precision, and fidelity to retrieved material as the top priority.")
        lines.append("- Adapt only the delivery, not the underlying technical content.")

        overlay = "\n".join(lines)

        if personalisation_context:
            return f"{personalisation_context}\n\n{overlay}"
        return overlay

    def _get_response_control_policy(self, student_profile=None) -> Dict[str, object]:
        conversation_state = self._get_conversation_state_summary()
        policy = self._build_response_control_policy(
            student_profile=student_profile,
            conversation_state=conversation_state,
        )
        return asdict(policy)

    def _tokenize_text(self, text, include_metadata=None):
        """
        Enhanced tokenization for BM25 with stop word removal and better preprocessing.
        """
        stop_words = {
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
            'to', 'was', 'will', 'with', 'this', 'but', 'they', 'have', 'had',
            'what', 'when', 'where', 'who', 'which', 'why', 'how', 'or', 'can',
            'could', 'would', 'should', 'may', 'might', 'must', 'shall',
            'do', 'does', 'did', 'done', 'been', 'being', 'am', 'were',
            'no'
        }

        text_lower = text.lower()

        metadata_tokens = []
        if include_metadata:
            title = include_metadata.get('title', '') or include_metadata.get('file_name', '')
            if title:
                title_clean = re.sub(r'\.(pdf|txt|doc|docx|ppt|pptx)$', '', title.lower())
                title_tokens = title_clean.split()
                if len(title_tokens) >= 2:
                    for i in range(len(title_tokens) - 1):
                        metadata_tokens.append(f"{title_tokens[i]}_{title_tokens[i+1]}")
                metadata_tokens.extend(title_tokens)

            doc_type = include_metadata.get('document_type', '')
            if doc_type:
                metadata_tokens.append(doc_type.lower())

        tokens = re.findall(r'\b[a-z]+\d+|\b\d+[a-z]+|\b[a-z]+\b|\b\d+\b', text_lower)

        tokens_filtered = [
            token for token in tokens
            if token not in stop_words or re.match(r'^[a-z]\d+$', token)
        ]

        bigrams = []
        for i in range(len(tokens_filtered) - 1):
            token1, token2 = tokens_filtered[i], tokens_filtered[i + 1]
            if token1 in ['tutorial', 'lecture', 'question', 'q', 'problem'] and token2.isdigit():
                bigrams.append(f"{token1}_{token2}")
            elif re.match(r'^q\d+$', token1):
                bigrams.append(token1)

        return tokens_filtered + bigrams + metadata_tokens

    def _build_bm25_index(self):
        all_docs = self.collection.get()

        self.bm25_documents = all_docs.get("documents", [])
        self.bm25_metadatas = all_docs.get("metadatas", [])
        self.bm25_ids = all_docs.get("ids", [])

        tokenized_docs = []
        for doc, metadata in zip(self.bm25_documents, self.bm25_metadatas):
            tokens = self._tokenize_text(doc, include_metadata=metadata)
            tokenized_docs.append(tokens)

        self.bm25 = BM25Okapi(tokenized_docs)

    def semantic_search(self, query, n_results=10):
        """
        Semantic retrieval using OpenAI embeddings.
        """
        query_embedding = self.embedding_provider.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        return results

    def bm25_search(self, query, n_results=10):
        tokenized_query = self._tokenize_text(query)
        scores = self.bm25.get_scores(tokenized_query)
        top_k_indices = np.argsort(scores)[::-1][:n_results]

        results = {
            "documents": [[self.bm25_documents[i] for i in top_k_indices]],
            "metadatas": [[self.bm25_metadatas[i] for i in top_k_indices]],
            "ids": [[self.bm25_ids[i] for i in top_k_indices]],
            "distances": [[float(scores[i]) for i in top_k_indices]]
        }
        return results

    def hybrid_search(self, query, n_results=10, alpha=0.5):
        candidate_count = n_results * 3

        semantic_results = self.semantic_search(query, n_results=candidate_count)
        bm25_results = self.bm25_search(query, n_results=candidate_count)

        doc_scores = {}
        doc_data = {}

        semantic_docs = semantic_results.get("documents", [[]])[0]
        semantic_metas = semantic_results.get("metadatas", [[]])[0]
        semantic_ids = semantic_results.get("ids", [[]])[0]
        semantic_distances = semantic_results.get("distances", [[]])[0]

        for doc_id, doc, meta, dist in zip(semantic_ids, semantic_docs, semantic_metas, semantic_distances):
            semantic_score = 1.0 / (1.0 + dist)
            doc_scores[doc_id] = alpha * semantic_score
            doc_data[doc_id] = {
                "document": doc,
                "metadata": meta,
                "semantic_score": semantic_score,
                "bm25_score": 0.0
            }

        bm25_docs = bm25_results.get("documents", [[]])[0]
        bm25_metas = bm25_results.get("metadatas", [[]])[0]
        bm25_ids = bm25_results.get("ids", [[]])[0]
        bm25_scores = bm25_results.get("distances", [[]])[0]

        max_bm25_score = max(bm25_scores) if bm25_scores else 1.0
        if max_bm25_score > 0:
            normalized_bm25_scores = [score / max_bm25_score for score in bm25_scores]
        else:
            normalized_bm25_scores = bm25_scores

        for doc_id, doc, meta, bm25_score in zip(bm25_ids, bm25_docs, bm25_metas, normalized_bm25_scores):
            if doc_id in doc_scores:
                doc_scores[doc_id] += (1 - alpha) * bm25_score
                doc_data[doc_id]["bm25_score"] = bm25_score
            else:
                doc_scores[doc_id] = (1 - alpha) * bm25_score
                doc_data[doc_id] = {
                    "document": doc,
                    "metadata": meta,
                    "semantic_score": 0.0,
                    "bm25_score": bm25_score
                }

        sorted_doc_ids = sorted(doc_scores.keys(), key=lambda x: doc_scores[x], reverse=True)[:n_results]

        results = {
            "documents": [[doc_data[doc_id]["document"] for doc_id in sorted_doc_ids]],
            "metadatas": [[doc_data[doc_id]["metadata"] for doc_id in sorted_doc_ids]],
            "ids": [[doc_id for doc_id in sorted_doc_ids]],
            "distances": [[doc_scores[doc_id] for doc_id in sorted_doc_ids]]
        }

        return results

    def content_retrieval(self, query, n_results=10, retrieval_mode="bm25", alpha=0.5):
        if retrieval_mode == "semantic":
            return self.semantic_search(query, n_results)
        elif retrieval_mode == "bm25":
            return self.bm25_search(query, n_results)
        elif retrieval_mode == "hybrid":
            return self.hybrid_search(query, n_results, alpha)
        else:
            raise ValueError(
                f"Invalid retrieval_mode: {retrieval_mode}. Must be 'semantic', 'bm25', or 'hybrid'"
            )

    def get_completion(self, user_prompt, system_prompt, model="gpt-5.1", temperature=1.0):
        response = self.openai_client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        )
        return response.choices[0].message.content

    def rewrite_query(self, query, chat_history):
        system_prompt = """You are a query rewriting assistant. Your job is to take a user's follow-up question and rewrite it to be standalone by incorporating relevant context from the conversation history. Resolve all pronouns (it, this, that, them) and references to previous topics."""

        prompt = f"""Given this conversation history and the user's latest query, rewrite the query to be clear and standalone.

CONVERSATION HISTORY:
{chat_history}

USER'S LATEST QUERY:
{query}

INSTRUCTIONS:
1. If the query contains pronouns (it, this, that, them, etc.), replace them with the specific concept/topic from the conversation history
2. If the query refers to "the code", "the algorithm", "the concept", etc., specify WHAT code/algorithm/concept from the history
3. Make the rewritten query complete and self-contained
4. Keep the intent and tone of the original query
5. Return ONLY the rewritten query, nothing else

EXAMPLES:
- Original: "now give me the code for it" → Rewritten: "give me the code implementation for the A* algorithm"
- Original: "explain this in more detail" → Rewritten: "explain SLAM localization in more detail"
- Original: "what are the advantages?" → Rewritten: "what are the advantages of LIDAR sensors for autonomous vehicles?"

REWRITTEN QUERY:"""

        response = self.get_completion(
            user_prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.3
        )

        rewritten = response.strip()
        if len(rewritten) < 3 or rewritten == query:
            return query

        return rewritten

    def make_hyde_prompt(self, query):
        return (self._hyde_template
                .replace("<MODULE_NAME>", self._module_name)
                .replace("<QUERY>", query))

    def _remove_file_suffix(self, filename):
        if not filename:
            return filename
        parts = filename.rsplit('.', 1)
        if len(parts) == 2 and len(parts[1]) <= 5:
            return parts[0]
        return filename

    def expand_search_results(self, search_results):
        try:
            if not search_results or not isinstance(search_results, dict):
                raise ValueError("Invalid search results format. Must be a dictionary.")

            result_str = ""
            documents = search_results.get("documents", [[]])[0]
            metadatas = search_results.get("metadatas", [[]])[0]

            if not documents:
                return "No documents found in the search results."

            for idx, doc in enumerate(documents):
                meta = metadatas[idx] if idx < len(metadatas) else {}

                title = meta.get("title", meta.get("file_name", "Untitled Document"))
                title = self._remove_file_suffix(title)
                doc_type = meta.get("document_type", "Document")
                chunk_num = meta.get("chunk", "")

                result_str += f"\n--- {doc_type}: {title}"
                if chunk_num != "":
                    result_str += f" (Section {chunk_num})"
                result_str += " ---\n"
                result_str += f"{doc.strip()}\n"

            return result_str.strip()

        except Exception as e:
            print(f"Error expanding search results: {e}")
            return "Error expanding search results."

    def make_rag_prompt(self, query, result_str):
        return (self._rag_prompt_template
                .replace("<QUERY>", query)
                .replace("<CONTEXT>", result_str))

    def make_system_prompt(self, student_profile=None):
        """
        Preserve the original system prompt as dominant.
        Only append a lightweight adaptation overlay.
        """
        base_prompt = self._system_prompt.strip()

        if student_profile is None and self.chat_handler is None:
            return base_prompt

        conversation_state = self._get_conversation_state_summary()
        overlay = self._build_adaptive_overlay(
            student_profile=student_profile,
            conversation_state=conversation_state,
        ).strip()

        if not overlay:
            return base_prompt

        return f"{base_prompt}\n\n{overlay}"

    def _append_references(self, response_text: str, search_results: dict) -> str:
        metadatas = search_results.get("metadatas", [[]])[0]
        if not metadatas:
            return response_text

        ref_lines = ["\n\nFor deeper understanding, it is recommended to read:\n"]
        count = 1
        seen_titles = set()

        for meta in metadatas:
            if count > 5:
                break

            title = meta.get("title", meta.get("file_name", ""))
            if not title:
                continue

            title = self._remove_file_suffix(title)
            if title in seen_titles:
                continue

            doc_type = meta.get("document_type", "Document")
            ref_lines.append(f"{count}. {doc_type}: {title}")
            seen_titles.add(title)
            count += 1

        if count > 1:
            response_text += "\n".join(ref_lines)

        return response_text

    def _append_debug_block(
        self,
        response_text: str,
        search_results: dict,
        retrieval_mode: str,
        alpha: float,
        model: str,
        temperature: float,
        enable_query_rewriting: bool,
        enable_hyde: bool,
        original_query: str,
        refined_query: str,
        response_policy: Optional[Dict[str, object]] = None,
    ) -> str:
        documents = search_results.get("documents", [[]])[0]
        metadatas = search_results.get("metadatas", [[]])[0]
        distances = search_results.get("distances", [[]])[0]

        if retrieval_mode == "semantic":
            score_label = "Semantic Distance"
        elif retrieval_mode == "bm25":
            score_label = "BM25 Score"
        elif retrieval_mode == "hybrid":
            score_label = f"Hybrid Score (α={alpha})"
        else:
            score_label = "Score"

        response_text += "\n\n---\n\n## 🔍 Debug: Retrieved Chunks\n\n"
        response_text += f"**Model:** {model}\n\n"
        response_text += f"**Temperature:** {temperature}\n\n"
        response_text += f"**Retrieval Mode:** {retrieval_mode.upper()}\n\n"
        response_text += f"**Query Rewriting:** {'✅ Enabled' if enable_query_rewriting else '❌ Disabled'}\n\n"
        response_text += f"**HyDE:** {'✅ Enabled' if enable_hyde else '❌ Disabled'}\n\n"
        response_text += f"**Original Query:** {original_query}\n\n"
        response_text += f"**Refined Query:** {refined_query}\n\n"

        if response_policy:
            response_text += f"**Adaptive Policy:** {response_policy}\n\n"

        response_text += f"**Total Chunks Retrieved:** {len(documents)}\n\n"

        for idx, (doc, meta, score) in enumerate(zip(documents, metadatas, distances), 1):
            response_text += f"\n### Chunk {idx} ({score_label}: {score:.4f})\n"
            response_text += f"- **File Name:** {meta.get('file_name', 'N/A')}\n"
            response_text += f"- **Title:** {meta.get('title', 'N/A')}\n"
            response_text += f"- **Type:** {meta.get('document_type', 'N/A')}\n"
            response_text += f"- **Section:** {meta.get('chunk', 'N/A')}\n"
            response_text += f"- **Full Content:**\n```\n{doc}\n```\n"

        return response_text

    def get_multimodal_completion(
        self,
        user_prompt,
        uploaded_file,
        chat_history,
        model="gpt-5.1",
        retrieval_mode="bm25",
        top_k=10,
        alpha=0.5,
        enable_query_rewriting=True,
        enable_hyde=False,
        temperature=1.0,
        debug=False,
        student_profile=None,
    ):
        try:
            original_name = uploaded_file.name
            name_parts = original_name.rsplit('.', 1)
            if len(name_parts) == 2:
                normalized_name = f"{name_parts[0]}.{name_parts[1].lower()}"
                file_extension = name_parts[1].lower()
            else:
                normalized_name = original_name
                file_extension = ""

            is_pdf = file_extension == 'pdf'

            uploaded_file.seek(0)
            file_content = uploaded_file.read()
        except Exception as e:
            file_type = "PDF" if is_pdf else "image"
            st.error(f"Error reading {file_type}: {str(e)}")
            return f"Sorry, there was an error reading the {file_type}. Please try again."

        if enable_query_rewriting:
            refined_query = self.rewrite_query(user_prompt, chat_history)
        else:
            refined_query = user_prompt

        if enable_hyde:
            hyde_prompt = self.make_hyde_prompt(refined_query)
            hyde_query = self.get_completion(
                hyde_prompt,
                system_prompt=self.make_system_prompt(student_profile=student_profile),
                model=model,
                temperature=temperature
            )
            search_results = self.content_retrieval(
                hyde_query,
                n_results=top_k,
                retrieval_mode=retrieval_mode,
                alpha=alpha
            )
        else:
            search_results = self.content_retrieval(
                refined_query,
                n_results=top_k,
                retrieval_mode=retrieval_mode,
                alpha=alpha
            )

        result_str = self.expand_search_results(search_results)

        file_type_description = "PDF document" if is_pdf else "image"
        if is_pdf:
            file_analysis_note = "If the PDF contains technical documentation, research papers, or course materials, extract and explain the relevant information."
        else:
            file_analysis_note = "If the image shows components, sensors, algorithms, or design concepts, relate them to the course content."

        enhanced_prompt = (
            self._multimodal_template
            .replace("<SYSTEM_PROMPT>", self.make_system_prompt(student_profile=student_profile))
            .replace("<MODULE_NAME>", self._module_name)
            .replace("<FILE_TYPE>", file_type_description)
            .replace("<CONTEXT>", result_str)
            .replace("<QUERY>", refined_query)
            .replace("<FILE_ANALYSIS_NOTE>", file_analysis_note)
        )

        try:
            content = [{"type": "text", "text": enhanced_prompt}]

            if is_pdf:
                pdf_doc = fitz.open(stream=file_content, filetype="pdf")
                pdf_text = ""
                for page in pdf_doc:
                    pdf_text += page.get_text()
                pdf_doc.close()
                content.append({
                    "type": "text",
                    "text": f"\n\n--- UPLOADED PDF CONTENT ---\n{pdf_text}\n--- END PDF CONTENT ---"
                })
            else:
                mime_map = {
                    "jpg": "image/jpeg",
                    "jpeg": "image/jpeg",
                    "png": "image/png",
                    "gif": "image/gif",
                    "webp": "image/webp"
                }
                mime_type = mime_map.get(file_extension, "image/jpeg")
                b64_image = base64.b64encode(file_content).decode("utf-8")
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{b64_image}"}
                })

            response = self.openai_client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {
                        "role": "user",
                        "content": content
                    }
                ]
            )

            response_text = response.choices[0].message.content

        except Exception as e:
            file_type = "PDF" if is_pdf else "image"
            st.error(f"Error processing multimodal request: {str(e)}")
            return f"Sorry, there was an error processing your request with the {file_type}. Please try again."

        is_refusal = "outside the scope" in response_text.lower() or "cannot assist" in response_text.lower()

        if not is_refusal:
            response_text = self._append_references(response_text, search_results)

        if debug:
            response_policy = self._get_response_control_policy(student_profile=student_profile)
            response_text = self._append_debug_block(
                response_text=response_text,
                search_results=search_results,
                retrieval_mode=retrieval_mode,
                alpha=alpha,
                model=model,
                temperature=temperature,
                enable_query_rewriting=enable_query_rewriting,
                enable_hyde=enable_hyde,
                original_query=user_prompt,
                refined_query=refined_query,
                response_policy=response_policy,
            )

        return response_text

    def get_RAG_completion(
        self,
        query,
        chat_history,
        retrieval_mode="bm25",
        top_k=10,
        alpha=0.5,
        enable_query_rewriting=True,
        enable_hyde=False,
        model="gpt-5.1",
        temperature=1.0,
        debug=False,
        student_profile=None,
    ):
        if enable_query_rewriting:
            refined_query = self.rewrite_query(query, chat_history)
        else:
            refined_query = query

        if enable_hyde:
            hyde_prompt = self.make_hyde_prompt(refined_query)
            hyde_query = self.get_completion(
                hyde_prompt,
                system_prompt=self.make_system_prompt(student_profile=student_profile),
                model=model,
                temperature=temperature
            )
            search_results = self.content_retrieval(
                hyde_query,
                n_results=top_k,
                retrieval_mode=retrieval_mode,
                alpha=alpha
            )
        else:
            search_results = self.content_retrieval(
                refined_query,
                n_results=top_k,
                retrieval_mode=retrieval_mode,
                alpha=alpha
            )

        result_str = self.expand_search_results(search_results)
        rag_prompt = self.make_rag_prompt(refined_query, result_str)

        response_text = self.get_completion(
            user_prompt=rag_prompt,
            system_prompt=self.make_system_prompt(student_profile=student_profile),
            model=model,
            temperature=temperature
        )

        is_refusal = "outside the scope" in response_text.lower() or "cannot assist" in response_text.lower()

        if not is_refusal:
            response_text = self._append_references(response_text, search_results)

        if debug:
            response_policy = self._get_response_control_policy(student_profile=student_profile)
            response_text = self._append_debug_block(
                response_text=response_text,
                search_results=search_results,
                retrieval_mode=retrieval_mode,
                alpha=alpha,
                model=model,
                temperature=temperature,
                enable_query_rewriting=enable_query_rewriting,
                enable_hyde=enable_hyde,
                original_query=query,
                refined_query=refined_query,
                response_policy=response_policy,
            )

        return response_text