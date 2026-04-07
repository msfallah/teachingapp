from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Dict, List, Optional


class ChatMemory:
    def __init__(self):
        # Preserve original structure and behaviour.
        # Each conversation keeps a legacy history list of paired exchanges.
        self.conversations: Dict[str, Dict[str, object]] = {}
        self.current_conversation_id: Optional[str] = None

    def create_new_conversation(self, student_urn: Optional[str] = None):
        """
        Create a new conversation and return its ID.
        Preserves the original history format while adding lightweight state.
        """
        conversation_id = str(uuid.uuid4())
        self.conversations[conversation_id] = {
            "history": [],
            "created_at": datetime.now(),
            "student_urn": student_urn,
            "current_topic": None,
            "topic_repetition_count": 0,
            "requested_simplification": False,
            "recent_confusion": False,
            "successful_last_turn": None,
            "active_support_level": "balanced",
        }
        self.current_conversation_id = conversation_id
        return conversation_id

    def switch_conversation(self, conversation_id):
        """
        Switch to a specific conversation.
        """
        if conversation_id in self.conversations:
            self.current_conversation_id = conversation_id
            return True
        return False

    def get_all_conversations(self):
        """
        Return a list of all conversation IDs with their metadata.
        Keeps the original output structure and adds optional metadata safely.
        """
        return [
            {
                "id": conv_id,
                "created_at": data["created_at"],
                "message_count": len(data["history"]),
                "student_urn": data.get("student_urn"),
                "current_topic": data.get("current_topic"),
            }
            for conv_id, data in self.conversations.items()
        ]

    def delete_conversation(self, conversation_id):
        """
        Delete a specific conversation.
        """
        if conversation_id in self.conversations:
            del self.conversations[conversation_id]
            if self.current_conversation_id == conversation_id:
                self.current_conversation_id = None
            return True
        return False

    def add_to_memory(self, user_query, assistant_response):
        """
        Add a query and its corresponding response to the current conversation's memory.
        Preserves the original memory format exactly.
        """
        if self.current_conversation_id is None:
            self.create_new_conversation()

        conversation = self.conversations[self.current_conversation_id]

        conversation["history"].append({
            "user": user_query,
            "assistant": assistant_response
        })

        self._update_state_from_exchange(conversation, user_query, assistant_response)

    def get_recent_memory(self, num_entries=3):
        """
        Retrieve the most recent chat entries from the current conversation.
        Preserves the original formatting.
        """
        if self.current_conversation_id is None or self.current_conversation_id not in self.conversations:
            return ""

        history = self.conversations[self.current_conversation_id]["history"]
        recent_memory = history[-num_entries:]
        formatted_memory = "\n".join(
            [f"User: {entry['user']}\nAssistant: {entry['assistant']}" for entry in recent_memory]
        )
        return formatted_memory

    def get_full_history(self):
        """
        Get the complete history of the current conversation.
        Preserves original behaviour exactly.
        """
        if self.current_conversation_id is None or self.current_conversation_id not in self.conversations:
            return []
        return self.conversations[self.current_conversation_id]["history"]

    def set_student_urn(self, student_urn: Optional[str]) -> None:
        if self.current_conversation_id is None:
            self.create_new_conversation(student_urn=student_urn)
            return
        self.conversations[self.current_conversation_id]["student_urn"] = student_urn

    def get_student_urn(self) -> Optional[str]:
        if self.current_conversation_id is None or self.current_conversation_id not in self.conversations:
            return None
        return self.conversations[self.current_conversation_id].get("student_urn")

    def get_state_summary(self) -> Dict[str, object]:
        """
        Lightweight adaptive state for response.py.
        Does not alter the legacy memory format.
        """
        if self.current_conversation_id is None or self.current_conversation_id not in self.conversations:
            return {
                "student_urn": None,
                "current_topic": None,
                "topic_repetition_count": 0,
                "requested_simplification": False,
                "recent_confusion": False,
                "successful_last_turn": None,
                "active_support_level": "balanced",
            }

        conversation = self.conversations[self.current_conversation_id]
        return {
            "student_urn": conversation.get("student_urn"),
            "current_topic": conversation.get("current_topic"),
            "topic_repetition_count": conversation.get("topic_repetition_count", 0),
            "requested_simplification": conversation.get("requested_simplification", False),
            "recent_confusion": conversation.get("recent_confusion", False),
            "successful_last_turn": conversation.get("successful_last_turn"),
            "active_support_level": conversation.get("active_support_level", "balanced"),
        }

    def _update_state_from_exchange(self, conversation: Dict[str, object], user_query: str, assistant_response: str) -> None:
        """
        Update lightweight conversation-state fields without changing history structure.
        """
        user_text = (user_query or "").strip()
        user_lower = user_text.lower()

        extracted_topic = self._extract_topic(user_text)
        current_topic = conversation.get("current_topic")

        if extracted_topic:
            if current_topic and extracted_topic.lower() == str(current_topic).lower():
                conversation["topic_repetition_count"] = int(conversation.get("topic_repetition_count", 0)) + 1
            else:
                conversation["current_topic"] = extracted_topic
                conversation["topic_repetition_count"] = 1

        conversation["requested_simplification"] = any(
            phrase in user_lower for phrase in [
                "simpler",
                "more simply",
                "explain simply",
                "can you simplify",
                "easy way",
                "easier explanation",
            ]
        )

        conversation["recent_confusion"] = any(
            phrase in user_lower for phrase in [
                "i don't understand",
                "dont understand",
                "confused",
                "still confused",
                "stuck",
                "not clear",
                "hard to follow",
                "i'm lost",
                "im lost",
            ]
        )

        assistant_lower = (assistant_response or "").lower()

        if "outside the scope" in assistant_lower or "cannot assist" in assistant_lower:
            conversation["successful_last_turn"] = False
        else:
            # Conservative assumption: a normal answer counts as unresolved/unknown success,
            # unless you later add stronger success detection.
            conversation["successful_last_turn"] = None

        if conversation["requested_simplification"] or conversation["recent_confusion"]:
            conversation["active_support_level"] = "high"
        elif int(conversation.get("topic_repetition_count", 0)) >= 3:
            conversation["active_support_level"] = "medium"
        else:
            conversation["active_support_level"] = "balanced"

    @staticmethod
    def _extract_topic(text: str) -> Optional[str]:
        cleaned = re.sub(r"\s+", " ", (text or "").strip())
        cleaned = re.sub(
            r"^(what is|explain|solve|help me with|can you|please|how do i|how to)\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"[?.!]+$", "", cleaned).strip()

        if not cleaned:
            return None

        if len(cleaned) > 80:
            cleaned = cleaned[:77].rstrip() + "..."

        return cleaned