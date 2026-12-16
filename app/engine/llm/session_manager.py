"""Thread-safe, TTL-based multi-turn conversation session manager.

Stores rolling message history and attached telemetry context per session ID,
with amortized periodic cleanup to prevent unbounded memory growth.
"""

from datetime import datetime
from threading import RLock
import time
from typing import Any, Dict, List, Optional


class ConversationManager:
    """In-memory multi-turn session store with reentrant locking and TTL expiry."""

    def __init__(
        self,
        ttl_seconds: int = 3600,
        cleanup_interval_seconds: int = 60,
        max_messages: int = 20,
    ):
        self._ttl_seconds = ttl_seconds
        self._cleanup_interval = cleanup_interval_seconds
        self._max_messages = max_messages
        self.conversations: Dict[str, Dict[str, Any]] = {}
        self._lock = RLock()
        self._last_cleanup: float = 0.0

    def _cleanup_expired(self) -> None:
        now_mono = time.monotonic()
        if now_mono - self._last_cleanup < self._cleanup_interval:
            return
        self._last_cleanup = now_mono

        now = datetime.now()
        expired = [
            sid
            for sid, conv in self.conversations.items()
            if (now - conv.get("created_at", now)).total_seconds() > self._ttl_seconds
        ]
        for sid in expired:
            del self.conversations[sid]

    def get_conversation(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            self._cleanup_expired()
            if session_id not in self.conversations:
                self.conversations[session_id] = {
                    "messages": [],
                    "dataset": None,
                    "alert_rules": [],
                    "created_at": datetime.now(),
                }
            return self.conversations[session_id]

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        message_type: str = "text",
    ) -> Dict[str, Any]:
        with self._lock:
            conv = self.get_conversation(session_id)
            message = {
                "role": role,
                "content": content,
                "type": message_type,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
            }
            conv["messages"].append(message)
            if len(conv["messages"]) > self._max_messages:
                conv["messages"] = conv["messages"][-self._max_messages:]
            return message

    def set_context(
        self,
        session_id: str,
        dataset: Optional[Dict[str, Any]],
        alert_rules: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        with self._lock:
            conv = self.get_conversation(session_id)
            conv["dataset"] = dataset
            conv["alert_rules"] = alert_rules or []

    def clear_conversation(self, session_id: str) -> bool:
        with self._lock:
            if session_id in self.conversations:
                del self.conversations[session_id]
                return True
            return False


conversation_manager = ConversationManager()
