from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, extract_profile_updates, merge_facts
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0
    # Fact rút từ các message user TRONG thread này (RAM), không bao giờ ghi ra file.
    facts: dict[str, str] = field(default_factory=dict)


class BaselineAgent:
    """Agent A (đối chứng): chỉ nhớ trong thread hiện tại, không có `User.md`, thread mới là quên hết.

    Session được khóa theo (user_id, thread_id) để hai user dùng chung tên thread không lẫn lịch sử;
    các counter nhận `thread_id` nên cộng lại qua `_thread_keys`.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._thread_keys: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str) cùng `prompt_tokens` và `mode`.

        Live mode là bonus (chưa làm): `langchain_agent` luôn None nên mọi lượt đi đường offline xác định.
        """

        key = f"{user_id}::{thread_id}"
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return self._reply_offline(key, message)

    def _sessions_of(self, thread_id: str) -> list[SessionState]:
        return [self.sessions[k] for k in self._thread_keys.get(thread_id, []) if k in self.sessions]

    def token_usage(self, thread_id: str) -> int:
        """Tổng token user + assistant của thread (không cộng lịch sử lặp lại)."""

        return sum(session.token_usage for session in self._sessions_of(thread_id))

    def prompt_token_usage(self, thread_id: str) -> int:
        """Tổng context thực sự phải xử lý qua mọi lượt của thread (lịch sử được tính lại mỗi lượt)."""

        return sum(session.prompt_tokens_processed for session in self._sessions_of(thread_id))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_key: str, message: str) -> dict[str, Any]:
        """Đường offline xác định: nhớ trong thread, quên khi sang thread khác.

        Thứ tự: rút fact → append user → đo prompt (toàn bộ lịch sử gồm message hiện tại, đúng một lần)
        → sinh response từ fact của CHÍNH thread này → append assistant → cộng counter.
        """

        session = self.sessions.setdefault(thread_key, SessionState())
        updates = extract_profile_updates(message)
        session.facts = merge_facts(session.facts, updates)
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        response = answer_from_facts(message, session.facts, updates)
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
