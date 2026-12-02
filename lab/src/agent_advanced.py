from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    apply_profile_updates,
    estimate_tokens,
    extract_profile_updates,
    parse_profile,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: ba lớp nhớ.

    1. within-session: các message gần nhất trong `compact_memory`
    2. persistent: `User.md` riêng từng user, đọc lại từ đĩa ở mỗi lượt
    3. compact: summary của phần lịch sử cũ khi thread dài

    Lịch sử compact khóa theo (user_id, thread_id) nên hai user dùng chung tên thread không lẫn nhau.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_keys: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    @staticmethod
    def _key(user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    def _register(self, user_id: str, thread_id: str) -> str:
        key = self._key(user_id, thread_id)
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return key

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str), `prompt_tokens`, `mode`.

        Live mode là bonus (chưa làm): `langchain_agent` luôn None nên mọi lượt đi đường offline xác định.
        """

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(k) for k in self._thread_keys.get(thread_id, []))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Đường offline xác định, theo đúng thứ tự:

        1. rút fact ổn định → 2. ghi vào `User.md` → 3. append message user vào compact memory
        → 4. đo prompt (profile + summary + recent, message hiện tại nằm trong recent nên tính đúng một lần)
        → 5. sinh response từ `User.md` → 6. append assistant → 7. cộng counter.
        """

        key = self._register(user_id, thread_id)
        updates = extract_profile_updates(message)
        apply_profile_updates(self.profile_store, user_id, updates)
        self.compact_memory.append(key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(key, "assistant", response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Context của một lượt = User.md + summary + các message recent (đã gồm message hiện tại)."""

        context = self.compact_memory.context(self._key(user_id, thread_id))
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(context["summary"])
            + sum(estimate_tokens(m["content"]) for m in context["messages"])
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Trả lời từ hồ sơ ĐỌC LẠI TỪ ĐĨA (không dùng dict trên RAM) nên instance mới vẫn nhớ."""

        facts = parse_profile(self.profile_store.read_text(user_id))
        return answer_from_facts(message, facts, extract_profile_updates(message))

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
