from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (UTF-8) thành list conversation; không sửa đổi dữ liệu."""

    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _norm(text: str) -> str:
    """Chuẩn hóa NFC + casefold trước mọi phép so khớp (tiếng Việt có thể gõ dạng NFD)."""

    return unicodedata.normalize("NFC", text or "").casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có chuỗi nào; expected rỗng → 0."""

    if not expected:
        return 0.0
    text = _norm(answer)
    found = sum(1 for item in expected if _norm(item) in text)
    if found == len(expected):
        return 1.0
    return 0.5 if found else 0.0


_UNINFORMATIVE = ("chưa có thông tin", "không biết", "không nhớ", "chưa rõ")
_CONCISE_CHARS = 300


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm 0–5 (heuristic offline, KHÔNG phải đánh giá ngữ nghĩa của model thật).

        quality = 5 × (0.7 × coverage + 0.2 × informative + 0.1 × concise)

    - coverage   = tỉ lệ chuỗi kỳ vọng xuất hiện trong câu trả lời (0 nếu expected rỗng)
    - informative = 1 nếu câu trả lời khác rỗng và không phải kiểu "không biết/chưa có thông tin", ngược lại 0
    - concise    = informative × min(1, 300 / số ký tự)  — phạt câu trả lời dài lê thê
    """

    text = _norm(answer).strip()
    if not text:
        return 0.0
    coverage = sum(1 for item in expected if _norm(item) in text) / len(expected) if expected else 0.0
    informative = 0.0 if any(cue in text for cue in _UNINFORMATIVE) else 1.0
    concise = informative * min(1.0, _CONCISE_CHARS / len(text))
    return round(max(0.0, min(5.0, 5 * (0.7 * coverage + 0.2 * informative + 0.1 * concise))), 3)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent trên mọi conversation theo giao thức chung (docs/contracts.md).

    Mỗi conversation: nạp `turns` vào một training thread riêng, rồi NGAY SAU ĐÓ hỏi từng câu recall,
    mỗi câu một thread mới chưa có message nào. Token/prompt/compaction cộng trên MỌI thread (cả recall).
    `expected_contains` chỉ đi vào hàm chấm, không bao giờ vào agent.
    """

    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    size_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        user_id = conv["user_id"]
        train_thread = f"{conv['id']}-train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)
        for index, item in enumerate(conv.get("recall_questions", []), start=1):
            recall_thread = f"{conv['id']}-recall-{index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            recall_scores.append(recall_points(answer, item["expected_contains"]))
            quality_scores.append(heuristic_quality(answer, item["expected_contains"]))

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=mean(recall_scores),
        response_quality=mean(quality_scores),
        memory_growth_bytes=sum(agent.memory_file_size(u) - size_before[u] for u in users),
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


_COLUMNS = (
    "Agent", "Agent tokens only", "Prompt tokens processed", "Cross-session recall",
    "Response quality", "Memory growth (bytes)", "Compactions",
)


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown: mỗi agent một dòng, đủ 6 chỉ số."""

    lines = ["| " + " | ".join(_COLUMNS) + " |", "|" + "|".join("---" for _ in _COLUMNS) + "|"]
    for row in rows:
        cells = (
            row.agent_name, f"{row.agent_tokens_only}", f"{row.prompt_tokens_processed}",
            f"{row.recall_score:.2f}", f"{row.response_quality:.2f}",
            f"{row.memory_growth_bytes}", f"{row.compactions}",
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _run_suite(title: str, path: Path, config) -> str:
    """Một suite = state tạm MỚI cho từng agent; tự dọn khi xong nên lần chạy sau luôn bắt đầu sạch."""

    conversations = load_conversations(path)
    turns = sum(len(c["turns"]) for c in conversations)
    questions = sum(len(c.get("recall_questions", [])) for c in conversations)
    with tempfile.TemporaryDirectory() as tmp:
        rows = []
        for name, factory in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            suite_config = replace(config, state_dir=Path(tmp) / name.lower())
            suite_config.state_dir.mkdir(parents=True, exist_ok=True)
            rows.append(run_agent_benchmark(name, factory(suite_config, force_offline=True), conversations, suite_config))
    header = f"## {title}\n{len(conversations)} conversations, {turns} turns, {questions} recall questions ({path.name})\n"
    return header + "\n" + format_rows(rows)


def main() -> None:
    """Chạy hai suite (Standard và Long-Context Stress), mỗi suite so Baseline với Advanced."""

    config = load_config(Path(__file__).resolve().parents[2])
    data_dir = config.base_dir / "lab/raw-data"
    print(_run_suite("Standard benchmark", data_dir / "conversations.json", config))
    print()
    print(_run_suite("Long-context stress benchmark", data_dir / "advanced_long_context.json", config))


if __name__ == "__main__":
    main()
