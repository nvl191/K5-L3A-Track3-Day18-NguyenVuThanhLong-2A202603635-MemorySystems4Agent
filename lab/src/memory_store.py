from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


# ---------------------------------------------------------------------------
# CP1.1 — Token estimator (dùng chung cho cả hai agent và benchmark)
# ---------------------------------------------------------------------------
def estimate_tokens(text: str) -> int:
    """Ước lượng token = ceil(số ký tự / 4); chuỗi rỗng/chỉ có khoảng trắng → 0."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


# ---------------------------------------------------------------------------
# CP1.2 — Lưu trữ User.md
# ---------------------------------------------------------------------------
# ID hợp lệ: bắt đầu bằng chữ/số, sau đó là chữ/số/_/./@/-. Không cho `/`, `\`, `:`, khoảng trắng
# nên không thể thoát khỏi root_dir; ID lạ bị từ chối bằng ValueError (không "slugify" để hai user
# khác nhau không bao giờ trùng file).
_SAFE_USER_ID = re.compile(r"^[^\W_][\w.@\-]{0,63}$")


@dataclass
class UserProfileStore:
    """Mỗi user một file `root_dir/<user_id>/User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not _SAFE_USER_ID.match(user_id):
            raise ValueError(f"Unsafe user id: {user_id!r}")
        root = Path(self.root_dir).resolve()
        path = (root / user_id / "User.md").resolve()
        if not path.is_relative_to(root):  # phòng thủ lớp thứ hai
            raise ValueError(f"User id escapes profile root: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes để hệ điều hành không đổi \n thành \r\n -> file_size luôn khớp UTF-8.
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0


# ---------------------------------------------------------------------------
# CP1.3 — Hồ sơ dạng field: render / parse / merge
# ---------------------------------------------------------------------------
# Field "ghi đè" (giá trị mới thắng) và field "cộng dồn" (giữ vài giá trị gần nhất).
MULTI_FIELDS = ("response_style", "interests")
MAX_MULTI_ITEMS = 3
MAX_ITEM_CHARS = 160
_MULTI_SEP = " | "
_LABEL_TO_KEY = {label: key for key, label in PROFILE_FIELDS.items()}


def render_profile(facts: dict[str, str]) -> str:
    """dict -> markdown `User.md`. Thứ tự field theo PROFILE_FIELDS; rỗng nếu chưa có fact."""

    lines = [f"- {PROFILE_FIELDS[key]}: {facts[key]}" for key in PROFILE_FIELDS if facts.get(key)]
    if not lines:
        return ""
    return "# User Profile\n\n" + "\n".join(lines) + "\n"


def parse_profile(text: str) -> dict[str, str]:
    """markdown `User.md` (hoặc summary) -> dict. Bỏ qua dòng không đúng dạng `- Nhãn: giá trị`."""

    facts: dict[str, str] = {}
    for line in (text or "").splitlines():
        match = re.match(r"^-\s+([^:]+):\s*(.+)$", line.strip())
        if match and match.group(1).strip() in _LABEL_TO_KEY:
            facts[_LABEL_TO_KEY[match.group(1).strip()]] = match.group(2).strip()
    return facts


def merge_facts(old: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    """Trộn fact mới vào cũ: single-value thì ghi đè, multi-value thì cộng dồn (bỏ trùng, giữ mới nhất)."""

    merged = dict(old)
    for key, value in new.items():
        if not value:
            continue
        if key in MULTI_FIELDS:
            items = [i for i in merged.get(key, "").split(_MULTI_SEP) if i]
            for item in value.split(_MULTI_SEP):
                if item in items:
                    items.remove(item)  # đưa lên cuối = mới nhất
                items.append(item)
            merged[key] = _MULTI_SEP.join(items[-MAX_MULTI_ITEMS:])
        else:
            merged[key] = value
    return merged


def apply_profile_updates(store: UserProfileStore, user_id: str, updates: dict[str, str]) -> dict[str, str]:
    """Đọc User.md, trộn `updates`, ghi lại (chỉ ghi khi nội dung đổi). Trả về facts sau cùng."""

    current_text = store.read_text(user_id)
    facts = parse_profile(current_text)
    if not updates:
        return facts
    merged = merge_facts(facts, updates)
    rendered = render_profile(merged)
    if rendered != current_text:
        store.write_text(user_id, rendered)
    return merged


# ---------------------------------------------------------------------------
# CP1.4 — Trích fact từ lời khẳng định
# ---------------------------------------------------------------------------
# Câu "nhắc lại / hỏi lại" là yêu cầu, không phải fact — dù không có dấu `?`.
_REQUEST_CUES = (
    "nhắc lại", "nhớ lại", "hỏi lại", "hỏi tiếp", "hỏi về", "sẽ hỏi", "sẽ còn hỏi", "cho mình biết",
    "là gì", "là ai", "có biết", "mô tả", "tóm tắt",
)
# Nhiễu: câu đùa, ví dụ cũ, nơi đi họp/công tác...
_NOISE_CUES = (
    "đùa", "giả sử", "ví dụ cũ", "như ví dụ", "chỉ là nơi", "đi họp", "nơi họp", "bay ra họp",
    "họp ở", "công tác", "du lịch", "không phải nơi ở", "đừng",
)
_NEGATION = re.compile(r"\b(không|chẳng|chưa|đừng)\b", re.IGNORECASE)
_POSITIVE_LOC_TAIL = re.compile(r"(?:^|\s)(?:ở|tại)$|(?:chuyển|dọn)\s+(?:sang|về|đến|tới)$", re.IGNORECASE)

# Chức danh tiếng Anh có thể đứng sau tối đa 2 từ bổ nghĩa ("MLOps engineer"); chức danh tiếng Việt
# phải đứng ngay sau từ khóa ("là sinh viên") để câu như "là phần sinh viên học được" không bị khớp nhầm.
_ROLE_EN = r"(?:engineer|developer|manager|scientist|analyst|designer|architect|researcher|administrator|tester|devops)"
_ROLE_VI = r"(?:sinh viên|giáo viên|giảng viên|kỹ sư|bác sĩ|lập trình viên)"
_ROLE_WORD = r"(?!(?:làm|là|mình|tôi|chuyển|sang|thành|và|không|còn|vẫn|đang|giờ|cho|ở|tại)\b)[\w\-\.]+"
_ROLE_RE = re.compile(
    rf"(?:\blàm|\blà|chuyển\s+sang|\bthành)\s+(?:một\s+)?((?:{_ROLE_WORD}\s+){{0,2}}?{_ROLE_EN}|{_ROLE_VI})\b",
    re.IGNORECASE,
)
_NAME_RE = re.compile(
    r"(?:\b(?:mình|tôi|em)\s+tên|\btên\s+(?:của\s+)?(?:mình|tôi|em))\s+là\s+(.+)$", re.IGNORECASE
)
_NOT_NAMES = {"gì", "ai", "sao", "gi"}
_DRINK_RE = re.compile(
    r"(?:đồ uống(?:\s+yêu thích)?(?:\s+của\s+mình)?\s+(?:vẫn\s+)?là|(?:thích|hay)\s+uống)\s+([^,.;!?]+)",
    re.IGNORECASE,
)
_FOOD_RE = re.compile(
    r"(?:món ăn(?:\s+yêu thích)?(?:\s+của\s+mình)?\s+(?:vẫn\s+)?là|(?:thích|hay)\s+ăn)\s+([^,.;!?]+)",
    re.IGNORECASE,
)
_PET_RE = re.compile(
    r"\bnuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?([^\W\d_][\w]*)(?:\s+tên\s+(?:là\s+)?([^\W\d_][\w]*))?",
    re.IGNORECASE,
)
_VALUE_STOP = re.compile(r"\s+(?:như|nhưng|và|để|vì|khi|nên|chứ|mà)\s+")
# "(?<!giải )thích": tránh khớp nhầm chữ "thích" nằm trong "giải thích".
_STYLE_ASK = re.compile(r"\b(?:muốn|hãy|ưu tiên|cần|nên)\b|(?<!giải )\bthích\b", re.IGNORECASE)
_STYLE_TOPIC = ("ngắn", "gọn", "bullet", "ví dụ", "trade-off", "cấu trúc", "chi tiết", "so sánh")
_INTEREST_VERBS = re.compile(r"(?<!giải )\bthích\b|quan tâm|đang học|đam mê", re.IGNORECASE)
_TECH_RE = re.compile(r"python|mlops|machine learning|\bRAG\b|\bAI\b|\bLLM\b|agent", re.IGNORECASE)


def _clean_value(value: str) -> str:
    value = _VALUE_STOP.split(value.strip())[0]
    return value.strip(" .,;:!?\"'")


def _has_any(text: str, cues: tuple[str, ...]) -> bool:
    low = text.casefold()
    return any(cue in low for cue in cues)


def _extract_location(clause: str) -> str | None:
    chosen = None
    prev_end = 0
    for name, start in find_known_locations(clause):
        window = clause[prev_end:start]
        prev_end = start + len(name)
        if _NEGATION.search(window[-22:]):
            continue  # "không còn ở X", "chứ không ở X"
        if _POSITIVE_LOC_TAIL.search(window.rstrip()):
            chosen = name  # địa danh dương cuối cùng thắng
    return chosen


def _extract_profession(clause: str) -> str | None:
    chosen = None
    for match in _ROLE_RE.finditer(clause):
        if _NEGATION.search(clause[max(0, match.start() - 20): match.start()]):
            continue  # "không còn làm backend engineer"
        chosen = match.group(1).strip()
    return chosen


def _extract_name(clause: str) -> str | None:
    match = _NAME_RE.search(clause)
    if not match:
        return None
    words: list[str] = []
    for index, raw in enumerate(match.group(1).split()):
        word = raw.strip(" .,;:!?\"'")
        if not word or len(words) >= 4:
            break
        if index == 0:
            if word.casefold() in _NOT_NAMES:
                return None
        elif not word[0].isupper():
            break
        words.append(word)
    return " ".join(words) or None


def _short(sentence: str) -> str:
    return sentence.replace("|", "/")[:MAX_ITEM_CHARS].strip()


def extract_profile_updates(message: str) -> dict[str, str]:
    """Trích fact ổn định từ lời khẳng định của user.

    - Bỏ câu hỏi (`?`) và câu yêu cầu nhắc lại.
    - Xét từng mệnh đề (tách theo dấu phẩy) để "X chỉ là câu đùa, nghề vẫn là Y" cho ra Y.
    - Bỏ mệnh đề nhiễu/giả định; xử lý phủ định ("không còn ở X") và đính chính (mới nhất thắng).
    - Style/interests giữ nguyên câu khẳng định (cộng dồn); các field còn lại là giá trị ngắn.
    """

    updates: dict[str, str] = {}
    styles: list[str] = []
    interests: list[str] = []
    for sentence in split_sentences(message):
        if sentence.endswith("?") or _has_any(sentence, _REQUEST_CUES):
            continue
        is_style = (
            _has_any(sentence, ("trả lời", "giải thích"))
            and _STYLE_ASK.search(sentence)
            and _has_any(sentence, _STYLE_TOPIC)
            and not _has_any(sentence, ("đùa", "tạm thời"))
        )
        if is_style:
            styles.append(_short(sentence))
        elif _INTEREST_VERBS.search(sentence) and _TECH_RE.search(sentence) and not _has_any(sentence, ("đùa",)):
            interests.append(_short(sentence))

        for clause in re.split(r"[,;:]\s*", sentence):
            clause = normalize_text(clause)
            if not clause or _has_any(clause, _NOISE_CUES) or clause.casefold().startswith("nếu"):
                continue
            if (name := _extract_name(clause)):
                updates["name"] = name
            if (location := _extract_location(clause)):
                updates["location"] = location
            if (role := _extract_profession(clause)):
                updates["profession"] = role
            if (m := _DRINK_RE.search(clause)) and _clean_value(m.group(1)):
                updates["favorite_drink"] = _clean_value(m.group(1))
            if (m := _FOOD_RE.search(clause)) and _clean_value(m.group(1)):
                updates["favorite_food"] = _clean_value(m.group(1))
            if (m := _PET_RE.search(clause)) and m.group(1).casefold() not in _NOT_NAMES:
                updates["pet"] = m.group(1) + (f" tên {m.group(2)}" if m.group(2) else "")
    if styles:
        updates["response_style"] = _MULTI_SEP.join(styles)
    if interests:
        updates["interests"] = _MULTI_SEP.join(interests)
    return updates


# ---------------------------------------------------------------------------
# Trả lời từ fact — dùng chung cho Baseline (fact trong thread) và Advanced (fact từ User.md),
# nhờ vậy khác biệt giữa hai agent CHỈ là phạm vi nhớ.
# ---------------------------------------------------------------------------
_QUESTION_CUES = (
    "nhắc lại", "nhớ lại", "hỏi", "cho mình biết", "là gì", "là ai", "tóm tắt", "mô tả", "đâu mới", "có biết",
)
_TOPICS = (
    ("name", (r"\btên\b",)),
    ("location", (r"\bnơi\b", r"ở đâu", r"đang ở", r"còn ở", r"\bsống\b", r"\bở\s+\w+\s+không")),
    ("profession", (r"\bnghề", r"làm gì", r"công việc", r"chức danh")),
    ("response_style", (r"\bstyle\b", r"kiểu trả lời", r"trả lời như thế nào", r"phong cách", r"cách trả lời", r"trả lời mình thích")),
    ("favorite_drink", (r"đồ uống", r"\buống\b")),
    ("favorite_food", (r"món ăn", r"đồ ăn")),
    ("pet", (r"\bnuôi\b", r"thú cưng")),
    ("interests", (r"quan tâm", r"kỹ thuật", r"sở thích")),
)
_SUMMARY_TOPICS = ("name", "profession", "interests")


def is_question(message: str) -> bool:
    return "?" in message or _has_any(message, _QUESTION_CUES)


def answer_from_facts(message: str, facts: dict[str, str], updates: dict[str, str] | None = None) -> str:
    """Sinh câu trả lời xác định. Không bao giờ lặp lại câu hỏi và chỉ nêu GIÁ TRỊ HIỆN TẠI."""

    if not is_question(message):
        if updates:
            labels = ", ".join(PROFILE_FIELDS[k].lower() for k in PROFILE_FIELDS if k in updates)
            return f"Mình đã ghi nhớ: {labels}."
        return "Mình đã ghi nhận."
    low = normalize_text(message).casefold()
    wanted = [key for key, patterns in _TOPICS if any(re.search(p, low) for p in patterns)]
    if re.search(r"là ai|tóm tắt|mô tả", low):
        wanted += [key for key in _SUMMARY_TOPICS if key not in wanted]
    if not wanted:
        return "Bạn muốn mình nhắc lại thông tin nào?"
    parts = []
    for key in PROFILE_FIELDS:
        if key not in wanted:
            continue
        value = facts.get(key)
        label = PROFILE_FIELDS[key]
        parts.append(f"{label}: {value.replace(_MULTI_SEP, '; ')}" if value else f"Mình chưa có thông tin về {label.lower()}.")
    return " ".join(p if p.endswith(".") else p + "." for p in parts)


# ---------------------------------------------------------------------------
# CP1.5 — Summary và CompactMemoryManager
# ---------------------------------------------------------------------------
_GIST_CHARS = 60
_SUMMARY_MULTI_CHARS = 100


def _summary_lines(facts: dict[str, str]) -> list[str]:
    """Fact trong summary: single-value đầy đủ; multi-value chỉ giữ mục mới nhất (cắt ngắn)."""

    shortened = dict(facts)
    for key in MULTI_FIELDS:
        if shortened.get(key):
            shortened[key] = shortened[key].split(_MULTI_SEP)[-1][:_SUMMARY_MULTI_CHARS]
    return [f"- {PROFILE_FIELDS[k]}: {shortened[k]}" for k in PROFILE_FIELDS if shortened.get(k)]


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Nén message cũ thành summary ngắn.

    Message role `system` được hiểu là *summary trước đó* và được kế thừa (parse lại fact + gist),
    nên nén nhiều lần không làm mất fact cũ. Summary gồm:
    - các dòng `- Nhãn: giá trị` (fact trích bằng extract_profile_updates, mới thắng cũ),
    - tối đa `max_items` dòng `~ role: <60 ký tự đầu>` làm gist (chỉ giữ các dòng mới nhất).
    """

    facts: dict[str, str] = {}
    gists: list[str] = []
    for message in messages:
        role, content = message.get("role", "user"), message.get("content", "")
        if role == "system":
            facts = merge_facts(facts, parse_profile(content))
            gists.extend(line[2:] for line in content.splitlines() if line.startswith("~ "))
            continue
        if role == "user":
            facts = merge_facts(facts, extract_profile_updates(content))
        text = normalize_text(content)
        if text:
            gist = text[:_GIST_CHARS] + ("…" if len(text) > _GIST_CHARS else "")
            gists.append(f"{role}: {gist}")
    unique: list[str] = []
    for gist in gists:
        if gist in unique:
            unique.remove(gist)
        unique.append(gist)
    lines = _summary_lines(facts) + [f"~ {g}" for g in unique[-max_items:]]
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Giữ `keep_messages` message gần nhất nguyên văn; khi vượt ngưỡng thì nén phần cũ vào summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def _tokens(self, thread: dict[str, object]) -> int:
        return estimate_tokens(thread["summary"]) + sum(estimate_tokens(m["content"]) for m in thread["messages"])

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        # `if` chứ không `while`: ngưỡng chỉ là điều kiện kích hoạt, không phải trần token.
        if self._tokens(thread) > self.threshold_tokens and len(thread["messages"]) > keep:
            cut = len(thread["messages"]) - keep
            old, recent = thread["messages"][:cut], thread["messages"][cut:]
            previous = [{"role": "system", "content": thread["summary"]}] if thread["summary"] else []
            thread["summary"] = summarize_messages(previous + old)
            thread["messages"] = recent
            thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
