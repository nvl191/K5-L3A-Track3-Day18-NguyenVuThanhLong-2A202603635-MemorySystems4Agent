from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def say(agent, user: str, thread: str, message: str) -> str:
    """Gọi agent và trả response đã chuẩn hóa NFC + casefold để so khớp."""

    result = agent.reply(user, thread, message)
    assert isinstance(result, dict) and isinstance(result["response"], str)
    return norm(result["response"])


def make_config(tmp_path: Path):
    """Config cô lập: state nằm trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md: chưa có thì rỗng; ghi/đọc đúng; edit đúng một lần; không lẫn user; size tính bằng bytes."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("lan") == ""  # chưa có file
    assert store.file_size("lan") == 0

    path = store.write_text("lan", "Nơi ở: Huế. Quê: Huế.")
    store.write_text("minh", "Nơi ở: Nha Trang.")
    assert path.name == "User.md" and path.exists()
    assert store.read_text("lan") == "Nơi ở: Huế. Quê: Huế."

    # chỉ thay lần xuất hiện ĐẦU TIÊN
    assert store.edit_text("lan", "Huế", "Đà Lạt") is True
    assert store.read_text("lan") == "Nơi ở: Đà Lạt. Quê: Huế."
    # chuỗi không tồn tại -> False và file không đổi
    assert store.edit_text("lan", "Hà Nội", "x") is False
    assert store.read_text("lan") == "Nơi ở: Đà Lạt. Quê: Huế."

    assert store.read_text("minh") == "Nơi ở: Nha Trang."  # user khác không bị ảnh hưởng
    assert store.file_size("lan") == len("Nơi ở: Đà Lạt. Quê: Huế.".encode("utf-8"))  # bytes, không phải ký tự
    # một đối tượng store mới đọc lại đúng nội dung từ đĩa
    assert UserProfileStore(tmp_path / "profiles").read_text("lan") == "Nơi ở: Đà Lạt. Quê: Huế."


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài kích hoạt compact: giữ đúng message recent, summary ngắn hơn lịch sử và còn fact cũ."""

    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    opening = "Mình tên là Ngọc An."
    filler = [f"Bối cảnh kỹ thuật dài để ép compact, lượt {i}. " * 8 for i in range(8)]
    manager.append("t", "user", opening)
    for text in filler:
        manager.append("t", "user", text)

    ctx = manager.context("t")
    assert ctx["compactions"] == manager.compaction_count("t") > 1
    # recent: đúng nội dung và đúng thứ tự của 2 message cuối
    assert ctx["messages"] == [{"role": "user", "content": t} for t in filler[-2:]]
    # summary có nội dung, KẾ THỪA fact từ lần nén đầu và ngắn hơn lịch sử bị thay thế
    assert "ngọc an" in norm(ctx["summary"])
    replaced = [opening, *filler[:-2]]
    assert 0 < estimate_tokens(ctx["summary"]) < sum(estimate_tokens(t) for t in replaced)
    # thread khác không dùng chung counter/message
    manager.append("other", "user", "ngắn")
    assert manager.compaction_count("other") == 0
    assert manager.context("other")["messages"] == [{"role": "user", "content": "ngắn"}]


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance + thread mới và theo correction; Baseline thì quên; user không lẫn nhau."""

    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    # tên, nơi ở, nghề ngoài dataset; sau đó đính chính nơi ở và có một nơi đi họp gây nhiễu
    for agent in (advanced, baseline):
        say(agent, "mai", "learn", "Tôi tên là Trần Thị Mai, đang sống ở Cần Thơ và làm data scientist.")
        say(agent, "mai", "learn", "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Huế.")
        say(agent, "mai", "learn", "Hải Phòng chỉ là nơi mình đi họp, mình không sống ở đó.")
    say(advanced, "khoa", "learn", "Mình tên là Minh Khoa. Mình ở Nha Trang.")

    restarted = AdvancedAgent(config, force_offline=True)  # instance mới, thread mới, cùng state_dir
    answer = say(restarted, "mai", "fresh", "Tên mình là gì, mình ở đâu và làm nghề gì?")
    assert "trần thị mai" in answer and "huế" in answer and "data scientist" in answer
    # fact đã hết hiệu lực / nhiễu / của người khác KHÔNG được xuất hiện (tránh "đẹp recall" nhưng sai ý)
    for stale in ("cần thơ", "hải phòng", "minh khoa", "nha trang"):
        assert stale not in answer
    # câu hỏi chứa địa danh cũ không được ghi đè hồ sơ
    before = restarted.profile_store.read_text("mai")
    say(restarted, "mai", "ask", "Mình có sống ở Cần Thơ không?")
    assert restarted.profile_store.read_text("mai") == before

    # Baseline: quên ở thread mới, nhớ ở thread cũ, và không tạo User.md
    assert "trần thị mai" not in say(baseline, "mai", "fresh", "Tên mình là gì?")
    assert "trần thị mai" in say(baseline, "mai", "learn", "Tên mình là gì?")
    assert baseline.memory_file_size("mai") == 0
    assert len(list((tmp_path / "state").rglob("User.md"))) == 2  # chỉ Advanced ghi (mai, khoa)


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Thread dài: Advanced nén lịch sử nên tổng prompt thấp hơn hẳn Baseline xử lý lại toàn bộ lịch sử."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(30):
        text = ("Bản tin kỹ thuật dài về một hệ thống phần mềm. " * 6) + str(index)
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)

    assert advanced.compaction_count("long") > 1
    assert baseline.compaction_count("long") == 0
    base_prompt, adv_prompt = baseline.prompt_token_usage("long"), advanced.prompt_token_usage("long")
    assert 0 < adv_prompt < base_prompt / 2  # giảm đáng kể, không chỉ nhỉnh hơn một chút
    # token hội thoại (user+assistant) thì hai agent gần bằng nhau: chỉ khác phần phải xử lý lại
    assert abs(advanced.token_usage("long") - baseline.token_usage("long")) < 0.1 * baseline.token_usage("long")


def test_extraction_out_of_dataset_and_noise() -> None:
    """Ca ngoài dataset: câu hỏi, câu đùa, nơi đi công tác, nơi cũ bị phủ định không thành fact."""

    assert extract_profile_updates("Mình có sống ở Hà Nội không?") == {}
    assert extract_profile_updates("Nhắc lại giúp mình nơi ở hiện tại của mình.") == {}
    facts = extract_profile_updates("Hôm qua mình đi công tác Tokyo, vẫn ở Huế nhé.")
    assert facts.get("location") == "Huế"
    facts = extract_profile_updates("Mình dọn về Đà Lạt rồi, không còn ở Sài Gòn nữa.")
    assert facts.get("location") == "Đà Lạt"
    facts = extract_profile_updates("Làm product manager chỉ là câu đùa, nghề của mình vẫn là data engineer.")
    assert facts.get("profession") == "data engineer"
    assert extract_profile_updates("Đây là phần sinh viên học được nhiều nhất.") == {}  # không nhận nhầm nghề
