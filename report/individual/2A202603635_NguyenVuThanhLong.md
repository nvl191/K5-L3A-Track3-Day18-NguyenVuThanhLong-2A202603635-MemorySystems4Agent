# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Vũ Thanh Long
- MSSV: 2A202603635
- Link repo: https://github.com/nvl191/K5-L3B-Track3-Day18-NguyenVuThanhLong-2A202603635-MemorySystems4Agent
- Commit code đã chạy: `[hash commit nộp bài]` — sau khi hoàn thành, tôi commit toàn bộ code, test, báo cáo và `lab/results/`, rồi chạy lại các lệnh bên dưới trên đúng commit này để log khớp với code nộp
- Môi trường: macOS (Darwin arm64), Python 3.11.18, venv `.venv`, `pytest 8.4.2`, `tabulate 0.9.0`, `python-dotenv 1.0.1`. Chạy hoàn toàn offline, không API key.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt
set -o pipefail
python lab/tools/check_frozen.py                                              # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt     # 27 passed
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt     # 5 passed
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
python lab/tools/test_lab.py -q                                               # 52 passed
```

Mã thoát của mọi lệnh trên đều là 0. `benchmark.py` chạy hai lần cho output giống hệt từng byte (so bằng `cmp`).

## Thiết kế CP1–CP3

**Ba lớp memory.** (1) _Short-term_: các message gần nhất của thread, nằm trong `CompactMemoryManager`. (2) _Compact_: phần lịch sử cũ được nén thành `summary` khi vượt ngưỡng. (3) _Persistent_: `User.md` riêng từng user, đọc lại từ **đĩa** ở mỗi lượt nên tạo `AdvancedAgent` mới vẫn nhớ. Baseline chỉ có lớp (1) và không bao giờ ghi file.

**Estimator** (`estimate_tokens`): `ceil(len(text.strip()) / 4)`, chuỗi rỗng → 0. Cả hai agent, compact manager và benchmark đều dùng đúng hàm này.

**`UserProfileStore`**: mỗi user một file `root/<user_id>/User.md`. `path_for` chỉ nhận ID khớp `^[^\W_][\w.@\-]{0,63}$`, còn lại `ValueError` (không slugify, để hai user khác nhau không bao giờ trùng file), rồi kiểm thêm `resolve().is_relative_to(root)`. Ghi bằng `write_bytes(utf-8)` để `file_size` luôn đúng số byte. `edit_text` thay đúng một lần, trả `False` khi không thấy chuỗi.

**Định dạng hồ sơ**: markdown có cấu trúc theo `PROFILE_FIELDS` (`- Tên: …`, `- Nơi ở hiện tại: …`). Các hàm `render_profile`, `parse_profile`, `merge_facts`, `apply_profile_updates` nằm trong `memory_store.py`. Field _single-value_ (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng) bị ghi đè bởi giá trị mới; field _multi-value_ (`response_style`, `interests`) cộng dồn, bỏ trùng, giữ 3 mục mới nhất. Lý do: nếu style bị ghi đè thì conv-02 mất "ngắn gọn" của conv-01 và mất điểm recall.

**Trích fact** (`extract_profile_updates`): tách câu rồi tách tiếp từng _mệnh đề_ theo dấu phẩy. Bỏ câu có `?` và câu yêu cầu nhắc lại ("nhắc lại", "hỏi lại"… — kể cả khi không có dấu `?`). Bỏ mệnh đề nhiễu ("đùa", "chỉ là nơi", "đi họp", "công tác", "đừng"…) và mệnh đề điều kiện "nếu". Nơi ở dùng `find_known_locations`: một địa danh bị loại nếu 22 ký tự đứng trước có phủ định ("không còn ở X"), chỉ nhận khi đứng sau "ở/tại/chuyển sang…", địa danh dương cuối cùng thắng (xử lý đính chính). Nghề dùng regex cue ("làm", "là", "chuyển sang") + danh sách chức danh, bỏ nếu bị phủ định. Cách làm này giải được "Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer".

**Compact** (`CompactMemoryManager.append`): sau mỗi append, nếu `estimate(summary) + Σ estimate(messages) > threshold` _và_ còn nhiều hơn `keep_messages` message thì cắt phần cũ, giữ nguyên `keep_messages` message cuối, `compactions += 1`. Dùng `if` chứ không `while` vì ngưỡng chỉ là điều kiện kích hoạt, không phải trần. `summarize_messages` nhận summary cũ dưới dạng message `system` nên _kế thừa_ fact (đã kiểm: tên "Ngọc An" còn sau ≥ 2 lần nén). Summary = dòng fact + tối đa 6 dòng gist (60 ký tự đầu của mỗi message), nên kích thước bị chặn.

**Tách user/thread**: session (Baseline) và compact memory (Advanced) khóa theo `user_id::thread_id`; counter nhận `thread_id` được cộng lại qua `_thread_keys`. Hai user dùng chung tên thread không lẫn lịch sử (đã kiểm bằng chạy thật).

**Response offline**: cả hai agent dùng chung `answer_from_facts`. Khác biệt duy nhất là nguồn fact: Baseline lấy từ các message user trong _cùng thread_ (RAM), Advanced đọc `User.md` từ đĩa. Response không echo câu hỏi (nếu echo, Baseline sẽ được chấm recall oan) và chỉ nêu giá trị hiện tại.

**Thứ tự Advanced mỗi lượt**: trích fact → ghi `User.md` → append user → đo prompt (profile + summary + recent, message hiện tại nằm trong recent nên tính đúng một lần) → sinh response → append assistant → cộng counter.

## Hai bảng benchmark CP4

Nguồn: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt).

**Standard** — 10 conversation, 101 lượt, 14 câu recall

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| -------- | ----------------- | ----------------------- | -------------------- | ---------------- | --------------------- | ----------- |
| Baseline | 2837              | 11790                   | 0.00                 | 0.00             | 0                     | 0           |
| Advanced | 3021              | 26965                   | 1.00                 | 5.00             | 782                   | 0           |

**Long-context stress** — 1 conversation, 16 lượt, 3 câu recall

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| -------- | ----------------- | ----------------------- | -------------------- | ---------------- | --------------------- | ----------- |
| Baseline | 2774              | 22164                   | 0.00                 | 0.00             | 0                     | 0           |
| Advanced | 2897              | 9013                    | 1.00                 | 4.93             | 547                   | 10          |

**Công thức và phạm vi đo**

- _Recall_: chuẩn hóa NFC + `casefold()` cả hai phía; mỗi câu chấm 1 (đủ mọi chuỗi kỳ vọng) / 0.5 (một phần) / 0 (không có hoặc `expected` rỗng); cột là trung bình trên mọi câu recall.
- _Quality_ (0–5, heuristic offline, **không phải** đánh giá ngữ nghĩa của model thật): `5 × (0.7·coverage + 0.2·informative + 0.1·concise)`. `coverage` = tỉ lệ chuỗi kỳ vọng có mặt; `informative` = 0 nếu rỗng hoặc kiểu "chưa có thông tin/không biết", ngược lại 1; `concise = informative × min(1, 300/số ký tự)`. Advanced stress được 4.93 (trung bình 4.86 / 5.00 / 4.92 của ba câu) vì hai câu trả lời dài 418 và 355 ký tự, vượt 300, bị trừ ở `concise`; cả ba đều đủ chuỗi kỳ vọng.
- _Agent tokens only_: Σ(estimate(user) + estimate(assistant)) trên mọi thread, gồm cả thread recall, không cộng lịch sử lặp lại.
- _Prompt tokens processed_: Σ context thực dùng ở mỗi lượt (Baseline: toàn bộ lịch sử thread; Advanced: `User.md` + summary + recent), message hiện tại đúng một lần; cộng cả recall.
- _Memory growth_: Σ (size `User.md` sau − trước) của các user trong suite. _Compactions_: Σ trên mọi training và recall thread.
- _Giao thức_: mỗi suite và mỗi agent dùng `TemporaryDirectory` riêng (tự dọn); sau từng conversation hỏi từng câu recall trong **thread mới riêng**; `expected_contains` chỉ vào hàm chấm; hồ sơ Advanced giữ qua các conversation trong cùng suite.
- _Lặp lại_: hai lần chạy liên tiếp cho output giống hệt (`cmp`).

## Phân tích và test CP5

**Recall qua instance mới.** Recall 1.00 của Advanced không đến từ RAM: `test_cross_session_recall` tạo `AdvancedAgent` mới trên cùng `state_dir`, hỏi ở thread mới và vẫn đúng. Baseline recall 0.00 vì mỗi câu recall dùng thread mới còn nó không có persistent memory — đúng thiết kế.

**Tại sao Advanced tốn token hơn ở hội thoại ngắn.** Standard: prompt 26 965 so với 11 790 (≈ 2,3 lần). Mỗi lượt Advanced phải mang theo `User.md` (đến ~780 byte) nhưng mỗi conversation chỉ 10 lượt nên lịch sử chưa đủ dài để nén (Compactions = 0 ở ngưỡng mặc định 600). Chi phí cố định này là cái giá của recall 1.00 so với 0.00. Cột _agent tokens only_ chênh ít (3 021 so với 2 837) vì cột này không đếm lịch sử lặp lại, chỉ phần hội thoại mới.

**Compact thay đổi prompt load ở thread dài.** Stress: prompt 9 013 so với 22 164 (≈ 41%) nhờ 10 lần nén. Baseline xử lý lại toàn bộ lịch sử ở mỗi lượt nên tổng prompt tăng gần bậc hai theo số lượt; Advanced bị chặn bởi `keep_messages` + summary + `User.md`. Test cá nhân trên 30 lượt kiểm `advanced < baseline / 2`, trong khi token hội thoại của hai agent lệch dưới 10%.

**Memory growth.** 782 byte (Standard) và 547 byte (Stress). Được chặn bởi: chỉ lưu fact ổn định, giá trị single-value bị ghi đè, multi-value giữ 3 mục × tối đa 160 ký tự. Không có cơ chế decay nên file có thể phình nếu có nhiều field/user.

**Rủi ro fact sai / mất thông tin.**

- Field cộng dồn (style/interests) có thể giữ lại một câu cũ mâu thuẫn với câu mới cho tới khi bị đẩy ra khỏi 3 mục.
- Summary chỉ giữ fact do `extract_profile_updates` nhận ra cộng 60 ký tự đầu mỗi message; nội dung quan trọng nhưng không khớp heuristic (ví dụ chi tiết của bốn bài tin trong stress) bị mất. Test prompt-load chứng minh nén giảm context, **không** chứng minh summary giữ đủ nội dung.
- Trích fact là regex + danh sách địa danh/chức danh cố định: địa danh ngoài `KNOWN_LOCATIONS` và chức danh ngoài danh sách không được nhận; cách diễn đạt rất khác mẫu câu sẽ bị bỏ sót.
- Recall bằng so khớp chuỗi không đo tính đúng ngữ nghĩa; vì vậy test correction kiểm cả giá trị **không** được xuất hiện (nơi cũ, nơi đi họp, nghề đùa, user khác).
- Estimator `len/4` và phép đo offline là mô phỏng xác định, không phải hóa đơn API hay chất lượng LLM thật.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`, log: `lab/results/pytest-student.txt`, 5 passed):

1. `test_user_markdown_read_write_edit`: file chưa có → `""`; đọc/ghi đúng; edit chỉ thay lần đầu (`Huế…Huế` → `Đà Lạt…Huế`); edit chuỗi không có → `False` và file không đổi; user khác không bị ảnh hưởng; `file_size` tính bytes UTF-8; store mới đọc lại đúng từ đĩa.
2. `test_compact_trigger`: compact ≥ 2 lần; 2 message recent đúng nội dung và thứ tự; summary còn "Ngọc An" sau nhiều lần nén và ngắn hơn lịch sử bị thay thế; thread khác có counter 0.
3. `test_cross_session_recall`: ca ngoài dataset (Trần Thị Mai, Cần Thơ → Huế, Hải Phòng chỉ là nơi họp); instance mới + thread mới nhớ đúng tên/nơi ở/nghề, không chứa nơi cũ/nơi họp/user khác; câu hỏi chứa địa danh cũ không ghi đè `User.md`; Baseline quên ở thread mới, nhớ ở thread cũ, không ghi file.
4. `test_compact_reduces_prompt_load_on_long_thread`: Advanced < Baseline/2 về prompt, có compact, token hội thoại gần bằng nhau.

- Thêm `test_extraction_out_of_dataset_and_noise`: câu hỏi, câu "nhắc lại", đi công tác, phủ định, câu đùa, "phần sinh viên".

**Kiểm tra test có bắt được lỗi.** Trên một bản sao tạm của repo, tôi cố ý làm hỏng code theo 6 cách; test cá nhân đều fail ở cả 6: Baseline dùng chung thread; Advanced không ghi `User.md`; compact làm mất summary cũ; compact không bao giờ chạy; `edit_text` thay mọi lần xuất hiện; câu hỏi bị lưu thành fact.

**Lỗi đã tìm được và cách sửa.** Test cố định cp1 pass nhưng khi chạy trích fact trên từng turn của dataset tôi thấy 2 lỗi mà test không bắt: (a) câu conv-10 "đây là _phần sinh viên_ học được…" bị nhận nhầm là nghề → chức danh tiếng Việt chỉ được khớp khi đứng ngay sau "là/làm"; (b) chữ "thích" trong "giải thích" làm câu không phải style bị lưu → thêm lookbehind `(?<!giải )`. Lỗi thứ ba do autograder bắt: câu hỏi "nơi mình đang **sống** là gì" không nhận ra chủ đề nơi ở nên response chỉ có tên → mở rộng pattern chủ đề. Sau sửa: autograder 27/27 và 17/17 câu recall của dataset đúng; test `test_extraction_out_of_dataset_and_noise` giữ cho lỗi (a) không quay lại.

## Bonus và tự đánh giá

Không thực hiện bonus (B1 confidence threshold, B2 memory decay, B3 live mode). Bonus: 0/10.

Tôi tự chấm từng tiêu chí theo rubric, đối chiếu với bằng chứng chạy thật và ghi rõ chỗ bị trừ điểm:

| Mã                              | Bằng chứng                                                                                                 | Điểm tự chấm |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------- | -----------: |
| C1 estimator                    | `estimate_tokens`, test `cp1`                                                                              |          5/5 |
| C2 CRUD + đường dẫn user        | `UserProfileStore`, test CRUD/isolation/path                                                               |        10/10 |
| C3 compact                      | trigger, giữ recent, kế thừa summary, giảm prompt (Stress 9 013 so với 22 164)                             |        15/15 |
| C4 Baseline                     | test `cp2`, không tạo `User.md`                                                                            |        10/10 |
| C5 persistent recall            | instance mới vẫn nhớ, prompt gồm profile + summary + recent                                                |        15/15 |
| C6 correction, nhiễu, tách user | test `cp3` và test cá nhân; trừ điểm vì trích fact còn là heuristic (danh sách địa danh/chức danh cố định) |         8/10 |
| C7 định nghĩa chỉ số            | recall 0/0.5/1, quality 0–5 có công thức, đủ 6 cột                                                         |        10/10 |
| C8 giao thức benchmark          | test spy, recall thread mới riêng, state tạm, hai lần chạy giống hệt                                       |        10/10 |
| C9 test cá nhân                 | 4 test + 1 test ngoài dataset, 6/6 mutation bị bắt                                                         |          5/5 |
| C10 báo cáo và bằng chứng       | đủ mục; trừ điểm vì chưa có hash commit nộp bài                                                            |         8/10 |
| **Tổng**                        |                                                                                                            |   **96/100** |

**Bonus: 0/10** (không thực hiện).

Phần chưa làm / giới hạn: live mode (`_maybe_build_langchain_agent` vẫn là TODO); không có decay hay confidence threshold; trích fact bằng heuristic nên không đảm bảo với cách diễn đạt ngoài mẫu.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: tôi dùng Claude (Claude Code, model Claude Sonnet 5.5) trong suốt quá trình làm bài, theo từng checkpoint CP1 → CP5. Phần Claude hỗ trợ: đọc đề và giải thích yêu cầu từng checkpoint; đề xuất thiết kế (tách field ghi đè/cộng dồn, xét từng mệnh đề, dùng chung `answer_from_facts`); viết code cho `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`; viết bốn test cá nhân và bản nháp báo cáo này; chạy các lệnh kiểm tra và mutation check. Phần tôi làm: tôi đọc tài liệu đề (README, RULES, CHECKPOINTS, RUBRIC, contracts, student_guide) và yêu cầu Claude giải thích chi tiết từng phần trước khi làm; tôi chọn làm lần lượt từng checkpoint và tự kiểm tra kết quả mỗi checkpoint (chạy lại test của nhóm `cp1`…`cp4`) trước khi cho chuyển sang checkpoint sau; tôi đọc lại code từng module cùng các quyết định thiết kế để giải thích được khi vấn đáp; tôi tự chạy lại ba lệnh sinh log, tự điền hash commit, điểm tự chấm và viết lại các phần báo cáo bằng lời của mình; tôi tự commit, push và nộp link trên LMS.
- **Cách kiểm chứng đã chạy**: autograder 27/27, test cá nhân 5/5, toàn bộ 52/52, `check_frozen` OK, benchmark hai lần giống hệt, chạy trích fact trên từng turn của hai dataset, thử câu ngoài dataset, 6 phép mutation. Mọi log trong `lab/results/` do chương trình sinh ra, tôi không sửa tay; tôi cũng không sửa file bị khóa hay `FROZEN.sha256` (`check_frozen` vẫn OK 39/39)
- **Nguồn**: tài liệu đề trong `docs/` (README, CHECKPOINTS, RUBRIC, contracts, student_guide) và helper `vi_text.py` được cấp.
- **Khó khăn / quyết định tự giải thích được**: (1) chọn tách field "ghi đè" và "cộng dồn" vì dataset buộc style phải sống qua nhiều conversation; (2) xét từng mệnh đề thay vì cả câu để tách nhiễu khỏi fact thật; (3) dùng chung `answer_from_facts` để hai agent chỉ khác phạm vi nhớ; (4) `if` thay `while` trong compact vì ngưỡng không phải trần token.
