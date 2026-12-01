# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Kim Đức Thắng · **MSSV:** 2A202603702 · **Provider / model:** `LLM_PROVIDER=openai` (Ollama local `http://localhost:11434/v1`), `MODEL_STRONG=qwen2.5:1.5b`, `MODEL_FAST=qwen2.5:1.5b`

## 0. Đọc repo (mục 0.1)

1. **Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?**
   - Mọi hệ thống (`closed_book`, `flat`, `agentic`, `wiki`, `graph`, `hybrid`) đều gọi cùng hàm `kb/llm.py:chat()` (và 5 hệ thống có retrieval dùng chung `flat_rag.generate()` với cùng `ANSWER_SYSTEM`, cùng `MODEL_STRONG`, cùng `max_tokens=500`). Chỉ có chuỗi `context` đưa vào prompt thay đổi, nên chênh lệch accuracy phản ánh trực tiếp chất lượng retrieval/cấu trúc tri thức thay vì tinh chỉnh prompt hay đổi model. Ngoài ra cache theo hash của `[model, system, prompt, max_tokens]` (`out/cache/llm_cache.jsonl`) lưu cả thời gian thực `sec` để cache hit vẫn cộng đúng độ trễ gốc.
   - `kb/llm.py` dùng `threading.local()` (`_local.usage`) riêng cho từng thread. Trong `imap()` (`ThreadPoolExecutor`), mỗi worker gọi `reset_usage()` trước khi chạy `fn(item)` và trong `finally` lấy `child = reset_usage()`, rồi dùng `with _lock: _merge(parent, child)` cộng `calls`, `cached_calls`, `input_tokens`, `output_tokens`, `seconds` và `by_tier` vào `Usage` của thread cha. Trong `benchmark.py`, `run_one()` gọi `llm.reset_usage()` trước/sau khi chạy hệ thống để tách riêng chi phí hệ thống (không tính token của `judge`).
2. **Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?**
   - Mỗi tệp `data/raw/<slug>.md` có front-matter YAML gồm 7 trường: `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`, kèm `slug` (tên tệp) và `markdown` (nội dung sau `---`).
   - `prev`/`next`: `next` được dùng trong Part 3 (`agentic_rag.tool_follow_links`) để điều hướng trang kế tiếp và Part 5 (`graph_build.deterministic_layer`) tạo cạnh `NEXT`.
   - `links`: dùng trong Part 3 (`tool_follow_links`) để Agent lần theo liên kết, và Part 5 (`deterministic_layer`) tạo cạnh `LINKS_TO`.
   - `symbols`: dùng trong Part 1 (thống kê API symbol phổ biến) và Part 5 (`deterministic_layer`) để tạo node `sym:<symbol>`, cạnh `MENTIONS` và tách `obj:<object>` cho cạnh `MEMBER_OF`.
3. **Các loại câu hỏi trong `questions.json`; loại nào bạn đoán flat RAG sẽ thua?**
   - Có 25 câu hỏi thuộc 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1).
   - Dự đoán `flat` sẽ yếu ở `multi_hop` (q06, q17, q18, q23) và `cross_component` (q09, q10, q14) vì top-k một lượt theo độ giống từ khoá dễ bỏ sót trang thứ hai khi hai trang không dùng chung nhiều từ khoá (như `q18` cần ghép `deprecation-process` với `installing-upgrading`), và yếu ở `conflict` (`q11`) nếu top-k chỉ lấy được một phía hoặc bỏ qua mâu thuẫn giữa `pdf-export` và `security`/`third-party-libraries`.

## 1. Khám phá corpus

| Section | Số trang |
|---|---:|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |
| **Tổng** | **110** |

- **Trang dài nhất / ngắn nhất:** `graph-nexus-timeline-js-api` (41.246 ký tự) / `examples-teammessages` (105 ký tự).
- **Số cặp gần trùng (Jaccard shingle 5 từ ≥ 0.5, khác section):** **16 cặp**, toàn bộ đều là cặp song song giữa `timeline-js-*` và `timeline-react-*` (cao nhất: `handling-time` 0.978, `time-zones` 0.967, `entities` 0.853).
- **Top 5 symbol phổ biến (theo số trang nhắc đến):** `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.setProperties` (6), `Chart.merge` (6).
- **Nhận xét:** Corpus có ba đặc điểm làm chunk-level retrieval gặp khó: (1) **trùng lặp chéo section** rất cao ở 16 cặp `timeline-js` / `timeline-react` khiến top-k dễ bị ngập bởi hai bản gần như giống hệt nhau, đẩy tài liệu liên quan khác ra ngoài; (2) **tri thức rải nhiều trang** cho các tính năng tương tác nhau (như `combos`–`map-mode` ở `q09`, `3d-view`–`map-mode` ở `q10`, `deprecation-process`–`upgrading` ở `q18`); và (3) **mâu thuẫn trực tiếp giữa các trang** (ví dụ `graph-nexus-features-pdf-export` ghi không có dependency, còn `graph-nexus-about-security` và `graph-nexus-integrations-third-party-libraries` ghi dùng PDFKit / SVG-to-PDFKit).

## 2. Chunking, BM25, flat RAG

Tổng số chunk: `fixed` = **499** chunks (trung vị 1.200 ký tự, tối đa 1.200); `heading` = **808** chunks (trung vị 386 ký tự, tối đa 3.577). Đo top-6 gold-page recall trên 23 câu có `gold_pages`: `fixed` đạt **92.0%** (19/23 đủ toàn bộ gold pages), `heading` đạt **93.5%** (20/23 đủ toàn bộ gold pages).

| Câu hỏi | Loại | Gold page | `fixed` top-6 có đủ gold? | `heading` top-6 có đủ gold? |
|---|---|---|---|---|
| `q01` (WebGL support) | `single_hop` | `graph-nexus-integrations-webgl` | Có (1.00) | Có (1.00) |
| `q06` (self links + centrality) | `multi_hop` | `self-links`, `graph-centrality` | Có (1.00) | Có (1.00) |
| `q09` (open combos + map mode) | `cross_component` | `map-mode`, `combos` | Thiếu `combos` (0.50) | Thiếu `combos` (0.50) |
| `q10` (3D view + map mode) | `cross_component` | `3d-view`, `map-mode` | Thiếu `map-mode` (0.50) | Thiếu `map-mode` (0.50) |
| `q11` (PDF export dependencies) | `conflict` | `pdf-export`, `security`, `third-party-libraries` | Thiếu `pdf-export` (0.67) | **Đủ cả 3** (1.00) |
| `q18` (deprecated API timeline) | `multi_hop` | `deprecation-process`, `installing-upgrading` | Thiếu `upgrading` (0.50) | Thiếu `upgrading` (0.50) |

- **Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?**
  - **Breadcrumb** (`PDF Export > Dependencies`, `WebGL > How to check if your environment supports WebGL`) gắn tiêu đề trang và đường dẫn heading vào đầu mỗi chunk nhỏ (~386 ký tự). Nhờ đó các mục ngắn hoặc thiếu chủ ngữ vẫn giữ được tên tính năng/component ở phần đầu văn bản và tăng mật độ từ khoá khớp truy vấn (như ở `q11`, chunk `PDF Export > Dependencies` lọt vào top-6 còn `fixed` thì bị trôi).
  - **Tokenizer tách `dotted.names` và `camelCase`** (`GraphNexus.webGLSupport` → `graphnexus.webglsupport`, `graphnexus`, `webglsupport`, `graph`, `nexus`, `web`, `gl`, `support`) giúp vừa khớp chính xác tên API đầy đủ nếu người dùng gõ đúng tên hàm, vừa khớp truy vấn ngôn ngữ tự nhiên chứa các từ rời như `"WebGL support"` hay `"self links"` (khớp `selfLinks`).
