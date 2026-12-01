# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Kim Đức Thắng · **MSSV:** 2A202603702 · **Provider / model:** `LLM_PROVIDER=openai` (Google AI Studio OpenAI-compatible), `MODEL_STRONG=gemini-3.1-flash-lite-preview`, `MODEL_FAST=gemini-flash-lite-latest`

## 0. Đọc repo (mục 0.1)

1. **Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?**
   - Mọi hệ thống (`closed_book`, `flat`, `agentic`, `wiki`, `graph`, `hybrid`) đều gọi cùng hàm `kb/llm.py:chat()` (và 5 hệ thống có retrieval dùng chung `flat_rag.generate()` với cùng `ANSWER_SYSTEM`, cùng `MODEL_STRONG`, `max_tokens=500`). Chỉ có `context` thay đổi nên chênh lệch accuracy phản ánh trực tiếp chất lượng retrieval/cấu trúc tri thức. Cache theo hash `[model, system, prompt, max_tokens]` (`out/cache/llm_cache.jsonl`) lưu cả `sec` để cache hit vẫn báo độ trễ gốc.
   - `kb/llm.py` dùng `threading.local()` (`_local.usage`) cho từng thread. Trong `imap()` (`ThreadPoolExecutor`), mỗi worker gọi `reset_usage()` trước khi chạy và ở `finally` gộp `child = reset_usage()` vào `parent` dưới `_lock` (`_merge(parent, child)`). Trong `benchmark.py`, `run_one()` gọi `reset_usage()` trước/sau hệ thống để tách riêng chi phí hệ thống (loại trừ `judge`).
2. **Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?**
   - Front-matter YAML gồm `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`, kèm `slug` (tên tệp) và `markdown`.
   - `prev`/`next`: dùng `next` trong Part 3 (`tool_follow_links`) và Part 5 (`deterministic_layer` tạo cạnh `NEXT`). `links`: dùng trong Part 3 (`tool_follow_links`) và Part 5 (cạnh `LINKS_TO`). `symbols`: dùng trong Part 1 (thống kê API) và Part 5 (node `sym:<symbol>`, cạnh `MENTIONS` và `MEMBER_OF` tới `obj:<object>`).
3. **Các loại câu hỏi trong `questions.json`; loại nào đoán flat RAG sẽ thua?**
   - 25 câu thuộc 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1).
   - Dự đoán `flat` sẽ yếu ở `multi_hop` / `cross_component` (do truy hồi 1 lượt dễ sót trang thứ hai ít trùng từ khoá như `q09`, `q10`, `q18`) và `conflict` (`q11`) nếu bỏ sót một phía mâu thuẫn.

## 1. Khám phá corpus

| Section | Số trang | | Section | Số trang |
|---|---:|---|---|---:|
| `timeline-js` | 24 | | `basics` | 8 |
| `timeline-react` | 21 | | `best-practices` | 7 |
| `examples` | 13 | | `integrations` | 6 |
| `features` | 12 | | `about` | 5 |
| `installing` | 10 | | `graph-nexus` | 3 |
| `site` | 1 | | **Tổng** | **110** |

- **Trang dài nhất / ngắn nhất:** `graph-nexus-timeline-js-api` (41.246 ký tự) / `examples-teammessages` (105 ký tự).
- **Cặp gần trùng (Jaccard shingle 5 từ ≥ 0.5, khác section):** **16 cặp** (`timeline-js-*` ↔ `timeline-react-*`, cao nhất: `handling-time` 0.978, `time-zones` 0.967).
- **Top symbol:** `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.setProperties` (6), `Chart.merge` (6).
- **Nhận xét:** Chunk-level retrieval gặp khó vì (1) 16 cặp trùng lặp `timeline-js`/`react` dễ chiếm chỗ top-k; (2) thông tin cho một câu hỏi thường rải qua nhiều trang (`combos`–`map-mode`, `3d-view`–`map-mode`, `deprecation-process`–`upgrading`); (3) tồn tại mâu thuẫn trực tiếp giữa các trang (ví dụ yêu cầu thư viện PDF).

## 2. Chunking, BM25, flat RAG

Số chunk: `fixed` = **499** (trung vị 1.200 ký tự, max 1.200); `heading` = **808** (trung vị 386 ký tự, max 3.577). Top-6 gold-page recall trên 23 câu có gold: `fixed` **92.0%** (19/23 đủ) vs `heading` **93.5%** (20/23 đủ).

| Câu hỏi | Gold page | `fixed` top-6 đủ gold? | `heading` top-6 đủ gold? |
|---|---|---|---|
| `q01` (WebGL support) | `integrations-webgl` | Đủ (1.00) | Đủ (1.00) |
| `q06` (self links + centrality) | `self-links`, `graph-centrality` | Đủ (1.00) | Đủ (1.00) |
| `q09` (open combos + map mode) | `map-mode`, `combos` | Thiếu `combos` (0.50) | Thiếu `combos` (0.50) |
| `q10` (3D view + map mode) | `3d-view`, `map-mode` | Thiếu `map-mode` (0.50) | Thiếu `map-mode` (0.50) |
| `q11` (PDF export dependencies) | `pdf-export`, `security`, `third-party-libraries` | Thiếu `pdf-export` (0.67) | **Đủ cả 3** (1.00) |
| `q18` (deprecated API timeline) | `deprecation-process`, `installing-upgrading` | Thiếu `upgrading` (0.50) | Thiếu `upgrading` (0.50) |

- **Vai trò breadcrumb & tokenizer:** Breadcrumb (`PDF Export > Dependencies`) giữ ngữ cảnh tên trang/mục ở đầu mỗi chunk ngắn nên giúp `q11` kéo `pdf-export` vào top-6. Tokenizer tách `dotted.names` và `camelCase` (`GraphNexus.webGLSupport` → `graphnexus.webglsupport`, `graph`, `nexus`, `web`, `gl`, `support`) giúp truy vấn tiếng Anh tự nhiên (`"WebGL support"`, `"self links"`) khớp đúng ký hiệu API (`selfLinks`).

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---:|---|---|
| `q01` (dừng bước 1) | 1 | `answer()` | `sufficient=True` ngay từ `tool_search` ban đầu |
| `q02` (mở trang đầy đủ) | 2 | `open_page(graph-nexus-integrations-webgl)` → `answer()` | `sufficient=True` sau khi đọc trang đầy đủ |
| `q07` (truy vấn nhiều lượt) | 3 | `search(centrality measures direction)` → `search(Closeness Betweenness link direction centrality)` → `answer()` | `sufficient=True` sau khi gom đủ cả 3 độ đo |
| `q24` (unanswerable) | 2 | `search(license cost pricing commercial)` → `search(pricing commercial license cost)` | Bị kẹt (`added == []`, không có bằng chứng mới, `sufficient=False`) |

*(Lưu ý: trên 25 câu benchmark, agent dùng `search` và `open_page` đã đủ điều kiện dừng nên không phát sinh bước `follow_links`.)*
- **Chi phí so với `flat`:** `agentic` tốn trung bình **2.2** LLM calls (tăng **+1.2** calls/câu), **2,035 / 102** token so với **1,051 / 66** của `flat` (**1.85×** chi phí/câu: `$0.000244` vs `$0.000132`), bù lại accuracy tăng từ **88% → 98%**.

## 4. Compiled wiki

- **Dòng `CONFLICT:` tìm được trong `data/wiki/_lint.md` (4 dòng):**
  - `build-typescript`: `CONFLICT: One source states Graph Nexus is implemented in dependency-free JavaScript ES modules and bundled with esbuild [graph-nexus-timeline-js-architecture], while other installation guides focus on using Webpack, Rollup, or Parcel for bundling [graph-nexus-best-practices-obfuscation-requirements].`
  - `build-typescript`: `CONFLICT: One source states the timeline adds nothing to the global scope [graph-nexus-timeline-js-architecture], while other sources note that the UMD module sets a GraphNexus global variable for backwards compatibility [graph-nexus-installing-importing-graph-nexus].`
  - `combos`: `CONFLICT: graph-nexus-basics-combos lists "lens, concentric, grid, sequential, and none" as available layouts for open combos, whereas graph-nexus-basics-layout-basics specifically identifies "lens" as the default layout [graph-nexus-basics-combos], [graph-nexus-basics-layout-basics].`
  - `map-mode`: `CONFLICT: chart.export() documentation states that in map mode, the extents and fitTo options are ignored [graph-nexus-features-chart-export], whereas the PDF export documentation suggests that PDF page size can be controlled using fitTo [graph-nexus-features-pdf-export].`
  - **Kiểm chứng mâu thuẫn PDF (`q11`) trên trang gốc:** `graph-nexus-features-pdf-export.md` ghi `"None. The PDF writer is built into Nexus..."`, trái ngược với `graph-nexus-about-security.md` và `graph-nexus-integrations-third-party-libraries.md` (`"PDF export uses PDFKit and can also use SVG-to-PDFKit"`). Dù `page_notes` trích đúng cả hai bên, `export.md` vẫn ghi `"None found."` vì 15 `related_facts` top BM25 của chủ đề `export` bị kéo về SVG/CORS thay vì PDFKit; trong khi `dependencies-security.md` có ghi lại cả hai ý ở mục *Conflicts and caveats* nhưng thiếu nhãn `CONFLICT:`.
- **Chi phí index wiki (`out/index_costs.json`):** **122** lời gọi, **177,953** token vào / **31,446** token ra (`$0.0304`, 1,084.8s).

## 5. Knowledge graph

Tổng cộng **762 node**, **3,206 cạnh** (đã sửa lỗi `slug` trên Windows để `load_pages()` nhận đúng slug).

| Loại node / quan hệ | Số lượng | Lớp |
|---|---:|---|
| Node: `Symbol` (266), `Page` (110), `Section` (11), `Object` (11) | 398 | `deterministic` |
| Node: `Option` (78), `Feature` (76), `Value` (50), `Library` (46), `Method` (41), `Mode` (33), `Component` (26), `Event` (14) | 364 | `llm` |
| Cạnh: `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) | 1,242 | `deterministic` |
| Cạnh: `CONFIGURED_BY` (179), `PART_OF` (167), `REQUIRES` (137), `DEFAULT_IS` (60), `INCOMPATIBLE_WITH` (26), `IGNORES` (24), `ALTERNATIVE_TO` (18), `REPLACED_BY` (17) | 628 | `llm` |
| Cạnh: `MENTIONED_IN` (848), `RELATED` (488) | 1,336 | `derived` |

- **Tỉ lệ triple bị loại (trên 640 triple thô):** sai ontology **0.0%** (0/640), sai evidence **1.9%** (12/640).
- **3 triple hữu ích nhất:**
  1. `3D view -[INCOMPATIBLE_WITH]-> map mode` `[graph-nexus-features-3d-view]`
  2. `Map -[INCOMPATIBLE_WITH]-> Combo.open` `[graph-nexus-basics-map-mode]` (`"You can't open combos in map mode..."`)
  3. `Combos -[IGNORES]-> inner items` `[graph-nexus-about-performance]` (`"...only need to consider items on the top level of the chart"`)
- **1 triple sai lọt qua bộ lọc và vì sao lọt:** `fitTo (Option) -[DEFAULT_IS]-> view (Value)` `[graph-nexus-features-pdf-export]` với evidence `"extents: 'chart',  // 'view' (default): what is on screen"`. Lọt vì `fitTo`/`view`/`DEFAULT_IS` hợp lệ ontology và câu trích dẫn có thật trên trang, nhưng `evidence_ok` chỉ kiểm tra chuỗi con mà không kiểm tra quan hệ cú pháp (`'view'` là mặc định của `extents`, không phải `fitTo`).

## 6. GraphRAG

- **`q11` (mâu thuẫn PDF):** Với `HUB_DEGREE=40`, subgraph từ 7 seed (`ent:pdf export`, `ent:library`, `ent:export`, `ent:nexus` + 3 trang BM25) có **156 node, 384 cạnh**, đi qua **52 trang**; nhưng top-6 trang giữ lại trong `textualize` (`chart-export`, `pdf-export`, `architecture`, `graph-nexus`, `timeline-js-export`, `plain-javascript`) chỉ đạt **recall 33%** (lọt `security` và `third-party-libraries` vì seed quá rộng như `ent:nexus`/`ent:export` ưu tiên các trang có nhiều cạnh export/cấu trúc khác). Trong khi đó `flat` top-6 lấy đủ cả 3 trang gold (**recall 100%**).
- **Bỏ hub cut-off (`HUB_DEGREE = ∞`):** Subgraph phình từ **156 → 282 node** (**+81%**), **384 → 808 cạnh** (**+110%**), lan tới **97/110 trang** gần như cả corpus. Dù `MAX_FACTS=40` và `MAX_PAGES=6` kìm lại 6 trang cuối, chi phí duyệt và nhiễu cạnh tăng mạnh.

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 32% | 0% | 7.37 | 1.0 | 41 / 104 | 0.0000 | 0 |
| flat | 88% | 93% | 5.25 | 1.0 | 1051 / 66 | 0.0001 | 0 |
| agentic | 98% | 92% | 5.27 | 2.2 | 2035 / 102 | 0.0002 | 0 |
| wiki | 58% | 88% | 3.06 | 1.0 | 1240 / 49 | 0.0001 | 0 |
| graph | 80% | 70% | 8.27 | 1.0 | 2811 / 53 | 0.0003 | 0 |
| hybrid | 92% | 96% | 7.76 | 1.0 | 3036 / 58 | 0.0003 | 0 |

*(Theo loại câu: `agentic` 100% ở `single_hop`, `multi_hop`, `cross_component`, `aggregation`, `unanswerable` và 50% ở `conflict`; `hybrid` đạt 100% ở `multi_hop` & `cross_component`, 92% `single_hop`, 75% `aggregation`, 50% `conflict`; `flat` đạt 92% `single_hop`, 88% `multi_hop`, 83% `cross_component`, 75% `aggregation`, 50% `conflict`; chi tiết xem `out/benchmark.md`.)*

1. **Hệ thống thắng từng loại câu & dẫn chứng:** `agentic` thắng toàn diện (**98%**) nhờ biết search bổ sung khi thiếu mảnh ghép (ví dụ `q07` chạy 2 vòng search để gom đủ cả Betweenness, PageRank và EigenCentrality đạt `1.0` trong khi `flat` chỉ được `0.5`). Trên nhóm `multi_hop + cross_component + conflict` (`n=8`), `hybrid` và `agentic` cùng dẫn đầu (**93.8%**) hơn `flat` (**81.2%**, +12.5 điểm %): `hybrid` đạt `1.0` ở `q14` và `q18` (nhờ kết hợp subgraph và chunk BM25) còn `flat` chỉ đạt `0.5`. Ngược lại, `wiki` thua mạnh ở `aggregation` (**0%**) và `single_hop` (**62%**) vì bước biên dịch làm mất chi tiết rời rạc (`q21` liệt kê 17 ngôn ngữ WebGL, `q22` giá trị trả về của `chart.getAggregateInfo()`).
2. **Recall có giải thích hết accuracy?** Không. Nhiều trường hợp `recall = 1.0` nhưng `score = 0.0` hoặc `0.5`: (a) `flat` và `hybrid` trên `q11` đều lấy đủ 3 trang gold (`recall=1.0`) nhưng chỉ đạt `0.5` vì generator chọn khẳng định dùng PDFKit thay vì chỉ ra mâu thuẫn; (b) `graph` & `hybrid` trên `q03` có `recall=1.0` nhưng `0.0` vì `best_chunk` của `layout-basics` ghép vào ngữ cảnh không trúng đoạn mô tả mặc định `organic`; (c) `wiki` trên `q21`, `q22` đạt `recall=1.0` (do `[slug]` xuất hiện trong bài wiki) nhưng `0.0` do bài wiki đã tóm tắt mất chi tiết cần hỏi.
3. **Điểm hoà vốn:** `wiki` tốn **$0.0304** (177,953/31,446 tok) và tốn **$0.000143/q** (1,240/49 tok); `graph` tốn **$0.0312** (127,424/46,184 tok) và **$0.000302/q** (2,811/53 tok). Vì cả hai đều tốn token và chi phí mỗi câu **cao hơn** `flat` (**$0.000132/q**, 1,051/66 tok), **không có điểm hoà vốn** so với `flat` ở cấu hình hiện tại.
4. **Kiểm tra tay 5 câu của judge & thiên lệch:** Kiểm tra 5 câu (`flat q11`, `flat q14`, `agentic q18`, `wiki q21`, `graph q03`) → đồng ý **4/5**. Câu không đồng ý là `agentic q18`: câu trả lời thiếu chi tiết `"major versions are released roughly once a year"` (recall 0.5) nhưng judge vẫn chấm `1.0` thay vì `0.5`. Khi judge dùng cùng model với generator (`gemini-3.1-flash-lite-preview`), có nguy cơ tự ưu ái văn phong quen thuộc (self-preference) và nới tay với câu trả lời trôi chảy nhưng thiếu ý phụ (Zheng et al. 2023, Panickssery et al. 2024).
5. **Kiểm định ý nghĩa (bootstrap 1.000 lần trên 25 câu):** `agentic - flat` = **+10.0 điểm %**, 95% CI **[+2.0, +18.0]** (không chứa 0 → khác biệt có ý nghĩa); `flat - wiki` = **+30.0 điểm %**, 95% CI **[+16.0, +44.0]** (có ý nghĩa); `hybrid - flat` = **+4.0 điểm %**, 95% CI **[-8.0, +14.0]** (chứa 0 → chưa đủ bằng chứng tách biệt ở `n=25`).
- **Bonus Global Summaries (`kb/global_rag.py`):** Gom **14 cộng đồng** bằng `nx.community.louvain_communities` (index tốn 14 calls, 40,329/9,278 tok, `$0.0077`), chạy map-reduce trên nhóm `aggregation (n=2)` đạt **25%** (`q07 = 0.5`, `q21 = 0.0`, 15 calls/câu, ~$0.00125/câu). Kết quả cho thấy Global Search giúp câu tổng hợp ý toàn bài (`q07`: tăng từ `0.0` ở local `graph` lên `0.5`) nhưng mất các danh sách chi tiết dài (`q21`: tụt từ `1.0` xuống `0.0` do tóm tắt cộng đồng nén mất 17 ngôn ngữ).
- **Giới hạn:** Cỡ mẫu `n=25` (`conflict` n=1, `aggregation` n=2), chạy 1 lần mỗi câu, dùng free tier nên giá `$0.10/$0.40` là giá tham chiếu, judge dùng cùng model với generator.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **BM25 heading-chunking (`flat`) kết hợp vòng lặp kiểm tra đủ ngữ cảnh (`agentic`)** vì nó đạt **98% accuracy** (vượt trội `flat` 88%, CI 95% [+2, +18] điểm %) với chi phí chỉ **$0.00024/câu** và **không cần chi phí hay độ phức tạp dựng wiki/graph**. Trong thực tế, tôi chỉ bổ sung thêm lớp `hybrid` Knowledge Graph nếu hệ thống cần trả lời nhiều câu ràng buộc tương thích chéo nhiều module hoặc cần truy vết quan hệ có trích dẫn bằng chứng tường minh, vì `wiki` dễ làm rơi mất chi tiết API cụ thể (58%) còn `graph` đơn lẻ tăng gấp đôi độ dài prompt mà vẫn bỏ sót khi seed không trúng từ khoá."*
