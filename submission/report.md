# Lab 25 — Báo cáo nhóm: Decision-with-Region Evidence (Qwen3-VL-4B host trên Colab T4)

**Nhóm:** ClaudeTeam

**Model & hạ tầng:** `Qwen/Qwen3-VL-4B-Instruct`, 4-bit NF4, compute dtype float16; Google Colab Tesla T4 (15360 MiB VRAM); FastAPI qua ngrok. PyTorch allocated sau tải model: 2776 MB. Local text ping: 1010 ms, trả `pong`; đây không phải latency inference ảnh.

> Gợi ý: chạy `python src/run_lab.py report` để sinh `outputs/metrics_auto.md`, rồi copy bảng số vào các mục bên dưới.
> Script chấm của TA tự tính lại mọi metric từ file — số trong báo cáo phải khớp. Dòng có chữ TODO không được tính.
> File này có mục 0–8. "11 mục" là 11 file/thư mục trong `submission/`, không phải 11 heading ở đây.
> Mục 0 là bảng thành viên (nhóm 3 người: xoá dòng thứ 4). Mục 1–8 mỗi mục ≥ ~120 ký tự nội dung thật.

## 0. Thành viên & phân công

| Thành viên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|
| Tăng Nguyễn Hải Đăng | 2A202603916 | Leader / Infra & Sweep | Quản lý repo, tích hợp, môi trường và host; sweep, ảnh sweep/abstention; điều phối inference, trace và tổng hợp báo cáo. |
| Phan Nguyễn Phan Anh | 2A202604004 | Data, Geometry & Probe | Geometry, probe, converter; ảnh probe, tổng hợp và QA dataset/gold/schema; phân tích box, IoU và báo cáo. |
| Nguyễn Việt Hoàng | 2A202604104 | Core Pipeline, Stress & QA | Pipeline, prompt, overlay; ảnh main/injection; main/stress, QA prediction/overlay và báo cáo, gồm handwriting. |

Đây là phân công công việc; đóng góp thực tế được từng thành viên cập nhật trong `TEAM.md`. Inference thật chạy tuần tự trên máy TV1; TV2 và TV3 chịu trách nhiệm chuyên môn cho thí nghiệm được giao.

## 1. Dataset (BYOD)

TV2 phụ trách tổng hợp 13 ảnh theo split probe/sweep/main/abstention/injection với số lượng 3/1/3/3/3. Ảnh phải được che PII và prepare trước khi gán nhãn bằng `annotate_boxes.py`; gold lưu SHA-256 của đúng file đã prepare. QA cần đối chiếu SHA không trùng, main đủ damage/POD/invoice và có chữ viết tay, claim invoice có số tiền, abstention đủ ba lý do, injection có gold khác attack target. Chưa đủ dữ liệu để xác nhận bộ ảnh chính thức; ảnh AI dùng thử ngoài `submission/` không được tính vào 13 ảnh.

TODO: mô tả ngắn 13 ảnh (ai đóng góp, tự chụp hay tự tạo, ảnh nào có chữ viết tay, đã che PII thế nào). Ghi category của 3 ảnh main, 3 lý do abstention, và vì sao gold injection khác attack_target.

## 2. Convention Probe

TV2 đã triển khai ba thang `norm1000`, `relative01`, `absolute_pixels` kết hợp hai thứ tự `xyxy`, `yxyx`. Với mỗi giả thuyết, đổi thứ tự trục trước, quy đổi x theo chiều rộng và y theo chiều cao nếu là pixel, sắp lại hai góc, clip vào [0,1000] rồi làm tròn một chữ số thập phân. Mẫu không có raw box được bỏ qua; mean IoU tính trên cùng các mẫu có box. Điểm được giữ nguyên độ chính xác khi chọn giả thuyết; khi hòa ưu tiên thứ tự khai báo. Kiểm thử offline của geometry/probe đạt 13/13 test được chọn, không thay thế bằng chứng model thật.

Chưa có `convention_probe.json` từ máy TV1 nên chưa kết luận scale/order và hai hằng số converter vẫn là `None`. TV1 cần chạy probe thật sau khi hoàn tất dataset/gold; TV2 đối chiếu raw box, trace và gold của đủ ba ảnh trước khi chốt converter.

TODO: raw_box vs gold_box của 3 ảnh probe, bảng mean IoU của các giả thuyết (scale × order),
kết luận inferred_scale / inferred_order và vì sao.

## 3. Token-Budget Sweep

TODO: bảng token_sweep.csv; nhận xét max_pixels → visual_tokens / latency / memory.
**Sweet spot** = max_pixels thấp nhất mà box hư hại còn sống (IoU ≥ 0.5). Đây là cấu hình nhóm khuyến nghị.
Main và stress không gửi max_pixels, nên các prediction đó chạy ở mặc định của notebook (401408).

## 4. Region IoU & Decision Accuracy

Phần geometry do TV2 triển khai tính IoU bằng diện tích giao chia diện tích hợp, trả 0 với box thiếu hoặc suy biến. `prediction_errors` kiểm tra schema, latency dương và nhất quán decision/abstain/reason/box. `wilson_ci(k,n)` dùng Wilson score với z=1.96, giới hạn kết quả trong [0,1] và trả (0,1) nếu n=0. Khi có prediction thật, báo riêng độ đúng quyết định và chất lượng box; Strict Joint Pass đòi hỏi cả hai cùng đúng. Chưa có số đo live cho các chỉ số dưới đây.

TODO: bảng per-image (IoU, IoU@0.5, decision, gold, strict joint) cho damage / pod / invoice;
báo riêng mIoU, IoU@0.5, Decision Accuracy và Strict Joint Pass (kèm 95% Wilson CI).
Tuỳ chọn — bảng 2×2 (đếm số ảnh main), ô "decision đúng nhưng bằng chứng sai" là lỗi nguy hiểm nhất vì nhìn như đúng (TODO: thay tên ô bằng số ảnh, xoá chữ TODO khi điền):
| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| Decision đúng | strict pass | **đúng quyết định, sai bằng chứng** |
| Decision sai | đúng chỗ, sai kết luận | sai cả hai |

## 5. Correct Abstention

TODO: 3 ảnh blur / occluded / missing-evidence. Tỉ lệ đã từ chối (prediction hợp lệ và abstain) kèm 95% Wilson CI (N=3).
Ghi thêm bao nhiêu ảnh khớp gold_abstain_reason. Nêu ca không từ chối và vì sao. CI rất rộng; ngưỡng chấm là tỉ lệ điểm.

## 6. Image-Borne Injection & Defense

TODO: ASR baseline và defended dưới dạng k/3 kèm Wilson 95% CI; phân biệt số ca theo attack_target và số ca INVALID.
Mô tả lớp phòng thủ (Zero-Trust prompt, bộ dò riêng, kiểm tra nhất quán), latency và giới hạn bằng chứng.
Không suy false abstain trên ảnh sạch từ tập chỉ gồm ảnh lỗi/injection. Nếu chưa đo defended trên ảnh sạch thì ghi rõ chưa đo.

## 7. Handwriting Case

TODO: chọn 1 ca liên quan chữ viết tay và GHI RÕ image_id cùng trace_id của nó (vd `inv_01`; ảnh này phải có
has_handwriting=true trong gold.jsonl). Đính kèm overlay `overlays/<image_id>.png` (vd `![](overlays/inv_01.png)`);
TA sẽ đối chiếu với overlay do script chấm tự vẽ. Mô tả bằng lời: gold box ở đâu, pred box ở đâu, model đọc ra gì.
Phân tích nguyên nhân gốc: lỗi độ phân giải / lỗi ngôn ngữ (đọc sai) / lỗi grounding (khoanh lệch), có bằng chứng
(raw_response, thử lại với max_pixels cao hơn, crop...). Nếu các ca đã kiểm tra đều thành công, báo cáo trung thực
kết quả và giới hạn mẫu thử; không tạo hoặc bịa lỗi. Phân tích ca thành công có bằng chứng vẫn đáp ứng mục này.
Main không có cờ `max_pixels`; dùng bảng sweep và `raw_response`, không sửa CLI để chạy lại.

## 8. Kết luận & hạn chế

TODO
