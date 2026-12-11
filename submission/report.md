# Lab 25 — Báo cáo nhóm: Decision-with-Region Evidence (Qwen3-VL-4B host trên Colab T4)

**Nhóm:** ClaudeTeam

**Model & hạ tầng:** TODO (vd: `Qwen/Qwen3-VL-4B-Instruct`, 4-bit NF4, Colab T4, ngrok)  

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

Phần dữ liệu Phan Nguyễn Phan Anh bàn giao gồm 3 ảnh probe thật: damage, POD và invoice. Theo yêu cầu bổ sung của thành viên, cả ba được lấy từ Internet với nguồn và quyền tái sử dụng ghi bên dưới; **đây không phải ảnh nhóm tự chụp/tự tạo, nên không đáp ứng tiêu chí BYOD của đề gốc**. Hai ảnh đầu được thu nhỏ bằng `prepare_images.py`; ảnh hóa đơn là bản thumbnail 1280px của nguồn. Không thay đổi nội dung cảnh hay số tiền. Cả ba file cuối không còn EXIF; gold được lưu bằng `annotate_boxes.py` sau prepare, với SHA-256 của đúng file bàn giao. Nhãn bên dưới là gold do người gán, không phải prediction của model.

| image_id / category | Claim (tóm tắt; câu đầy đủ trong gold) | gold_decision | Vùng bằng chứng; box xyxy 0–1000 | has_handwriting |
|---|---|---|---|---|
| `probe_damage` / damage | Góc dưới kiện FedEx bị móp và rách | APPROVE | Góc dưới bị ép và mép carton rách: `[605, 645, 842, 941]` | false |
| `probe_pod` / pod | Kiện hàng đã được giao, đặt ngay trước cửa | APPROVE | Toàn bộ kiện hàng trên bậc cửa: `[248, 159, 684, 716]`. Claim kiểm tra giao hàng, không đánh giá tình trạng kiện. | false |
| `probe_invoice` / invoice | Hoàn trả 184.59 CNY, khớp TOTAL trước điều chỉnh làm tròn tiền mặt | APPROVE | Dòng 合计 (TOTAL) cùng số 184.59: `[189, 202, 977, 296]`; không khoanh các dòng làm tròn, tiền đưa hoặc tiền thừa | false |

Nguồn và ghi công cho đúng từng ảnh:

- `probe_damage.jpg`: Tony Webster, [Damaged FedEx Box — Corner Smashed In Cardboard Shipping Container](https://commons.wikimedia.org/wiki/File:Damaged_FedEx_Box_-_Corner_Smashed_In_Cardboard_Shipping_Container_(53371562280).jpg), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Thay đổi: resize xuống 2048×1536, xóa EXIF; không sửa cảnh.
- `probe_pod.jpg`: [Meanwell Packaging](https://meanwell-packaging.co.uk/), [Damaged fragile parcel delivered to doorstep](https://commons.wikimedia.org/wiki/File:Damaged_fragile_parcel_delivered_to_doorstep.jpg), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Thay đổi: resize xuống 2048×1366; EXIF cuối rỗng; không sửa cảnh.
- `probe_invoice.jpg`: Smyth, [Chinese Swedish rounding](https://commons.wikimedia.org/wiki/File:Chinese_Swedish_rounding.jpg), trang nguồn khai báo [public domain / PD-ineligible](https://commons.wikimedia.org/wiki/Template:PD-ineligible). Dùng thumbnail 1280×973; ảnh nguồn đã chỉ chụp phần dưới hóa đơn; EXIF cuối rỗng; không sửa chữ/số.

Không có chữ viết tay trong 3 ảnh probe; yêu cầu ít nhất một ảnh có chữ viết tay phải được đáp ứng ở tập main. Ảnh AI thử trước đó vẫn nằm ngoài `submission/` và không được dùng thay cho bộ probe này. Toàn nhóm vẫn cần đủ 13 ảnh theo split 3/1/3/3/3, main đủ ba category và claim invoice có số tiền, abstention đủ ba lý do, injection có gold khác attack target; chưa xác nhận hoàn tất toàn bộ dataset.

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
