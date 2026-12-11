# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** ClaudeTeam
- **Level/lớp:** L3B (ghi đúng mã level/lớp do coach công bố, áp dụng cả L3 và L4)
- **Link repo nhóm:** https://github.com/haidangwork1411/K5-L3B-Track3-Day25-ClaudeTeam-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Tăng Nguyễn Hải Đăng | 2A202603916 | Leader / Infra & Sweep | Quản lý repo và tích hợp; setup local, host Colab/ngrok; `sweep.py`, 1 ảnh sweep và 3 ảnh abstention; chạy/phân tích sweep, điều phối inference và trace; tổng hợp báo cáo, final audit và nộp nhóm. |
| 2 | Phan Nguyễn Phan Anh | 2A202604004 | Data, Geometry & Probe | `geometry.py`, `probe.py`, converter theo probe thật; 3 ảnh probe; tổng hợp và QA 13 ảnh, gold/schema; phân tích tọa độ, box và IoU; báo cáo Data, Geometry, Probe. |
| 3 | Nguyễn Việt Hoàng | 2A202604104 | Core Pipeline, Stress & QA | `pipeline.py`, `prompts.py`, `overlay.py`; 3 ảnh main và 3 ảnh injection; thiết kế, kiểm tra, phân tích main/stress; QA prediction/overlay; báo cáo Core Pipeline, Stress và handwriting. |

Các công việc trên là phân công, chưa khẳng định đã hoàn thành. Stress Test & QA: TV1 chuẩn bị ảnh abstention, điều phối chạy và trace; TV2 QA dataset, schema và gold; TV3 phụ trách thiết kế, phân tích stress và QA prediction/overlay.

Mọi inference thật thực hiện tuần tự trên máy TV1 để giữ một chuỗi trace. TV2 và TV3 chịu trách nhiệm chuyên môn cho các thí nghiệm được phân công.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## HoVaTen-MSSV

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## PhanNguyenPhanAnh-2A202604004

- Vai trò: TV2 — Data, Geometry & Probe.
- Phần đã làm (file / branch): `src/lab25/geometry.py` — `box_errors`, `iou`, `prediction_errors`, `wilson_ci`; `src/lab25/probe.py` — `convert_with`, `infer_convention`; `submission/converter.py` — logic quy đổi dùng chung, kiểm tra chưa cấu hình convention. Code tại commit `a0d0e4f`, nhánh `feat/tv2-data-probe`. Bổ sung 3 ảnh thật trong `submission/images/probe/` và 3 gold row có claim, decision, evidence hint/box, cờ chữ viết tay và nguồn/giấy phép trong `submission/gold.jsonl`.
- Kiểm tra: `python -m pytest tests/test_public.py -k "iou or box_errors or prediction_errors or wilson_ci or convert_with or infer_convention"` đạt **13 passed, 10 deselected**. Test riêng `box_errors` đạt **1 passed, 22 deselected**. Đây là kiểm thử offline, chưa phải kết quả inference thật.
- Kiểm tra bộ probe mới: đủ 3 category, claim/decision/evidence hint/box và cờ chữ viết tay; SHA khớp file, không trùng nhau hoặc 4 ảnh đã có ở nhánh integration; kích thước khớp gold, box hợp lệ, không còn EXIF/IPTC. Cả ba `has_handwriting=false`. Lệnh check toàn dataset vẫn báo thiếu các split còn lại trên nhánh TV2; chưa công bố READY DATA.
- Dữ liệu đã rà: TV1 tại `10a7b92` có 4 ảnh sweep/abstention, SHA khác nhau và không còn EXIF; đã soạn 4 gold row nháp bằng công cụ annotate trong `outputs/tv2_remote_review/tv1/`. Claim số tiền của ảnh invoice cần TV1 xác nhận trước khi dùng chính thức. TV3 tại `82734c9` có code pipeline/prompt/overlay nhưng chưa có 6 ảnh main/injection; chưa có gold hoặc convention probe thật trên các nhánh đã kiểm tra.
- Ghi chú kiến thức để tự giải thích: IoU là diện tích giao chia diện tích hợp; box chuẩn phải có thứ tự góc đúng, tọa độ hữu hạn trong 0–1000 và diện tích nằm trong khoảng mở (0.002, 0.90). Khi đổi pixel, trục x chia chiều rộng, trục y chia chiều cao sau khi đổi thứ tự trục. Probe thử đủ 6 giả thuyết, chọn mean IoU cao nhất, giữ thứ tự khai báo khi hòa. Wilson CI biểu diễn độ bất định của tỉ lệ k/n; n=0 trả (0,1).
- Khó khăn và cách xử lý: Python mặc định là bản MSYS2 chưa có dependency; đã tạo `.venv` bằng Python Windows và cài `requirements.txt`. Thành viên cho phép dùng ảnh Internet thay vì cung cấp ảnh tự chụp; đã chọn ảnh chụp thật có quyền tái sử dụng trên Wikimedia Commons, ghi công và công khai rằng ảnh không đáp ứng tiêu chí BYOD tự chụp/tự tạo của đề gốc. Đã prepare trước gán nhãn; hai ảnh resize, cả ba EXIF cuối rỗng. Chưa có đủ dữ liệu các thành viên và probe thật; hai hằng số converter vẫn `None`, chưa chốt DATA/CONVERTER và không gọi endpoint trên máy TV2.
- Phạm vi AI hỗ trợ: hỗ trợ viết code, chạy test, tìm và kiểm tra nguồn ảnh web, chuẩn bị metadata/gold, rà nhánh TV1/TV3 và soạn ghi chú này. Ba ảnh AI minh họa trước đó chỉ nằm trong `outputs/tv2_probe_drafts/` để dùng thử, không đưa vào bộ probe mới. Thành viên cần tự đọc code và xác nhận nội dung cá nhân trước khi nộp.
