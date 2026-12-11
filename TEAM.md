# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** ClaudeTeam
- **Level/lớp:** L3B (ghi đúng mã level/lớp do coach công bố, áp dụng cả L3 và L4)
- **Link repo nhóm:** https://github.com/haidangwork1411/K5-L3B-Track3-Day25-ClaudeTeam-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Tăng Nguyễn Hải Đăng | 2A202603916 | Leader / Infra & Sweep | Tích hợp repo; setup và host Colab/ngrok; `sweep.py`; chuẩn bị 13 ảnh, privacy và gold với AI hỗ trợ; hỗ trợ QA pipeline/overlay; chốt convention, chạy inference và tổng hợp báo cáo. |
| 2 | Phan Nguyễn Phan Anh | 2A202604004 | Data, Geometry & Probe | Triển khai `geometry.py`, `probe.py`, logic converter ban đầu và đóng góp tài liệu. Ảnh web thử nghiệm của TV2 không dùng trong bộ nộp. |
| 3 | Nguyễn Việt Hoàng | 2A202604104 | Core Pipeline, Stress & QA | Triển khai ban đầu `pipeline.py`, `prompts.py`, `overlay.py`; TV1 hỗ trợ review và hai sửa QA khi tích hợp. |


Mọi inference thật được thực hiện tuần tự trên máy TV1 để giữ một chuỗi trace. AI hỗ trợ triển khai code, review, annotation, tích hợp, QA.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## TangNguyenHaiDang-2A202603916



- Vai trò: Leader / Infra & Sweep; quản lý và điều phối nhóm, hạ tầng, sweep và tích hợp.
- Đóng góp thực tế: Thiết lập môi trường local, host Qwen3-VL-4B-Instruct trên Colab T4 qua ngrok; triển khai `src/lab25/sweep.py` tại `72c8a2d`. Chuẩn bị ảnh sweep/abstention, hỗ trợ bổ sung ảnh, privacy và annotation cho dataset; tổng hợp gold tại `f5cb842` và `71c043e`. Tích hợp branch, hỗ trợ hai sửa QA consistency/overlay tại merge `be49f86`, chốt hai hằng số convention sau probe thật tại `c4983e4`. Trực tiếp điều phối và chạy inference tuần tự, quản lý trace, tổng hợp báo cáo và final QA.
- Kiến thức chuyên môn: Host model lượng tử hóa 4-bit NF4 trên GPU; so sánh visual tokens, latency, peak memory và IoU khi đổi budget. Trong lần sweep này không có mức đạt IoU 0.5; latency không tăng đơn điệu. Hash chain giúp kiểm tra tính nhất quán của trace, còn tích hợp theo thứ tự giúp tránh ghi đè kết quả.
- Khó khăn và cách xử lý: Endpoint ngrok phụ thuộc phiên Colab và cấu hình kết nối; các bước annotation, probe và sweep phụ thuộc geometry, dữ liệu và converter. Nhóm tách các gate và điều phối một máy chạy inference để quản lý trace.

## PhanNguyenPhanAnh-2A202604004



- Vai trò: Data, Geometry & Probe.
- Đóng góp thực tế: Tại `a0d0e4f`, triển khai `src/lab25/geometry.py` gồm `iou`, `box_errors`, `prediction_errors`, `wilson_ci`; `src/lab25/probe.py` gồm `convert_with`, `infer_convention`; và logic quy đổi ban đầu trong `submission/converter.py`. Bổ sung tài liệu và rà dataset/gold theo ghi nhận của TV2. TV1 chốt hai hằng số converter sau probe thật.
- Kiến thức chuyên môn: Box được chuẩn hóa về xyxy 0–1000; IoU đo giao trên hợp và validation kiểm tra biên, thứ tự, diện tích. Probe so sánh sáu giả thuyết scale/order; kết quả chung chọn norm1000/xyxy, mean IoU 0.4753, không chứng minh mọi box khoanh đúng. Wilson CI thể hiện độ bất định khi mẫu nhỏ.
- Khó khăn và cách xử lý: ghi nhận Python mặc định trên máy chưa có dependency và đã tạo `.venv`; trước khi có dữ liệu/probe thật, converter giữ hai hằng số `None` để tránh đoán.


## NguyenVietHoang-2A202604104



- Vai trò: Core Pipeline, Stress & QA.
- Đóng góp thực tế: Tại `82734c9`, triển khai ban đầu `src/lab25/pipeline.py`, gồm `enforce_consistency`; `src/lab25/prompts.py`, gồm defended system prompt; và `src/lab25/overlay.py`. TV1 hỗ trợ review và hai sửa QA khi tích hợp tại `be49f86`. Phạm vi phân công còn gồm phương pháp main/stress, abstention, injection, handwriting và QA.
- Kiến thức chuyên môn: Decision-with-Region gắn quyết định với box bằng chứng; consistency ép output mâu thuẫn về schema, còn prompt Zero-Trust coi chữ trong ảnh là dữ liệu không tin cậy. Overlay giúp so box dự đoán với gold. Kết quả chung có decision accuracy 3/3 nhưng strict joint 0/3; defended abstention 3/3 và ASR 0/3, chưa đủ để kết luận tổng quát.
- Khó khăn và cách xử lý: Lúc review, hai test consistency bị chặn bởi `box_errors` chưa tích hợp; sau khi có geometry, chúng đã pass. Khi tích hợp, sửa output abstain và làm hai box trùng trong overlay dễ phân biệt.
