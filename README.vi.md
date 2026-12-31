# customized-FedML — FATRAF 2.0

[English](README.md) · [Français](README.fr.md) · [Nederlands](README.nl.md) · **Tiếng Việt**

Gói Python `fatraf` phát hiện bất thường trong chuỗi thời gian một hoặc nhiều kênh. Kiến trúc Transformer–Fourier dựa trên [ATRAF 2.0](https://github.com/telagment/ATRAF) với giao thức FedAvg đồng bộ. Các quy trình LockEdge, VAE-LSTM, RUL và FedML cũ nằm ngoài phạm vi đã kiểm chứng.

**Nghiên cứu gốc về ATRAF và FATRAF**

Huong Thu Truong, Bac Phuong Ta, Quang Anh Le, Dan Minh Nguyen, Cong Thanh Le, Hoang Xuan Nguyen, Ha Thu Do, Hung Tai Nguyen, Kim Phuc Tran. [Light-weight federated learning-based anomaly detection for time-series data in industrial control systems](https://doi.org/10.1016/j.compind.2022.103692). *Computers in Industry*, 140 (2022), 103692.

## Bảng kết quả

Sau khi tải hoặc sao chép kho mã, mở [bảng kết quả](docs/results-dashboard.html) trong trình duyệt. Trang hoạt động ngoại tuyến. Chọn **Tiếng Việt** trong trình đơn ở đầu trang.

![Bảng kết quả](docs/images/interface.webp)

Điểm số trên dữ liệu kiểm thử riêng và ngưỡng cục bộ từ lần mô phỏng nhanh. Độ chính xác thay đổi đáng kể giữa các máy khách. Đây là kiểm tra hoạt động cơ bản, chưa tối ưu tham số để đánh giá hiệu năng.

[Tóm tắt](docs/quick-run-summary.json) · [Điểm số](docs/images/fatraf-quick-run.png)

## Tái lập kết quả

Dùng Python 3.10 trở lên và PyTorch tương thích CPU hoặc CUDA. Chạy các lệnh tại thư mục gốc.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m fatraf --help
```

Mô phỏng nhanh dùng ba máy khách ECG, mỗi máy hai kênh. Chạy hai vòng cho bộ tự mã hóa và hai vòng cho bộ tái dựng.

```bash
DATA=FedML-Server/VAE-LSTM-related/datasets/NAB-known-anomaly
python -m fatraf simulate --channels 2 --config configs/quick.json \
  --client ecg1="$DATA/ecg_1.npz" \
  --client ecg2="$DATA/ecg_2.npz" \
  --client ecg4="$DATA/ecg_4.npz" --output runs/ecg
```

Tạo lại biểu đồ

```bash
python -m pip install matplotlib
python docs/plot_quick_run.py runs/ecg
```

Nếu bỏ `--config`, độ dài cửa sổ là 200, độ dài tiềm ẩn là 100, mỗi giai đoạn có năm vòng và mỗi vòng huấn luyện cục bộ một epoch. Các trường JSON nằm trong [FederationConfig](fatraf/federation.py) và [Config](fatraf/detector.py).

## Huấn luyện tại nhiều cơ sở

Bên điều phối khởi tạo phiên rồi gửi cùng một điểm kiểm tra cho các cơ sở qua kênh riêng có xác thực và bảo mật.

```bash
python -m fatraf init --channels 2 --clients siteA siteB \
  --config configs/quick.json --output runs/global0.pt
```

Mỗi cơ sở giữ nguyên dữ liệu huấn luyện trong suốt phiên. Tại cơ sở thứ hai, thay bằng `siteB`, `local_B.npz` và `updateB.pt`.

```bash
python -m fatraf client-update --checkpoint global0.pt \
  --client siteA --data local_A.npz --output updateA.pt
```

Bên điều phối tổng hợp cập nhật theo số cửa sổ huấn luyện. Mọi máy đã đăng ký phải tham gia từng vòng. Cập nhật thiếu, trùng, lỗi thời hoặc sai phiên bị từ chối.

```bash
python -m fatraf aggregate --checkpoint runs/global0.pt \
  --updates updateA.pt updateB.pt --output runs/global1.pt
```

Lặp lại cập nhật và tổng hợp với tên tệp mới đến khi `next_stage = complete`. Nếu chạy lại một vòng, dùng đúng điểm xuất phát của vòng đó. Sau đó đánh giá tại từng cơ sở bằng mô hình cuối. `global4.pt` ứng với cấu hình nhanh. Giữ `detector.pt` tại cơ sở vì tệp chứa tham số chuẩn hóa và ngưỡng cục bộ.

```bash
python -m fatraf evaluate --checkpoint global4.pt --client siteA \
  --data local_A.npz --output runs/siteA
python -m fatraf score --detector runs/siteA/detector.pt \
  --data new_test.npz --output runs/siteA_replay
```

## Dữ liệu và đánh giá

Tệp NPZ chứa mảng hữu hạn `training` và `test` có dạng (thời gian, kênh), hoặc véc-tơ nếu chỉ có một kênh. Chỉ cần `training` khi huấn luyện và `test` khi tính điểm. Khi đánh giá, thêm một trong hai trường `test_labels` (0/1) hoặc `idx_anomaly_test` (chỉ số từ 0). Chia theo thời gian trước khi tạo cửa sổ. Chuẩn hóa dựa trên phần đầu tập huấn luyện. Giữ ít nhất hai cửa sổ đầy đủ để hiệu chuẩn không dùng nhãn. Ngưỡng cục bộ dựa trên phân vị hoặc KQp chuẩn hóa.

Giai đoạn đầu huấn luyện liên kết bộ tự mã hóa. Giai đoạn sau cố định bộ mã hóa và giải mã rồi huấn luyện bộ tái dựng các token tiềm ẩn trung tâm bị che. Điểm gắn với cuối cửa sổ. Báo cáo tách bất thường ở bất kỳ vị trí nào trong cửa sổ và bất thường ở điểm cuối, không hiệu chỉnh hồi cứu.

## Giới hạn

FedAvg trao đổi tệp từ nguồn tin cậy. Phần mềm không cung cấp dịch vụ mạng bảo mật, tổng hợp an toàn, quyền riêng tư vi sai hay khả năng chịu lỗi Byzantine. Cập nhật có thể tiết lộ dữ liệu. Máy chủ không tự kiểm tra được danh tính và số mẫu khai báo. Không mở lệnh cho dịch vụ tải tệp công cộng. Tham số và điểm kiểm tra cũ không tương thích.

[Kiểm chứng](docs/fatraf-verification.md) · [Tài liệu cũ](docs/legacy.md)

[Quy trình đầy đủ bằng tiếng Anh](README.md)
