# Nhận diện loại nông sản và phân loại tươi, hỏng bằng CNN

Đồ án cuối kỳ môn **Toán cho Khoa học Máy tính (CS115) — UIT**.

## Giới thiệu

Dự án xây dựng và so sánh **Custom CNN** (học từ đầu) với **MobileNetV2** (học chuyển giao, tinh chỉnh) cho bài toán phân loại **12 lớp** (6 loại nông sản: táo, chuối, cam, khổ qua, cà chua, ớt chuông × 2 trạng thái: `fresh`, `stale`).

Quá trình chia dữ liệu kiểm soát rò rỉ theo nhóm nguồn (gom **14.682 ảnh** thành **1.151 nhóm nguồn** bằng `StratifiedGroupKFold`) trước khi huấn luyện và đánh giá.

### Kết quả chính

| Mô hình | Epoch giữ lại | Macro F1 (Val) | Accuracy (Test) | Macro F1 (Test) |
| :--- | ---: | ---: | ---: | ---: |
| Custom CNN học từ đầu | 20 | 0,8282 | 78,38% | 0,6501 |
| MobileNetV2 tinh chỉnh | 9 | 0,9704 | 90,64% | 0,8747 |

## Thành phần trong repository

* `fruit_fresh_stale_cnn(report_file).ipynb`: Notebook báo cáo đầy đủ kèm mã nguồn và kết quả thực nghiệm đã lưu.
* `requirements.txt`: Danh sách thư viện Python cần thiết.

## Hướng dẫn cài đặt và chạy lại

### 1. Cài đặt thư viện

```bash
python -m pip install -r requirements.txt
```

> Đã kiểm thử trên Windows 11, Python 3.14.7, PyTorch 2.11.0 (CUDA 12.8). Máy không có GPU NVIDIA vẫn chạy được trên CPU.

### 2. Tải dữ liệu

Do bộ dữ liệu có dung lượng lớn (~1,46 GB, hơn 14.600 ảnh) nên không đưa trực tiếp lên GitHub.

1. Tải bộ dữ liệu từ Kaggle: [Fresh and Stale Images of Fruits and Vegetables](https://www.kaggle.com/datasets/raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables)
2. Giải nén vào thư mục `data/` đặt cùng cấp với file `.ipynb`, sao cho bên trong `data/` chứa 12 thư mục lớp:
   * `fresh_apple`, `fresh_banana`, `fresh_bitter_gourd`, `fresh_capsicum`, `fresh_orange`, `fresh_tomato`
   * `stale_apple`, `stale_banana`, `stale_bitter_gourd`, `stale_capsicum`, `stale_orange`, `stale_tomato`

### 3. Mở notebook

```bash
jupyter notebook "fruit_fresh_stale_cnn(report_file).ipynb"
```

* Để xem báo cáo và biểu đồ có sẵn: mở trực tiếp file `.ipynb` (hoặc xem qua [nbviewer](https://nbviewer.org/) nếu GitHub tải chậm).
* Để chạy lại toàn bộ thực nghiệm: chuẩn bị thư mục `data/` như bước 2 và chạy tuần tự từ Phần 1.
