## Chạy dự án khi có người clone về chạy lần đầu

Ứng dụng web dùng mô hình Multinomial Naive Bayes đã lưu sẵn trong repository; không cần huấn luyện lại để chạy thử. Cần cài Git và Python (khuyến nghị Python 3.10 trở lên).

### 1. Clone dự án

```bash
git clone https://github.com/ManhQuynhDev/AI_Detect_Spam-Scam_Message.git
cd AI_Detect_Spam-Scam_Message
```

### 2. Tạo môi trường Python và cài thư viện

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy scikit-learn joblib
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scikit-learn joblib
```

Nếu PowerShell không cho phép kích hoạt môi trường, có thể bỏ qua bước activate và chạy các lệnh Python bằng `.\.venv\Scripts\python.exe`.

### 3. Khởi động ứng dụng

```bash
python app.py
```

Mở [http://127.0.0.1:8080](http://127.0.0.1:8080) trên trình duyệt. Nhấn `Ctrl+C` trong terminal để dừng ứng dụng. Nếu cổng 8080 đang được sử dụng, đặt biến môi trường `PORT` thành một cổng khác trước khi chạy.

Các mô hình ngoài Multinomial Naive Bayes có thể cần thư viện riêng. Để dùng PhoBERT, cài các gói được khai báo trong `Phobert/requirements_phobert.txt` bằng `python -m pip install -r Phobert/requirements_phobert.txt`; cài đặt PyTorch phù hợp với CPU/GPU của máy. Mô hình PhoBERT cũng cần có sẵn trong thư mục output tương ứng.

## Cấu trúc dự án

```text
AI_Detect_Spam-Scam_Message/
├── app.py                              # Ứng dụng web/API phát hiện tin nhắn
├── main.py                             # Kiểm tra một số thư viện và môi trường
├── dataset/                            # Dữ liệu SMS đầu vào
├── output/                             # Dữ liệu đã xử lý và đặc trưng dùng trong pipeline
├── Multinomial_Naive_Bayes/            # MNB: dự đoán, huấn luyện, chuẩn hóa và model output
├── Linear_SVM/                         # Mô hình Linear SVM và output
├── Logistic_Regression/                # Mô hình Logistic Regression, kiểm thử và output
├── Random_Forest/                      # Mô hình Random Forest, kiểm thử và output
├── Multilayer_Perceptron/              # Mô hình MLP dựa trên TF-IDF và output
├── Convolutional_Neural_Network_1D/    # Mô hình CNN 1D và output
├── Long_Short_Term_Memory/             # Mô hình LSTM và output
├── Bidirectional_Long_Short_Term_Memory/ # Mô hình BiLSTM và output
├── Phobert/                            # Huấn luyện/dự đoán PhoBERT và dependencies riêng
├── Phobert_MLP/                        # PhoBERT kết hợp MLP
├── tests/                              # Kiểm thử và dữ liệu xác minh ứng dụng
├── build_*.py, combine_*.py            # Các bước xây dựng đặc trưng
├── split_dataset.py                    # Chia tập dữ liệu
├── scale_features.py                   # Chuẩn hóa đặc trưng số
├── validate_final_dataset.py           # Kiểm tra dataset sau xử lý
└── evaluate_model_comparison.py        # So sánh/đánh giá mô hình
```

Các thư mục `output/` bên trong từng mô hình thường chứa mô hình đã huấn luyện, cấu hình và kết quả đánh giá. Những tệp model cần thiết cho MNB được lưu trong repository để ứng dụng có thể chạy ngay sau khi cài các thư viện cơ bản.