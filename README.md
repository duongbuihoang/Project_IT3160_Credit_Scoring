# Credit Scoring — Hệ thống Đánh giá Rủi ro Tín dụng (IT3160)

Ứng dụng Web & REST API dự đoán xác suất vỡ nợ / trễ hạn nghiêm trọng (`≥ 90` ngày trong 2 năm — `SeriousDlqin2yrs`) trên bộ dữ liệu *Give Me Some Credit* (`150.000` hồ sơ). Hệ thống đối chứng **9 mô hình**: nhóm **Baseline** (`Logistic Regression`, `Decision Tree`, `Random Forest`), nhóm **GBDT hiện đại & Ensemble** (`XGBoost`, `LightGBM`, `CatBoost`, `Stacking Ensemble`), mô hình đề xuất **`CreditHybridNet`** và mô hình nền tảng SOTA 2026 **`TabICLv2`** (chạy đối chứng trên Google Colab T4 GPU), kèm khoảng tin cậy 95% (`2.000` lần Paired Bootstrap), thí nghiệm Ablation, giải thích `SHAP` và quy trình thẩm định thủ công `REVIEW`.

---

## Tính năng chính
- **Chấm điểm đa mô hình**: Lựa chọn trực tiếp giữa **8 mô hình ML chạy CPU** ngay trên giao diện Web, áp dụng hiệu chỉnh xác suất `Isotonic Regression` và phân luồng 3 quyết định (`APPROVE` / `REVIEW` / `REJECT`).
- **Giải thích minh bạch (XAI)**: Hiển thị top-3 yếu tố làm tăng rủi ro bằng tiếng Việt (`TreeSHAP` chính xác cho cây đơn lẻ; xấp xỉ qua thành phần `XGBoost` cho Ensemble; đóng góp tuyến tính `w_j·z_j` so với mốc chuẩn hóa `z = 0` cho `Logistic Regression`).
- **Quy trình thẩm định `REVIEW` (Human-in-the-loop)**: Tự động chuyển hồ sơ vùng xám (`t_approve ≤ PD < t_reject`) vào hàng chờ `PENDING_REVIEW` để cán bộ tín dụng nhập tên, ghi chú và chốt duyệt/từ chối thủ công.
- **Lưu trữ kiểm toán SQLite**: Tự động ghi nhận lịch sử chấm điểm và kết quả thẩm định vào `outputs/history.db` (không cần cài đặt MySQL/PostgreSQL rời).
- **Bảng đối chứng khoa học (9 mô hình)**: Hiển thị `ROC-AUC`, `PR-AUC` kèm khoảng tin cậy 95% (`2.000` lần bootstrap), kết quả đối chứng thực nghiệm `TabICLv2 (SOTA 2026)` trên Colab T4 GPU (`outputs/tabicl_colab_result.json`), bảng Ablation của `CreditHybridNet` và các ghi chú phương pháp luận.

---

## Kiến trúc thư mục dự án

```text
Project_IT3160_Credit_Scoring/
├── app/                              # Package Backend FastAPI & ML Core (kiến trúc phân tầng)
│   ├── api/
│   │   └── routes.py                 # Các REST API endpoints (/predict, /reviews, /history, ...)
│   ├── ml/
│   │   ├── preprocessing.py          # CleanTransformer, DomainFeatureTransformer, CreditHybridNet
│   │   ├── explainer.py              # Engine giải thích SHAP & hiển thị giá trị gốc
│   │   └── service.py                # Quản lý model bundle, hiệu chỉnh PD & phân luồng 3 vùng
│   ├── config.py                     # Cấu hình tập trung & biến môi trường
│   ├── database.py                   # Tầng truy xuất SQLite (lịch sử & hàng chờ REVIEW)
│   ├── schemas.py                    # Pydantic Request/Response validation models
│   └── main.py                       # Khởi tạo FastAPI application & lifespan
├── scripts/
│   ├── train.py                      # Huấn luyện 8 mô hình, Ablation & Paired Bootstrap (B=2000)
│   └── colab_tabicl_benchmark.py     # Script chạy đối chứng TabICLv2 (SOTA 2026) trên Colab GPU
├── static/
│   └── index.html                    # Giao diện Web UI tiếng Việt
├── data/
│   └── cs-training.csv.zip           # Bộ dữ liệu gốc Give Me Some Credit (150.000 hồ sơ)
├── notebooks/
│   ├── credit_scoring_prjAI.ipynb    # Notebook EDA, huấn luyện, calibration & biểu đồ SHAP
│   └── tabiclv2_colab_benchmark.ipynb # Notebook chạy đối chứng TabICLv2 (SOTA 2026) trên Colab T4 GPU
├── outputs/                          # Model bundle (.pkl), kết quả JSON, biểu đồ PNG & SQLite DB
├── docs/                             # Báo cáo đồ án (.md, .docx, .pdf) & Slide bảo vệ (.pptx, .pdf)
├── tests/
│   └── test_api.py                   # Bộ kiểm thử tự động (Unit & Integration Tests)
├── main.py                           # Entrypoint chạy nhanh (`uvicorn main:app --reload`)
├── Dockerfile                        # Đóng gói Docker image Production
├── docker-compose.yml                # Cấu hình khởi chạy Docker Compose 1 lệnh
└── requirements.txt                  # Danh sách thư viện ghim cứng phiên bản (==)
```

---

## Tài liệu Báo cáo & Slide Thuyết trình
- **Báo cáo chi tiết**:
  - [docs/Bao_Cao_Do_An_Credit_Scoring.md](docs/Bao_Cao_Do_An_Credit_Scoring.md) 
  - [docs/Bao_Cao_Do_An_Credit_Scoring.docx](docs/Bao_Cao_Do_An_Credit_Scoring.docx) 
  - [docs/Bao_Cao_Do_An_Credit_Scoring.pdf](docs/Bao_Cao_Do_An_Credit_Scoring.pdf)
- **Slide bảo vệ đồ án (14 trang 16:9 — chuẩn template HUST)**:
  - [docs/Slide_Thuyet_Trinh_Credit_Scoring.pptx](docs/Slide_Thuyet_Trinh_Credit_Scoring.pptx) 
  - [docs/Slide_Thuyet_Trinh_Credit_Scoring.pdf](docs/Slide_Thuyet_Trinh_Credit_Scoring.pdf)

---

## Hướng dẫn khởi chạy

### Cách 1: Chạy bằng Docker Compose *(khuyên dùng — gọn nhất)*
```powershell
docker compose up -d --build
```
*(Hoặc dùng Docker CLI thuần)*:
```powershell
docker build -t credit-scoring-web .
docker run -d -p 8000:8000 --restart unless-stopped -v ${PWD}/outputs:/app/outputs --name credit-app credit-scoring-web
```
- Giao diện Web: **`http://127.0.0.1:8000/`**
- Tài liệu Swagger REST API: **`http://127.0.0.1:8000/docs`**

### Cách 2: Chạy trực tiếp bằng Python trên máy
```powershell
pip install -r requirements.txt
python -m uvicorn main:app --reload
```

### Chạy kiểm thử tự động & Huấn luyện lại mô hình
```powershell
# Kiểm thử tự động toàn bộ 8 mô hình, SHAP, SQLite & quy trình REVIEW
python -m unittest discover -s tests -v

# (Tùy chọn) Huấn luyện lại từ đầu từ data/cs-training.csv.zip
python scripts/train.py
```
