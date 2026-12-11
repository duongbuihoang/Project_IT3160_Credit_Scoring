# Credit Scoring — Đánh giá rủi ro tín dụng (IT3160)

Ứng dụng Web & REST API chấm điểm tín dụng (dự đoán xác suất vỡ nợ — PD) trên bộ dữ liệu *Give Me Some Credit*, đối chứng các mô hình Baseline truyền thống với nhóm SOTA 2026 (`LightGBM`, `CatBoost`, `Stacking Ensemble`) và mô hình đề xuất **`CreditHybridNet`**.

## Tính năng chính
- **Chấm điểm đa mô hình**: Cho phép chọn giữa `Stacking Ensemble`, `CreditHybridNet`, `CatBoost`, `LightGBM`, `XGBoost`, `Random Forest`, `Decision Tree`, `Logistic Regression`.
- **Giải thích minh bạch (XAI)**: TreeSHAP hiển thị top 3 yếu tố làm tăng rủi ro bằng tiếng Việt.
- **Quy trình thẩm định `REVIEW` (Human-in-the-loop)**: Tự động đưa hồ sơ vùng xám vào hàng chờ để cán bộ tín dụng xác nhận duyệt/từ chối thủ công.
- **Lưu lịch sử bằng SQLite**: Tự động lưu vào `outputs/history.db` (không cần cài MySQL/PostgreSQL).
- **Bảng đối chứng Benchmark 2026 vs Baseline**: Hiển thị trực tiếp trên giao diện Web.

## Cấu trúc dự án
- `credit_scoring_prjAI.ipynb`: Notebook huấn luyện, EDA, calibration, tối ưu chi phí và biểu đồ SHAP.
- `preprocessing.py`: Module tiền xử lý (`prepare`, `CleanTransformer`, `DomainFeatureTransformer`, `UncertaintyHybridEstimator`).
- `train.py`: Script huấn luyện cả 8 mô hình, xuất `outputs/credit_model.pkl`, `outputs/summary.json`, `outputs/model_comparison.json`.
- `main.py`: FastAPI backend (`/`, `/health`, `/predict`, `/reviews`, `/history`, `/comparison`, `/summary`).
- `static/index.html`: Giao diện Web chấm điểm, hàng chờ `REVIEW`, lịch sử SQLite và bảng so sánh mô hình.
- `Dockerfile` & `.dockerignore`: Đóng gói container chạy độc lập.

## Cách chạy nhanh

### Cách 1: Chạy bằng Docker (khuyên dùng)
```powershell
docker build -t credit-scoring-web .
docker run -d -p 8000:8000 --restart unless-stopped -v ${PWD}/outputs:/app/outputs --name credit-app credit-scoring-web
```
Mở trình duyệt tại **`http://127.0.0.1:8000/`** (Swagger API tại `http://127.0.0.1:8000/docs`).

### Cách 2: Chạy trực tiếp bằng Python
```powershell
pip install -r requirements.txt
python -m uvicorn main:app --reload
```
*(Nếu muốn huấn luyện lại toàn bộ 8 mô hình từ `cs-training.csv.zip`, chạy `python train.py`.)*
