# Credit Scoring — Đánh giá rủi ro tín dụng (IT3160)

Ứng dụng Web & REST API dự đoán xác suất vỡ nợ / trễ hạn nghiêm trọng (≥ 90 ngày trong 2 năm — `SeriousDlqin2yrs`) trên bộ dữ liệu *Give Me Some Credit* (150.000 hồ sơ), đối chứng nhóm **Baseline** (`Logistic Regression`, `Decision Tree`, `Random Forest`) với nhóm **GBDT hiện đại & Ensemble** (`XGBoost`, `LightGBM`, `CatBoost`, `Stacking Ensemble`) và mô hình đề xuất **`CreditHybridNet`**, kèm khoảng tin cậy 95% (Bootstrap) và thí nghiệm Ablation.

## Tính năng chính
- **Chấm điểm đa mô hình**: Cho phép chọn trực tiếp giữa 8 mô hình trên giao diện Web.
- **Giải thích minh bạch (XAI)**: Hiển thị top 3 yếu tố làm tăng rủi ro bằng tiếng Việt (TreeSHAP chính xác cho mô hình cây đơn lẻ; xấp xỉ qua thành phần XGBoost cho Ensemble; đóng góp tuyến tính trên thang giá trị gốc cho Logistic Regression).
- **Quy trình thẩm định `REVIEW` (Human-in-the-loop)**: Tự động đưa hồ sơ vùng xám (`t_approve <= PD < t_reject`) vào hàng chờ để cán bộ tín dụng xác nhận duyệt/từ chối thủ công kèm ghi chú.
- **Lưu lịch sử bằng SQLite**: Tự động lưu vào `outputs/history.db` (không cần cài MySQL/PostgreSQL).
- **Bảng đối chứng khoa học**: Hiển thị `ROC-AUC`, `PR-AUC` kèm khoảng tin cậy 95% (500 lần bootstrap), kết quả Ablation của `CreditHybridNet`, và các lưu ý phương pháp luận.

## Cấu trúc dự án
- `credit_scoring_prjAI.ipynb`: Notebook huấn luyện, EDA, calibration, tối ưu chi phí và biểu đồ SHAP.
- `preprocessing.py`: Module tiền xử lý (`prepare`, `CleanTransformer`, `DomainFeatureTransformer`, `UncertaintyHybridEstimator`).
- `train.py`: Huấn luyện 8 mô hình, chọn biến thể `CreditHybridNet` trên Validation (Ablation), tính Bootstrap 95% CI trên Test, xuất `outputs/credit_model.pkl`, `outputs/summary.json`, `outputs/model_comparison.json`.
- `main.py`: FastAPI backend (`/`, `/health`, `/predict`, `/reviews`, `/history`, `/comparison`, `/summary`).
- `static/index.html`: Giao diện Web chấm điểm, hàng chờ `REVIEW`, lịch sử SQLite và bảng đối chứng.
- `Dockerfile` & `.dockerignore`: Đóng gói container chạy độc lập.
- `[Bao_Cao_Do_An_Credit_Scoring.md](Bao_Cao_Do_An_Credit_Scoring.md)` & `Bao_Cao_Do_An_Credit_Scoring.docx`: Báo cáo đồ án đầy đủ (công thức toán học, định lý, kết quả Bootstrap 95% CI, Ablation và sơ đồ kiến trúc).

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
*(Nếu muốn huấn luyện lại toàn bộ mô hình và tính lại Bootstrap CI từ `cs-training.csv.zip`, chạy `python train.py`.)*
