# Credit Scoring API

Dự án chấm điểm tín dụng (dự đoán xác suất vỡ nợ — PD) sử dụng bộ dữ liệu *Give Me Some Credit*, đóng gói thành REST API bằng FastAPI.

## Cấu trúc thư mục

- `credit_scoring_prjAI.ipynb`: Notebook huấn luyện, đánh giá, calibration, chọn ngưỡng theo chi phí và giải thích SHAP.
- `preprocessing.py`: Logic tiền xử lý dùng chung (`prepare`, `CleanTransformer`, `API_TO_COL`, `LABELS_VI`).
- `main.py`: FastAPI server cung cấp giao diện web tại `/` và các API `/health`, `/summary`, `/predict`.
- `static/index.html`: Giao diện web đơn giản để nhập thông tin khách hàng, chấm điểm tín dụng và xem giải thích SHAP.
- `requirements.txt`: Danh sách thư viện cần thiết.
- `Dockerfile`: Cấu hình đóng gói container để deploy.
- `outputs/credit_model.pkl`: File model đã xuất từ Colab (cần tải từ Colab đặt vào thư mục `outputs/`).

## Chạy API ở máy local

1. Tải `credit_model.pkl` (và `summary.json` nếu muốn dùng endpoint `/summary`) từ Colab về `d:\Prj_AI\outputs\`.
2. Cài thư viện:
   ```bash
   pip install -r requirements.txt
   ```
3. Khởi động server:
   ```bash
   uvicorn main:app --reload
   ```
4. Mở trình duyệt vào `http://127.0.0.1:8000/` để dùng giao diện Web, hoặc `http://127.0.0.1:8000/docs` để test API trên Swagger UI.

## Ví dụ request `POST /predict`

```json
{
  "age": 45,
  "monthlyIncome": 8500,
  "debtRatio": 0.35,
  "revolvingUtilization": 0.72,
  "numberOfDependents": 2,
  "numberOfOpenCreditLines": 9,
  "numberRealEstateLoans": 1,
  "times30to59DaysLate": 1,
  "times60to89DaysLate": 0,
  "times90DaysLate": 0
}
```

## Đóng gói bằng Docker

```bash
docker build -t credit-scoring-api .
docker run -p 8000:8000 credit-scoring-api
```
