# BÁO CÁO ĐỒ ÁN MÔN HỌC (IT3160)
## ĐỀ TÀI: XÂY DỰNG HỆ THỐNG CHẤM ĐIỂM TÍN DỤNG (CREDIT SCORING) DỰ ĐOÁN RỦI RO TÍN DỤNG BẰNG MACHINE LEARNING VÀ TRIỂN KHAI WEB/API

> **Giảng viên hướng dẫn**: Phạm Văn Hải  
> **Nhóm thực hiện**: Nhóm 15

| STT | Họ và tên | Mã số sinh viên |
|:---:|---|:---:|
| 1 | Lỗ Gia Quyết | 202416330 |
| 2 | Vũ Đức Hiếu | 202416489 |
| 3 | Hoàng Hải Việt | 202416646 |
| 4 | Bùi Hoàng Dương | 202416464 |
| 5 | Trần Tuấn Anh | 202416114 |

---

## 1. Giới thiệu bài toán và mục tiêu

### 1.1. Bối cảnh thực tế
Trong hoạt động cấp tín dụng cá nhân, quyết định phê duyệt khoản vay đòi hỏi sự cân bằng giữa hai loại sai lầm có chi phí bất đối xứng:
- **Bỏ sót rủi ro (False Negative — FN)**: Cho vay nhầm khách hàng sẽ rơi vào tình trạng quá hạn nghiêm trọng/vỡ nợ, gây thiệt hại lớn về vốn gốc.
- **Từ chối nhầm (False Positive — FP)**: Từ chối khách hàng có khả năng trả nợ tốt, gây mất chi phí cơ hội (lãi vay).

### 1.2. Mục tiêu đề tài
1. Xây dựng quy trình Machine Learning chặt chẽ, chống rò rỉ dữ liệu (*data leakage*) để ước lượng **xác suất quá hạn nghiêm trọng trong 2 năm tới** (*default proxy* dựa trên sự kiện 90+ DPD).
2. Hiệu chỉnh xác suất (*probability calibration*) bằng `IsotonicRegression` (kiểm chứng độc lập qua **Brier Score** và **Log-Loss**), chọn ngưỡng quyết định nhị phân $t_{\text{approve}}$ theo Lý thuyết Quyết định Bayes và thiết kế ngưỡng phân luồng vùng `REVIEW` ($t_{\text{reject}}$).
3. Đối chứng **9 mô hình** có kiểm định thống kê (Paired Percentile Bootstrap 95% CI, **2.000 lần** lấy mẫu lại) giữa nhóm **Baseline cổ điển**, nhóm **GBDT hiện đại & Ensemble**, kiến trúc đề xuất **`CreditHybridNet`** (kèm thí nghiệm Ablation từng đặc trưng trên tập Validation), và mô hình nền tảng SOTA 2026 **`TabICLv2`** (chạy đối chứng trên Google Colab T4 GPU).
4. Tích hợp giải thích mô hình (**SHAP**) và đóng gói thành hệ thống **Web + FastAPI + SQLite + Docker** hoàn chỉnh có quy trình *Human-in-the-loop* cho vùng `REVIEW`.

---

## 2. Dữ liệu, tiền xử lý và cơ sở toán học của các biến đổi

### 2.1. Mô tả bộ dữ liệu
Đề tài sử dụng bộ dữ liệu công khai **Give Me Some Credit** (Kaggle, 2011 — dữ liệu tín dụng tiêu dùng tại Mỹ) gồm **150.000 hồ sơ** với **10 đặc trưng đầu vào ban đầu** và nhãn mục tiêu `Y ∈ {0, 1}` (`SeriousDlqin2yrs`):
- **Định nghĩa chính xác của nhãn**: `Y = 1` biểu thị khách hàng phát sinh **quá hạn thanh toán từ 90 ngày trở lên** trong vòng 2 năm tiếp theo (`90+ DPD`). Đây là **một đại diện thực nghiệm cho rủi ro vỡ nợ (*default proxy*)**, không đồng nhất hoàn toàn với định nghĩa *default* đầy đủ của Basel (vốn bao gồm cả đánh giá chủ quan của ngân hàng về khả năng không trả được nợ và ngưỡng trọng yếu).
- **Mất cân bằng lớp**: Có **10.026** hồ sơ nhãn `Y = 1`, chiếm tỷ lệ `π = 6,684%` (`Y = 0` chiếm `93,316%`).
- **Giá trị thiếu**: `MonthlyIncome` thiếu **19,8%**, `NumberOfDependents` thiếu **2,6%**.
- **Nhiễu & ngoại lai**: Có **1** bản ghi `age = 0` (`< 18`); ba cột đếm số lần trễ hạn (`30-59`, `60-89`, `90+` ngày) chứa mã lỗi hệ thống `96` và `98`; `DebtRatio` (max `329.664`) và `RevolvingUtilizationOfUnsecuredLines` (max `50.708`) có đuôi phân phối lệch phải rất lớn.

### 2.2. Quy trình làm sạch hai lớp và công thức biến đổi chống Data Leakage

**1. Luật tất định (`prepare` trong `preprocessing.py`):**
- Khi huấn luyện trên tập gốc (`drop_bad_rows=True`, `mask_error_codes=True`): loại bỏ bản ghi `age < 18` (còn **149.999 dòng**) và chuyển các mã `≥ 90` ở 3 cột trễ hạn về `NaN`.
- Khi suy luận trực tuyến trên Web (`drop_bad_rows=False`, `mask_error_codes=False`): **giữ nguyên** số lần trễ hạn thực tế người dùng nhập (tránh lỗi logic biến hồ sơ trễ hạn `≥ 90` lần thành `0` lần).
- Sinh 2 biến chỉ báo thiếu dữ liệu: `MonthlyIncome_missing` và `Dependents_missing` (bằng `1` nếu giá trị gốc là `NaN`, ngược lại `0`).

**2. Chia tập phân tầng (`Stratified Split`):**
Chia **70% Train** (`104.999` dòng) / **15% Validation** (`22.500` dòng) / **15% Test** (`22.500` dòng) với `SEED = 42`, bảo toàn tỷ lệ nhãn dương ~`6,68%` trên cả 3 tập.

**3. Biến đổi học từ tập Train (`CleanTransformer` & `StandardScaler` — từ 10 biến đầu vào thành 13 đặc trưng):**

- **Điền khuyết bằng trung vị mẫu** (học duy nhất trên tập Train, hoặc trong từng fold huấn luyện của OOF):

$$
m_j = \text{Median}\big(\lbrace x_{ij} : i \in \mathcal{D}_{\text{train}},\, x_{ij} \neq \text{NaN}\rbrace\big), \qquad \tilde{x}_{ij} = \begin{cases} m_j & \text{nếu } x_{ij} = \text{NaN}, \cr x_{ij} & \text{ngược lại.} \end{cases}
$$

- **Cắt trần ngoại lai theo phân vị thực nghiệm `q = 0.99`** (*Winsorization* trên các cột `CAP_COLS`):

$$
u_j = Q_{0.99}(X_{\text{train}, j}) = \inf\lbrace v \in \mathbb{R} : \hat{F}_{\text{train}, j}(v) \ge 0.99\rbrace, \qquad x'_{ij} = \min(\tilde{x}_{ij},\, u_j)
$$

- **Tổng số lần trễ hạn** (với `L_30`, `L_60`, `L_90` là số lần trễ hạn 30–59, 60–89 và ≥ 90 ngày sau làm sạch; sau bước này tập dữ liệu có **13 đặc trưng**):

$$
\text{TotalPastDue}_i = L_{30,i} + L_{60,i} + L_{90,i}
$$

- **Chuẩn hóa Z-score (`StandardScaler`)** áp dụng cho *Logistic Regression*:

$$
z_{ij} = \frac{x'_{ij} - \mu_j}{\sigma_j}, \qquad \mu_j = \frac{1}{|\mathcal{D}_{\text{train}}|}\sum_{i \in \mathcal{D}_{\text{train}}} x'_{ij}, \qquad \sigma_j = \sqrt{\frac{1}{|\mathcal{D}_{\text{train}}|}\sum_{i \in \mathcal{D}_{\text{train}}} (x'_{ij} - \mu_j)^2}
$$

- **Tăng cường mẫu thiểu số SMOTE** (chỉ trong notebook, đặt bên trong `ImbPipeline`): với mỗi điểm lớp thiểu số $x_i$ và một láng giềng ngẫu nhiên $x_{nn}$ cùng lớp:

$$
x_{\text{new}} = x_i + \lambda (x_{nn} - x_i), \qquad \lambda \sim \mathcal{U}(0, 1)
$$

**4. Ba đặc trưng tài chính bổ sung cho `CreditHybridNet` (`DomainFeatureTransformer` — nâng tổng số từ 13 lên 16 đặc trưng):**

$$
\text{WeightedPastDue}_i = 1\cdot L_{30,i} + 3\cdot L_{60,i} + 6\cdot L_{90,i}
$$

$$
\text{DisposableIncomePerPerson}_i = \frac{\max(\text{Income}_i, 0) \cdot \text{clip}\big(1 - \min(\text{DebtRatio}_i, 1.5),\, 0,\, 1\big)}{\max(\text{Dependents}_i, 0) + 1}
$$

$$
\text{UtilizationPerLine}_i = \frac{\max(\text{RevolvingUtil}_i, 0)}{\max(\text{OpenLines}_i, 0) + 1}
$$

---

## 3. Cơ sở toán học các mô hình và Kiến trúc `CreditHybridNet`

### 3.1. Nhóm Baseline cổ điển

**1. Logistic Regression (với chuẩn hóa Z-score và điều chuẩn L2):**

Mô hình giả định log-odds là hàm tuyến tính của đặc trưng chuẩn hóa $z_i$, đi qua hàm **Sigmoid**:

$$
\hat{p}_i = \mathbb{P}(Y=1 \mid z_i) = \sigma(w^\top z_i + b) = \frac{1}{1 + e^{-(w^\top z_i + b)}}
$$

Trong `train.py`, `LogisticRegression(max_iter=1000)` sử dụng **Binary Cross-Entropy không trọng số** kèm điều chuẩn L2 (`C = 1.0`):

$$
\mathcal{L}(w, b) = -\sum_{i=1}^{N} \big[y_i \ln \hat{p}_i + (1 - y_i)\ln(1 - \hat{p}_i)\big] + \frac{1}{2C}\lVert w\rVert_2^2
$$

*(Lưu ý: Biến thể có trọng số lớp cân bằng `class_weight="balanced"` cũng được đối chứng riêng trong notebook `credit_scoring_prjAI.ipynb`.)*

**2. Decision Tree (CART) & Random Forest:**

- **Tạp chất Gini** tại nút $m$ (với tỷ lệ lớp dương $p_{m1}$) và độ giảm tạp chất khi tách thành $m_L, m_R$:

$$
G(m) = 1 - \sum_{k \in \lbrace 0,1\rbrace} p_{mk}^2 = 2\,p_{m1}(1 - p_{m1}), \qquad \Delta G = G(m) - \frac{N_L}{N_m}G(m_L) - \frac{N_R}{N_m}G(m_R)
$$

- **Mệnh đề 3.1 (Giảm phương sai của Random Forest — Breiman, 2001)**:
  Giả sử tập hợp gồm $B$ cây quyết định có phân phối đồng nhất, cùng phương sai $\sigma^2$ và hệ số tương quan đôi một $\rho \ge 0$. Khi đó phương sai của dự đoán trung bình thỏa mãn:

$$
\text{Var}\left(\frac{1}{B}\sum_{b=1}^{B} T_b(x)\right) = \rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2
$$

*Ý nghĩa*: Khi tăng số lượng cây $B$, số hạng thứ hai tiến về $0$, trong khi chọn ngẫu nhiên tập con đặc trưng tại mỗi nút giúp giảm tương quan $\rho$, từ đó giảm phương sai tổng thể mà không làm tăng mạnh độ chệch (*bias*).

### 3.2. Nhóm GBDT hiện đại (XGBoost, LightGBM, CatBoost)

Các thuật toán Gradient Boosted Decision Trees xây dựng mô hình cộng tính gồm $T$ cây trên không gian log-odds với tốc độ học $\eta \in (0, 1]$:

$$
\hat{y}_i^{(T)} = \sum_{t=1}^{T} \eta\, f_t(x_i), \qquad \hat{p}_i^{(T)} = \sigma\big(\hat{y}_i^{(T)}\big)
$$

- **Định lý 3.2 (Xấp xỉ Taylor bậc hai và Nghiệm đóng của GBDT — Chen & Guestrin, 2016)**:
  Tại bước $t$, hàm mục tiêu với hàm mất mát khả vi bậc hai và điều chuẩn cấu trúc cây $\Omega(f_t) = \gamma J + \frac{1}{2}\lambda \sum_{j=1}^{J} w_j^2$ ($J$ là số lá, $w_j$ là trọng số lá $j$) được xấp xỉ bởi khai triển Taylor bậc hai:

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{N}\left[g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i)\right] + \gamma J + \frac{1}{2}\lambda \sum_{j=1}^{J} w_j^2
$$

Với Log-Loss, đạo hàm bậc nhất và bậc hai có dạng giải tích:

$$
g_i = \frac{\partial l(y_i, \hat{y}_i^{(t-1)})}{\partial \hat{y}_i^{(t-1)}} = \hat{p}_i^{(t-1)} - y_i, \qquad h_i = \frac{\partial^2 l(y_i, \hat{y}_i^{(t-1)})}{\partial (\hat{y}_i^{(t-1)})^2} = \hat{p}_i^{(t-1)}\big(1 - \hat{p}_i^{(t-1)}\big)
$$

Đặt tổng đạo hàm trên tập mẫu thuộc lá $j$ là $G_j$ (tổng các $g_i$) và $H_j$ (tổng các $h_i$). Vì $H_j + \lambda > 0$, lấy đạo hàm theo $w_j$ và cho bằng $0$ cho nghiệm tối ưu đóng duy nhất và công thức **Split Gain**:

$$
w_j^{\ast} = -\frac{G_j}{H_j + \lambda}, \qquad \mathcal{L}_{\text{split}} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma
$$

- **Khác biệt kiến trúc giữa 3 mô hình GBDT hiện đại** (`XGBoost` trong `train.py` và notebook hiện dùng bộ siêu tham số đặt cố định `n_estimators=600, learning_rate=0.02, max_depth=5, min_child_weight=5, subsample=0.8, colsample_bytree=0.6`, chưa chạy dò tham số tự động ở lượt chạy hiện tại với `TUNE_XGB = False`):
  - **XGBoost**: tăng trưởng cây theo chiều sâu (*depth-wise*) trên histogram xấp xỉ (`tree_method="hist"`).
  - **LightGBM**: tăng trưởng theo lá có độ lợi lớn nhất (*leaf-wise*, giới hạn `num_leaves=31`), tốc độ huấn luyện nhanh nhất.
  - **CatBoost**: xây cây đối xứng (*Oblivious / Symmetric Trees*), toàn bộ nút cùng tầng dùng chung một điều kiện chia, tạo đúng $2^D$ lá (`D = 6`), giúp hạn chế quá khớp (*overfitting*).

> [!NOTE]
> Trong khảo sát gần đây *Tabular Foundation Models for Credit Risk Prediction: A Dedicated Review and Empirical Comparison* (preprint: *Foundation Models for Credit Risk Prediction: A Game Changer?*, Baesens et al., `arXiv:2605.18147`, 2026), các mô hình nền tảng bảng thế hệ mới như `TabPFN-3` và `TabICLv2` (Qu et al., `arXiv:2602.11139`, 2026) có thể xử lý tới quy mô ~1 triệu dòng trên GPU (bao gồm bộ *Give Me Some Credit*). Đồ án này **đã chạy thực nghiệm đối chứng trực tiếp `TabICLv2`** qua `scripts/colab_tabicl_benchmark.py` trên Google Colab T4 GPU với đầy đủ `104.999` dòng Train (`n_estimators=8`, cùng `SEED=42` và `CleanTransformer`), kết quả chi tiết tại Bảng 5.3; trong khi hệ thống Web Production ưu tiên đóng gói 8 mô hình GBDT/Ensemble chạy thời gian thực trên CPU phổ thông.

### 3.3. Kiến trúc đề xuất `CreditHybridNet` và Động cơ của Logistic Stacking trong không gian Log-Odds

`CreditHybridNet` **là một mô hình ensemble gồm 3 thuật toán GBDT kết hợp Logistic Stacking** (không phải mạng nơ-ron/Neural Network), xử lý trên **16 đặc trưng** (13 đặc trưng từ `CleanTransformer` cộng 3 đặc trưng tài chính từ `DomainFeatureTransformer`):
- **Tầng 1 (Out-of-Fold cô lập tiền xử lý theo từng fold)**: Chia tập Train theo 3-fold `StratifiedKFold`. Trong mỗi fold, `CleanTransformer` và `DomainFeatureTransformer` được fit **chỉ trên 2/3 dữ liệu train nội bộ của fold đó** rồi biến đổi phần 1/3 còn lại trước khi lấy dự đoán OOF từ `XGBoost`, `LightGBM`, `CatBoost` — đảm bảo quy trình OOF hoàn toàn độc lập về mặt tiền xử lý.
- **Tầng 2 (Logistic Stacking trong không gian Log-Odds kèm chỉ báo bất đồng dự đoán)**: Cắt biên xác suất vào đoạn `[10^-5, 1 - 10^-5]`, chuyển sang **log-odds** và tính độ lệch chuẩn giữa 3 mô hình (*model disagreement*, không phải ước lượng *uncertainty* theo nghĩa Bayes):

$$
\ell_{i,m} = \text{logit}(\tilde{p}_{i,m}) = \ln\frac{\tilde{p}_{i,m}}{1 - \tilde{p}_{i,m}}, \qquad \bar{\ell}_i = \frac{1}{3}\sum_{m=1}^{3} \ell_{i,m}, \qquad s_i = \sqrt{\frac{1}{3}\sum_{m=1}^{3}(\ell_{i,m} - \bar{\ell}_i)^2}
$$

Xác suất tổng hợp cuối cùng của `CreditHybridNet` được học phân biệt bởi *Logistic Regression* (`C = 1.0`) từ nhãn OOF:

$$
\hat{p}_i^{\text{hybrid}} = \sigma\left(\beta_0 + \sum_{m=1}^{3} \beta_m \ell_{i,m} + \beta_4 s_i\right)
$$

- **Mệnh đề 3.3 (Động cơ toán học của Logistic Stacking trong không gian Log-Odds)**:
  Xét phép kết hợp nhân xác suất chuẩn hóa đầy đủ cho cả hai lớp (**Log-Linear Opinion Pool**):

$$
\hat{p}(x) = \frac{\prod_{m=1}^{M} \tilde{p}_m(x)^{\beta_m}}{\prod_{m=1}^{M} \tilde{p}_m(x)^{\beta_m} + \prod_{m=1}^{M} \big(1 - \tilde{p}_m(x)\big)^{\beta_m}} \quad \Longleftrightarrow \quad \text{logit}\big(\hat{p}(x)\big) = \sum_{m=1}^{M} \beta_m\,\text{logit}\big(\tilde{p}_m(x)\big)
$$

  Trong `CreditHybridNet`, ta lấy biểu diễn log-odds làm động cơ thiết kế đặc trưng tầng 2, sau đó bổ sung hệ số chặn $\beta_0$, chỉ báo bất đồng mô hình $s_i$ và ước lượng toàn bộ $\beta$ một cách phân biệt (*discriminative*) bằng Logistic Regression trên dữ liệu OOF (vì vậy đây là một mô hình **Logistic Stacking có biến bất đồng**, không phải hệ quả suy diễn trực tiếp từ Định lý Bayes). Biểu diễn `logit` là lựa chọn thiết kế nhằm tránh nén phi tuyến ở vùng đuôi xác suất nhỏ. Kiểm tra đối chứng trực tiếp trên cùng dự đoán OOF của tập dữ liệu này cho thấy 3 cách gộp — trên xác suất `[0, 1]`, chỉ trên `log-odds`, và trên `log-odds` kèm `s_i` — cho kết quả xếp hạng trên tập Test gần như trùng nhau (`ROC-AUC` lần lượt `0,8660 / 0,8662 / 0,8661`; `PR-AUC` lần lượt `0,4014 / 0,4019 / 0,4019`). Khác biệt quan sát được chỉ là xác suất thô trước hiệu chỉnh chuẩn hơn (`Brier thô` giảm từ `0,05070` xuống `0,04898`), phần mà bước `IsotonicRegression` sau đó vốn cũng hiệu chỉnh. Vì vậy, chưa có bằng chứng thực nghiệm cho thấy `log-odds` hay chỉ báo bất đồng $s_i$ cải thiện khả năng xếp hạng.

---

## 4. Hiệu chỉnh xác suất, Định lý Ngưỡng chi phí & Lý thuyết SHAP

### 4.1. Hiệu chỉnh xác suất bằng Isotonic Regression và Kiểm chứng độc lập
Một mô hình phân loại được gọi là **hiệu chỉnh chuẩn** (*well-calibrated*) nếu với mọi `p ∈ [0, 1]`:

$$
\mathbb{P}(Y = 1 \mid \hat{P} = p) = p
$$

Ta học ánh xạ đơn điệu không giảm $\hat{p} = g(s)$ trên tập Validation (đã sắp theo thứ tự tăng dần điểm thô) bằng bài toán **Isotonic Regression** (giải bởi thuật toán *Pool Adjacent Violators Algorithm — PAVA*):

$$
\min_{\hat{p}_{(1)}, \dots, \hat{p}_{(N_{\text{val}})}} \sum_{i=1}^{N_{\text{val}}} \big(y_{(i)} - \hat{p}_{(i)}\big)^2 \qquad \text{sao cho} \quad 0 \le \hat{p}_{(1)} \le \hat{p}_{(2)} \le \dots \le \hat{p}_{(N_{\text{val}})} \le 1
$$

- **Mệnh đề 4.1 (Tính đơn điệu của Isotonic Regression & ảnh hưởng lên thước đo xếp hạng)**: Vì hàm $g(\cdot)$ đơn điệu không giảm nhưng có dạng bậc thang nên tạo ra nhiều giá trị xác suất trùng nhau (*ties*). Do đó, khi đánh giá trực tiếp trên xác suất sau hiệu chỉnh, `ROC-AUC` và `KS` chỉ giảm rất nhẹ (khoảng `0,001–0,002`), nhưng `PR-AUC` giảm rõ hơn do các đoạn bậc thang làm mất độ phân giải xếp hạng cục bộ. Vì vậy, **toàn bộ thước đo xếp hạng (`ROC-AUC`, `PR-AUC`, `KS`, `Recall@20%`) trong Bảng 5.3 được tính trên điểm thô trước hiệu chỉnh (`p_test_raw`), còn `Brier Score`, `Log-Loss` và `Chi phí` được đánh giá trên xác suất sau hiệu chỉnh (`p_test`)**.
- **Kiểm chứng Calibration độc lập trên tập Test (Brier Score & Log-Loss)**:
  Để đánh giá chất lượng hiệu chỉnh, không dựa vào sự gần nhau của ngưỡng tối ưu mà đo trực tiếp **Brier Score** và **Log-Loss** trên tập Test (xem Bảng 5.3). Hiệu chỉnh bằng `IsotonicRegression` cải thiện mạnh các mô hình bị lệch xác suất thô như `Decision Tree` (`Brier: 0,14665 → 0,05005`, `LogLoss: 0,45731 → 0,18259`), `Random Forest` (`Brier: 0,10328 → 0,04955`, `LogLoss: 0,33847 → 0,18090`), và `Stacking Ensemble` (`Brier: 0,05067 → 0,04903`, `LogLoss: 0,18834 → 0,17727`), trong khi các GBDT đơn lẻ và `CreditHybridNet` vốn đã khá chuẩn xác ngay từ đầu (`Brier ≈ 0,0490`).

### 4.2. Định lý Ngưỡng quyết định tối ưu Bayes cho bài toán 2 quyết định (Elkan, 2001)

- **Định lý 4.2**: Cho bài toán quyết định nhị phân gồm **2 lựa chọn** (*Duyệt* hoặc *Từ chối*) với chi phí sai lầm `C_FN > 0` và `C_FP > 0` (chi phí dự đoán đúng bằng `0`). Nếu xác suất hậu nghiệm đã hiệu chỉnh chuẩn, quy tắc cực tiểu hóa kỳ vọng tổn thất chọn **Từ chối** khi và chỉ khi:

$$
\hat{p}(x) \ge t^{\ast} = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}
$$

- **Chứng minh**: Với hồ sơ $x$ có xác suất rủi ro $\hat{p} = \hat{p}(x)$, kỳ vọng chi phí nếu **Duyệt** là $\hat{p}\,C_{\text{FN}}$, nếu **Từ chối** là $(1 - \hat{p})\,C_{\text{FP}}$. Chọn Từ chối khi và chỉ khi:

$$
(1 - \hat{p})\,C_{\text{FP}} \le \hat{p}\,C_{\text{FN}} \iff C_{\text{FP}} \le \hat{p}\,(C_{\text{FP}} + C_{\text{FN}}) \iff \hat{p} \ge \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} \qquad \square
$$

- **Phân biệt rõ ngưỡng nhị phân và ngưỡng vùng `REVIEW`**:
  Với `C_FN = 100` và `C_FP = 5`, ngưỡng lý thuyết cho bài toán 2 quyết định là:

$$
t_{\text{theory}}^{\ast} = \frac{5}{5 + 100} = \frac{1}{21} \approx 0.0476
$$

  Trong thực nghiệm trên tập Validation, ta tối thiểu hóa hàm chi phí nhị phân:

$$
\text{TotalCost}(t) = C_{\text{FN}} \sum_{i \in \mathcal{D}_{\text{val}}} \mathbb{I}(\hat{p}_i < t \land y_i = 1) + C_{\text{FP}} \sum_{i \in \mathcal{D}_{\text{val}}} \mathbb{I}(\hat{p}_i \ge t \land y_i = 0)
$$

  Nghiệm thực nghiệm thu được cho mô hình mặc định (`Stacking Ensemble`) là **`t_approve = 0,0473` (4,73%)** *(trên toàn bộ 9 mô hình, `t_approve` thực nghiệm dao động trong khoảng `0,0299–0,0473`, bao gồm `TabICLv2` tại `0,0423`, tức quanh `0,03–0,05`, gần giá trị lý thuyết `1/21 ≈ 0,0476`)*. Trong khi đó, ngưỡng trên của vùng thẩm định thủ công:

$$
t_{\text{reject}} = \min(3\,t_{\text{approve}},\, 0.99) = 0.1419
$$

  là **quy tắc heuristic thiết kế phân luồng** (không suy ra từ Định lý Bayes 4.2). Hàm chi phí trong `train.py` vẫn tính trên quyết định nhị phân tại `t_approve` (coi mọi hồ sơ có `PD ≥ t_approve`, kể cả vùng `REVIEW`, như bị từ chối). Để chứng minh chính sách 3 vùng tối ưu Bayes thực thụ, cần mô hình hóa thêm chi phí nhân sự thẩm định và xác suất cán bộ tín dụng ra quyết định đúng/sai.

### 4.3. Lý thuyết Trò chơi Hợp tác: Giá trị Shapley & SHAP (Lundberg & Lee, 2017)

Để phân bổ đóng góp của từng đặc trưng $j \in F = \lbrace 1, \dots, d\rbrace$ vào dự đoán của mô hình $f(x)$, **SHAP** áp dụng **Giá trị Shapley** (Shapley, 1953) với hàm giá trị $v_x(S)$:

$$
\phi_j(f, x) = \sum_{S \subseteq F \setminus \lbrace j\rbrace} \frac{|S|!\,(|F| - |S| - 1)!}{|F|!} \big[v_x(S \cup \lbrace j\rbrace) - v_x(S)\big]
$$

- **Định lý 4.3 (Tính duy nhất của SHAP — Lundberg & Lee, 2017)**:
  Trong lớp các mô hình giải thích cộng tính $g(z') = \phi_0 + \sum_{j=1}^{|F|} \phi_j z'_j$, công thức Shapley là **nghiệm duy nhất** thỏa mãn đồng thời **3 tính chất**:
  1. **Local Accuracy**: tổng các đóng góp cộng giá trị nền $\phi_0 = \mathbb{E}[f(X)]$ bằng đúng dự đoán $f(x)$.
  2. **Missingness**: đặc trưng vắng mặt (`z'_j = 0`) có đóng góp bằng `0`.
  3. **Consistency**: nếu mô hình thay đổi làm đóng góp biên của đặc trưng $j$ tăng hoặc giữ nguyên ở mọi tập con $S$, thì $\phi_j$ không giảm.

  *(Lưu ý: 4 tiên đề cổ điển của Shapley (1953) gồm Efficiency, Symmetry, Dummy và Additivity; riêng Lundberg & Lee (2017) chứng minh tính duy nhất của SHAP bằng 3 thuộc tính nêu trên.)*

- **Phạm vi và giới hạn giải thích trong hệ thống**:
  - Với cây đơn lẻ (`XGBoost`, `LightGBM`, `CatBoost`, `Random Forest`, `Decision Tree`): dùng **TreeSHAP** tính chính xác trong thời gian đa thức $O(T L D^2)$.
  - Với `Logistic Regression`: dùng công thức đóng góp tuyến tính $\phi_j = w_j z_j$ theo **mốc tham chiếu chuẩn hóa `z = 0`** (tương ứng cách phân bổ *interventional* dưới giả định độc lập đặc trưng; nếu xét phụ thuộc tương quan giữa các biến, giá trị SHAP có thể phân bổ khác). Hệ thống tách bước chuẩn hóa khi hiển thị để in ra giá trị đặc trưng gốc cho người dùng.
  - Với hai mô hình gộp (`Stacking Ensemble` và `CreditHybridNet`): dùng **TreeSHAP xấp xỉ** trên thành phần `XGBoost` bên trong (không giải thích toàn bộ ensemble), được ghi chú rõ qua trường `explanationMethod` trên Web/API.

---

## 5. Các thước đo đánh giá, Kiểm định Bootstrap và Kết quả thực nghiệm

### 5.1. Định nghĩa toán học các thước đo trên tập Test (`N = 22.500`)

**1. ROC-AUC và Mệnh đề tương đương Mann–Whitney U:**

$$
\text{TPR}(t) = \frac{\text{TP}(t)}{\text{TP}(t) + \text{FN}(t)}, \qquad \text{FPR}(t) = \frac{\text{FP}(t)}{\text{FP}(t) + \text{TN}(t)}, \qquad \text{ROC-AUC} = \mathbb{P}\big(s(X^+) > s(X^-)\big) + \frac{1}{2}\mathbb{P}\big(s(X^+) = s(X^-)\big)
$$

**2. PR-AUC (Average Precision), Thống kê Kolmogorov–Smirnov (KS) và Recall@20%:**

$$
\text{PR-AUC} = \sum_{n} (R_n - R_{n-1}) P_n, \qquad \text{KS} = \sup_{t \in \mathbb{R}} \big|F_1(t) - F_0(t)\big| = \max_{t} \big|\text{TPR}(t) - \text{FPR}(t)\big|
$$

$$
\text{Recall@0.20} = \frac{\sum_{i=1}^{\lfloor 0.2 N \rfloor} y_{\pi(i)}}{\sum_{i=1}^{N} y_i}
$$

(Với mức cơ sở ngẫu nhiên của `PR-AUC` là `π = 0,0668`, và $\pi(1), \dots, \pi(N)$ là thứ tự sắp xếp giảm dần theo điểm rủi ro.)

**3. Kiểm định Khoảng tin cậy & So sánh cặp bằng Paired Percentile Bootstrap (`B = 2.000`):**

Ở mỗi vòng $b = 1, \dots, 2000$, lấy mẫu ngẫu nhiên **có hoàn lại** đúng `N = 22.500` chỉ số từ tập Test (dùng chung một bộ chỉ số cho mọi mô hình để giảm phương sai so sánh cặp):

$$
\text{CI}_{0.95}(\theta_m) = [\theta_{m,(0.025)}^{\ast}, \theta_{m,(0.975)}^{\ast}], \qquad \Delta^{(b)} = \theta_A^{\ast(b)} - \theta_B^{\ast(b)}, \qquad \text{CI}_{0.95}(\Delta) = [\Delta_{(0.025)}^{\ast}, \Delta_{(0.975)}^{\ast}]
$$

Khi `0 ∉ CI_95%(Δ)`, ta đủ bằng chứng bác bỏ giả thuyết không ($H_0: \theta_A = \theta_B$) ở mức ý nghĩa `α = 0,05`. Ngược lại, khi `0 ∈ CI_95%(Δ)`, ta kết luận **chưa đủ bằng chứng bác bỏ giả thuyết bằng nhau** ở mức ý nghĩa 5% (không suy diễn thành chứng minh hai mô hình tương đương nhau).

### 5.2. Thí nghiệm Ablation đầy đủ & bỏ riêng từng đặc trưng cho `CreditHybridNet`

| Biến thể Ablation | Val PR-AUC | Test ROC-AUC | Test PR-AUC | Ghi chú |
|---|---:|---:|---:|---|
| **`Hybrid + 3 đặc trưng tài chính (đầy đủ)`** | **0.3999** | 0.8661 | 0.4019 | **Được chọn theo quy tắc so với bản không có 3 đặc trưng trên Validation** |
| `Hybrid bỏ WeightedPastDue` | 0.3995 | 0.8661 | 0.4010 | Chênh lệch nằm trong nhiễu (`ΔPR-AUC` 95% CI: `[-0.0034, +0.0017]`) |
| `Hybrid bỏ DisposableIncomePerPerson` | **0.4015** | 0.8661 | **0.4025** | Chênh lệch nằm trong nhiễu (`ΔPR-AUC` 95% CI: `[-0.0020, +0.0031]`) |
| `Hybrid bỏ UtilizationPerLine` | 0.4006 | **0.8663** | 0.4012 | Chênh lệch nằm trong nhiễu (`ΔPR-AUC` 95% CI: `[-0.0030, +0.0017]`) |
| `Hybrid không có 3 đặc trưng tài chính` | 0.3992 | 0.8662 | **0.4025** | Bản 13 đặc trưng; chênh lệch trong nhiễu (`ΔPR-AUC`: `[-0.0026, +0.0039]`) |
| `XGBoost (không có đặc trưng mới)` | 0.3972 | 0.8657 | 0.3989 | Mô hình đơn lẻ 13 đặc trưng |
| `XGBoost + 3 đặc trưng tài chính` | 0.4002 | 0.8658 | 0.3992 | Chênh lệch Test PR-AUC rất nhỏ (`+0.0003`), nằm trong nhiễu |

**Nhận xét Ablation**:
- Trên tập Validation, biến thể đầy đủ (`0.3999`) cao hơn bản bỏ cả 3 đặc trưng (`0.3992`), nên được chọn theo đúng quy trình không nhìn trộm Test.
- Trên tập Test, mọi chênh lệch giữa 5 biến thể `Hybrid` chỉ cỡ `0,0005–0,0015` `PR-AUC`, trong khi khoảng tin cậy 95% của một mô hình rộng khoảng `±0,027`. Kiểm định *paired bootstrap* (`2.000` lần) giữa từng biến thể và bản đầy đủ cho khoảng tin cậy 95% của `ΔPR-AUC` đều chứa `0` (ví dụ bỏ `WeightedPastDue`: `[-0,0034; +0,0017]`; bỏ cả 3 đặc trưng: `[-0,0026; +0,0039]`). Do đó **chưa có bằng chứng thống kê cho thấy 3 đặc trưng tài chính cải thiện hay làm giảm hiệu năng mô hình**, và không nên diễn giải quá mức đóng góp riêng lẻ của từng biến.

### 5.3. Bảng đối chứng trên tập Test (22.500 hồ sơ, Bootstrap 2.000 lần cho KTC 95%)

*(Các chỉ số xếp hạng `ROC-AUC`, `PR-AUC`, `KS`, `Recall@20%` tính trên xác suất thô trước hiệu chỉnh; `Chi phí` tính trên xác suất sau `IsotonicRegression`.)*

| Mô hình | Nhóm | Val PR-AUC | Test ROC-AUC [KTC 95%] | Test PR-AUC [KTC 95%] | KS | Recall@20% | Brier (Raw → Cal) | LogLoss (Raw → Cal) | Chi phí |
|---|---|---:|---|---|---:|---:|---|---|---:|
| **CatBoost** | GBDT hiện đại | 0.3995 | 0.8663 [0.8565–0.8759] | **0.4027** [0.3763–0.4295] | 0.5756 | 73.1% | 0.04896 → 0.04899 | 0.17720 → 0.17772 | 53,140 |
| **Stacking Ensemble** *(mặc định)* | Ensemble | **0.4002** | **0.8664** [0.8567–0.8760] | 0.4020 [0.3758–0.4297] | 0.5776 | 73.3% | 0.05067 → 0.04903 | 0.18834 → **0.17727** | 53,025 |
| **`CreditHybridNet` (Đề xuất)** | Đề xuất | 0.3999 | 0.8661 [0.8565–0.8759] | 0.4019 [0.3758–0.4292] | 0.5749 | 73.5% | **0.04898 → 0.04896** | **0.17721 → 0.17727** | 53,120 |
| **LightGBM** | GBDT hiện đại | 0.3992 | 0.8650 [0.8554–0.8747] | 0.4007 [0.3746–0.4277] | 0.5764 | 73.5% | 0.04905 → 0.04902 | 0.17758 → 0.17742 | **52,215** |
| **XGBoost** | GBDT hiện đại | 0.3972 | 0.8657 [0.8560–0.8753] | 0.3989 [0.3727–0.4259] | 0.5783 | 72.9% | 0.04904 → 0.04908 | 0.17742 → 0.17769 | 53,015 |
| **TabICLv2 (SOTA 2026)** | Foundation Model 2026 | 0.3986 | 0.8657 [0.8560–0.8754] | 0.3958 [0.3696–0.4225] | **0.5798** | **73.7%** | 0.04937 → 0.04932 | 0.17931 → 0.17843 | 53,610 |
| Random Forest | Baseline | 0.3913 | 0.8592 [0.8490–0.8693] | 0.3893 [0.3636–0.4158] | 0.5690 | 72.4% | 0.10328 → 0.04955 | 0.33847 → 0.18090 | 54,835 |
| Logistic Regression | Baseline | 0.3728 | 0.8493 [0.8388–0.8601] | 0.3788 [0.3529–0.4050] | 0.5406 | 69.3% | 0.05084 → 0.05037 | 0.18665 → 0.18497 | 58,065 |
| Decision Tree | Baseline | 0.3652 | 0.8520 [0.8414–0.8628] | 0.3661 [0.3408–0.3916] | 0.5557 | 71.3% | 0.14665 → 0.05005 | 0.45731 → 0.18259 | 55,690 |

*(Ghi chú triển khai `TabICLv2`: chạy đối chứng trên Google Colab T4 GPU với toàn bộ `104.999` dòng Train trong context, `n_estimators = 8`, mất `2.775,1s ≈ 46,3 phút` trên cùng tập chia `SEED=42` và `CleanTransformer(cap_q=0.99)`; không đóng gói vào bundle CPU của Web.)*

### 5.4. Kết quả kiểm định cặp (2.000 lần Bootstrap) & Phân tích chi phí
- **So với cả 3 mô hình Baseline**: Khoảng tin cậy 95% của hiệu số `PR-AUC` và `ROC-AUC` đều **dương hoàn toàn** (`0 ∉ CI_95%(Δ)`), cho thấy `CreditHybridNet` vượt có ý nghĩa thống kê ở mức 5%:
  - Hơn `Logistic Regression`: `ΔPR-AUC ∈ [+0.0121, +0.0338]`, `ΔROC-AUC ∈ [+0.0125, +0.0209]`.
  - Hơn `Decision Tree`: `ΔPR-AUC ∈ [+0.0253, +0.0461]`, `ΔROC-AUC ∈ [+0.0102, +0.0181]`.
  - Hơn `Random Forest`: `ΔPR-AUC ∈ [+0.0052, +0.0199]`, `ΔROC-AUC ∈ [+0.0045, +0.0096]`.
- **So với nhóm GBDT hiện đại & Stacking Ensemble**: Tất cả khoảng tin cậy 95% của hiệu số đều chứa `0`:
  - So với `XGBoost`: `ΔPR-AUC ∈ [-0.0011, +0.0069]`, `ΔROC-AUC ∈ [-0.0005, +0.0014]`.
  - So với `LightGBM`: `ΔPR-AUC ∈ [-0.0030, +0.0051]`, `ΔROC-AUC ∈ [0.0000, +0.0023]`.
  - So với `CatBoost`: `ΔPR-AUC ∈ [-0.0051, +0.0034]`, `ΔROC-AUC ∈ [-0.0012, +0.0009]`.
  - So với `Stacking Ensemble`: `ΔPR-AUC ∈ [-0.0032, +0.0030]`, `ΔROC-AUC ∈ [-0.0010, +0.0005]`.

  *Kết luận chuẩn mực*: Kết quả *paired bootstrap* **chưa cung cấp đủ bằng chứng** để khẳng định `CreditHybridNet` vượt trội hơn hoặc kém hơn các mô hình GBDT hiện đại và `Stacking Ensemble` ở mức ý nghĩa 5%. Các kết quả cho thấy hiệu năng của 5 mô hình này khá gần nhau trên tập Test (`ROC-AUC` quanh `0,8650–0,8664`). Lưu ý thêm rằng tỷ lệ hồ sơ rơi vào vùng `REVIEW` của từng mô hình (trường `review_rate` trong `model_comparison.json`) phụ thuộc trực tiếp vào `t_approve` chọn trên lưới 200 điểm — nơi đường chi phí thực nghiệm gần như phẳng quanh ngưỡng tối ưu và hàm `IsotonicRegression` có dạng bậc thang — nên sự khác biệt giữa các mô hình ở chỉ số này không phản ánh chất lượng mô hình.
- **Phân tích chi phí và giả định**: So với hai chiến lược ngây thơ **Duyệt tất cả** (`150.400`) và **Từ chối tất cả** (`104.980`), mô hình mặc định (`Stacking Ensemble`) có tổng thiệt hại `53.025` (giảm `49,49%`). Lưu ý: con số này tính tại ngưỡng nhị phân `t_approve` (coi mọi hồ sơ có `PD ≥ t_approve`, kể cả vùng `REVIEW`, như bị từ chối khi chưa có quyết định của con người), chưa cộng chi phí nhân sự thẩm định và tỷ lệ `100 : 5` là giả định mô phỏng.
- **Đối chứng với `TabICLv2` (Tabular Foundation Model — SOTA 2026)**: Trên cùng tập chia `SEED=42` và tiền xử lý `CleanTransformer` (`104.999` dòng Train, chạy trên Google Colab T4 GPU với `n_estimators=8`), `TabICLv2` đạt `ROC-AUC = 0,8657 [0,8560–0,8754]` ngang nhóm dẫn đầu, đạt **`KS = 0,5798`** và **`Recall@20% = 73,74%`** cao nhất toàn bảng, đồng thời có xác suất thô hiệu chỉnh khá tốt sẵn (`Brier: 0,04937 → 0,04932`). Tuy nhiên, `PR-AUC = 0,3958 [0,3696–0,4225]` và chi phí `53.610` hơi kém hơn nhóm GBDT/Ensemble (`PR-AUC 0,4007–0,4027`, chi phí `52.215–53.140`, KTC 95% giao nhau rộng; không tính paired `Δ` CI vì đối chứng từ đầu ra tổng hợp trên Colab), đồng thời thời gian thực thi mất **`2.775,1s (~46,3 phút)` trên T4 GPU** so với `4,7–82,7s` trên CPU của nhóm GBDT/Ensemble. Nhận định này khớp với kết luận thực nghiệm của Baesens et al. (2026, `arXiv:2605.18147`): ở quy mô dữ liệu bảng lớn (~150k hồ sơ), GBDT/Ensemble vẫn rất cạnh tranh và tối ưu hơn nhiều về tốc độ triển khai production.

![Hình 1: Đường cong ROC và Precision-Recall trên tập Validation](../outputs/roc_pr_validation.png)

![Hình 2: Biểu đồ Calibration trên tập Test](../outputs/calibration_test.png)

![Hình 3: Giải thích mức độ ảnh hưởng các đặc trưng bằng SHAP](../outputs/shap_summary.png)

---

## 6. Kiến trúc triển khai Web / API / SQLite / Docker

```mermaid
flowchart LR
    UI["Giao diện Web (static/index.html)"] -->|"POST /predict"| API["FastAPI Router (app/api/routes.py)"]
    API -->|"Điều phối dự đoán"| SVC["ML Service (app/ml/service.py)"]
    SVC -->|"Tiền xử lý"| PREP["app/ml/preprocessing.py"]
    PREP -->|"Dự đoán & Calibration"| PKL["outputs/credit_model.pkl (8 mô hình)"]
    SVC -->|"Giải thích rủi ro"| SHAP["app/ml/explainer.py (SHAP)"]
    API -->|"Lưu lịch sử & hàng chờ REVIEW"| DB["app/database.py → outputs/history.db"]
    UI -->|"GET /reviews, POST /reviews/{id}"| API
    UI -->|"GET /history, GET /comparison"| API
```

- **Kiến trúc Backend phân tầng (`app/` & `main.py`)**: Tách biệt rõ tầng cấu hình (`app/config.py`), kiểm tra dữ liệu (`app/schemas.py`), truy xuất SQLite (`app/database.py`), suy luận ML & giải thích SHAP (`app/ml/preprocessing.py`, `app/ml/explainer.py`, `app/ml/service.py`), và định tuyến REST API (`app/api/routes.py`); kèm bộ kiểm thử tự động `tests/test_api.py` và script huấn luyện `scripts/train.py`.
- **Lưu trữ & Quy trình `REVIEW` (`SQLite`)**: Lưu tự động mọi lượt chấm vào `outputs/history.db`; các hồ sơ `REVIEW` chuyển vào trạng thái `PENDING_REVIEW` để cán bộ tín dụng nhập tên, ghi chú thẩm định và chốt `APPROVED_MANUAL` / `REJECTED_MANUAL`.
- **Docker & Docker Compose (`Dockerfile`, `docker-compose.yml`)**: Đóng gói trên `python:3.11-slim` (cài `libgomp1` cho LightGBM), khởi chạy gọn 1 lệnh `docker compose up -d` với volume `./outputs:/app/outputs` lưu bền vững dữ liệu SQLite.

---

## 7. Hạn chế và Hướng phát triển

1. **Hạn chế hiện tại**:
   - **Xử lý mã `96/98` trong tiền xử lý**: Trong tập gốc có `269` hồ sơ mang mã `96/98` ở các cột trễ hạn với tỷ lệ vỡ nợ thực tế rất cao (`~54,6%`, so với `~6,6%` ở phần còn lại). Việc che các mã này thành `NaN` rồi điền trung vị (`0`) trong `prepare()` làm mất tín hiệu rủi ro mạnh này (giữ nguyên mã hoặc tách thành biến cờ `HasCode96_98` có thể cải thiện `PR-AUC`).
   - Thử nghiệm mới thực hiện trên **1 lần chia dữ liệu cố định (`SEED = 42`)** của bộ dữ liệu Mỹ năm 2011; các siêu tham số mô hình đặt cố định (`TUNE_XGB = False`), chưa thực hiện tuning hệ thống bằng Nested CV hay Repeated Stratified K-Fold.
   - **Độ nhạy theo phiên bản thư viện**: Kết quả của các mô hình GBDT và Ensemble phụ thuộc nhẹ vào phiên bản thư viện cài đặt (đã ghim cứng bằng `==` trong `requirements.txt`, với `xgboost==3.2.0`, `lightgbm==4.7.0`, `catboost==1.2.10`). Khi chạy lại trên phiên bản khác, `PR-AUC` có thể dao động khoảng `~0,001` và thứ tự mô hình mặc định giữa `Stacking Ensemble` với `CreditHybridNet` có thể đảo chiều, do chênh lệch `Val PR-AUC` giữa hai mô hình chỉ là `0,0003` (`0,4002` so với `0,3999`).
   - Giải thích SHAP cho mô hình Ensemble hiện là xấp xỉ qua thành phần `XGBoost`; còn `Logistic Regression` dùng đóng góp tuyến tính interventional theo mốc `z = 0`.
   - Ngưỡng `t_reject` hiện mang tính heuristic, chưa tối ưu Bayes bằng hàm chi phí đầy đủ cho 3 hành động (tính thêm chi phí nhân sự và sai số thẩm định thủ công).
2. **Hướng phát triển**:
   - Mở rộng thêm *Tabular Foundation Models* (`TabPFN-3`) bên cạnh `TabICLv2` và nghiên cứu chưng cất tri thức (*knowledge distillation*) sang mô hình cây nhẹ nhằm giữ tốc độ suy luận thời gian thực trên CPU.
   - Xây dựng hàm chi phí 3 hành động cho vùng `REVIEW` và bổ sung theo dõi dịch chuyển phân phối (*PSI*).

---

## Tài liệu tham khảo
1. Baesens, B., Goethals, A., Lessmann, S., et al. (2026). *Tabular Foundation Models for Credit Risk Prediction: A Dedicated Review and Empirical Comparison* (preprint: *Foundation Models for Credit Risk Prediction: A Game Changer?*). arXiv:2605.18147 — https://arxiv.org/abs/2605.18147
2. Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2026). *TabICLv2: A better, faster, scalable, and open tabular foundation model*. arXiv:2602.11139 — https://arxiv.org/abs/2602.11139
3. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD — https://arxiv.org/abs/1603.02754
4. Elkan, C. (2001). *The Foundations of Cost-Sensitive Learning*. IJCAI, pp. 973–978.
5. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS — https://arxiv.org/abs/1705.07874
6. Shapley, L. S. (1953). *A Value for n-Person Games*. Contributions to the Theory of Games, II, 307–317.
7. *Advanced User Credit Risk Prediction Model using LightGBM, XGBoost and Tabnet with SMOTEENN* (08/2024). arXiv:2408.03497 — https://arxiv.org/abs/2408.03497
8. Kaggle Competition (2011). *Give Me Some Credit* — https://www.kaggle.com/c/GiveMeSomeCredit
