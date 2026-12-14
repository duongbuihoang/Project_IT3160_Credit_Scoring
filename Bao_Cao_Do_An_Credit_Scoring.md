# BÁO CÁO ĐỒ ÁN MÔN HỌC (IT3160)
## ĐỀ TÀI: XÂY DỰNG HỆ THỐNG CHẤM ĐIỂM TÍN DỤNG (CREDIT SCORING) DỰ ĐOÁN RỦI RO TÍN DỤNG BẰNG MACHINE LEARNING VÀ TRIỂN KHAI WEB/API

---

## 1. Giới thiệu bài toán và mục tiêu

### 1.1. Bối cảnh thực tế
Trong hoạt động cấp tín dụng cá nhân, quyết định phê duyệt khoản vay đòi hỏi sự cân bằng giữa hai loại sai lầm có chi phí bất đối xứng:
- **Bỏ sót rủi ro (False Negative — FN)**: Cho vay nhầm khách hàng sẽ rơi vào tình trạng quá hạn nghiêm trọng/vỡ nợ, gây thiệt hại lớn về vốn gốc.
- **Từ chối nhầm (False Positive — FP)**: Từ chối khách hàng có khả năng trả nợ tốt, gây mất chi phí cơ hội (lãi vay).

### 1.2. Mục tiêu đề tài
1. Xây dựng quy trình Machine Learning chặt chẽ, chống rò rỉ dữ liệu (*data leakage*) để ước lượng **xác suất quá hạn nghiêm trọng/vỡ nợ trong 2 năm tới** (*Probability of Default — PD*).
2. Hiệu chỉnh xác suất (*probability calibration*) và tối ưu ngưỡng quyết định theo hàm chi phí bất đối xứng dựa trên Lý thuyết Quyết định Bayes, phân luồng hồ sơ thành 3 vùng: `APPROVE` (duyệt tự động), `REVIEW` (chuyển thẩm định thủ công) và `REJECT` (từ chối).
3. Đối chứng có kiểm định thống kê (Bootstrap 95% CI, 500 lần lấy mẫu lại) giữa nhóm **Baseline cổ điển**, nhóm **GBDT hiện đại & Ensemble**, và kiến trúc đề xuất **`CreditHybridNet`** (kèm thí nghiệm Ablation chọn thiết kế trên tập Validation).
4. Tích hợp giải thích mô hình dựa trên lý thuyết trò chơi hợp tác (**Giá trị Shapley / SHAP**) và đóng gói thành hệ thống **Web + FastAPI + SQLite + Docker** hoàn chỉnh có quy trình *Human-in-the-loop* cho vùng `REVIEW`.

---

## 2. Dữ liệu, tiền xử lý và cơ sở toán học của các biến đổi

### 2.1. Mô tả bộ dữ liệu
Đề tài sử dụng bộ dữ liệu công khai **Give Me Some Credit** (Kaggle, 2011 — dữ liệu tín dụng tiêu dùng tại Mỹ) gồm **150.000 hồ sơ** với **10 đặc trưng đầu vào** và nhãn mục tiêu $Y \in \{0, 1\}$ (`SeriousDlqin2yrs`):
- **Định nghĩa chính xác của nhãn**: $Y = 1$ biểu thị khách hàng phát sinh **quá hạn thanh toán từ 90 ngày trở lên** trong vòng 2 năm tiếp theo (được dùng làm định nghĩa chuẩn của sự kiện vỡ nợ — *default proxy* — theo thông lệ Basel); $Y = 0$ là không vi phạm.
- **Mất cân bằng lớp**: Nhãn $Y = 1$ chỉ chiếm tỷ lệ tiên nghiệm $\pi = \mathbb{P}(Y=1) \approx 6.68\%$ ($Y = 0$ chiếm $93.32\%$).
- **Giá trị thiếu**: `MonthlyIncome` thiếu **19,8%**, `NumberOfDependents` thiếu **2,6%**.
- **Nhiễu & ngoại lai**: Có 1 bản ghi `age = 0` ($< 18$); ba cột đếm số lần trễ hạn (`30-59`, `60-89`, `90+` ngày) chứa mã lỗi hệ thống `96` và `98`; `DebtRatio` (max `329.664`) và `RevolvingUtilizationOfUnsecuredLines` (max `50.708`) có đuôi phân phối lệch phải rất lớn.

### 2.2. Quy trình làm sạch hai lớp và công thức biến đổi chống Data Leakage
1. **Luật tất định (`prepare` trong `preprocessing.py`)**:
   - Khi huấn luyện trên tập gốc (`drop_bad_rows=True`, `mask_error_codes=True`): loại bỏ bản ghi `age < 18` (còn **149.999 dòng**) và chuyển các mã $\ge 90$ ở 3 cột trễ hạn về `NaN`.
   - Khi suy luận trực tuyến trên Web (`drop_bad_rows=False`, `mask_error_codes=False`): **giữ nguyên** số lần trễ hạn thực tế người dùng nhập (tránh lỗi logic biến hồ sơ trễ hạn $\ge 90$ lần thành $0$ lần).
   - Sinh 2 biến chỉ báo thiếu dữ liệu: $\text{MonthlyIncome\_missing}_i = \mathbb{I}(\text{MonthlyIncome}_i = \text{NaN})$ và $\text{Dependents\_missing}_i = \mathbb{I}(\text{NumberOfDependents}_i = \text{NaN})$.

2. **Chia tập phân tầng (`Stratified Split`)**:
   - Chia **70% Train ($\mathcal{D}_{\text{train}}$, 104.999 dòng) / 15% Validation ($\mathcal{D}_{\text{val}}$, 22.500 dòng) / 15% Test ($\mathcal{D}_{\text{test}}$, 22.500 dòng)** với `SEED = 42`, bảo toàn tỷ lệ nhãn $\pi \approx 6.68\%$ trên cả 3 tập.

3. **Biến đổi học từ tập Train (`CleanTransformer` & `StandardScaler`)**:
   - **Điền khuyết bằng trung vị mẫu** học duy nhất trên $\mathcal{D}_{\text{train}}$:
     $$m_j = \text{Median}\big(\{x_{ij} : i \in \mathcal{D}_{\text{train}},\, x_{ij} \neq \text{NaN}\}\big), \qquad \tilde{x}_{ij} = \begin{cases} m_j & \text{nếu } x_{ij} = \text{NaN}, \\ x_{ij} & \text{ngược lại.} \end{cases}$$
   - **Cắt trần ngoại lai theo phân vị thực nghiệm $q = 0.99$** (*Winsorization* trên tập `CAP_COLS`):
     $$u_j = Q_{0.99}(X_{\text{train}, j}) = \inf\big\{v \in \mathbb{R} : \hat{F}_{\text{train}, j}(v) \ge 0.99\big\}, \qquad x'_{ij} = \min(\tilde{x}_{ij},\, u_j)$$
   - **Tổng số lần trễ hạn**:
     $$\text{TotalPastDue}_i = L_{30,i} + L_{60,i} + L_{90,i}$$
     trong đó $L_{30,i}, L_{60,i}, L_{90,i}$ lần lượt là số lần trễ hạn $30\text{–}59$, $60\text{–}89$ và $\ge 90$ ngày sau làm sạch.
   - **Chuẩn hóa Z-score (`StandardScaler`)** áp dụng cho *Logistic Regression*:
     $$z_{ij} = \frac{x'_{ij} - \mu_j}{\sigma_j}, \qquad \mu_j = \frac{1}{|\mathcal{D}_{\text{train}}|}\sum_{i \in \mathcal{D}_{\text{train}}} x'_{ij}, \qquad \sigma_j = \sqrt{\frac{1}{|\mathcal{D}_{\text{train}}|}\sum_{i \in \mathcal{D}_{\text{train}}} (x'_{ij} - \mu_j)^2}$$
   - **Tăng cường mẫu thiểu số SMOTE (chỉ trong notebook, nằm trong `ImbPipeline`)**: với mỗi điểm lớp thiểu số $x_i$ và một láng giềng ngẫu nhiên $x_{nn}$ trong $k$-láng giềng gần nhất cùng lớp, mẫu tổng hợp được nội suy tuyến tính:
     $$x_{\text{new}} = x_i + \lambda (x_{nn} - x_i), \qquad \lambda \sim \mathcal{U}(0, 1)$$

4. **Đặc trưng tài chính cho `CreditHybridNet` (`DomainFeatureTransformer`)**:
   - **Điểm trễ hạn có trọng số mức độ nghiêm trọng**:
     $$\text{WeightedPastDue}_i = 1\cdot L_{30,i} + 3\cdot L_{60,i} + 6\cdot L_{90,i}$$
   - **Thu nhập khả dụng ước tính trên mỗi người phụ thuộc**:
     $$\text{DisposableIncomePerPerson}_i = \frac{\max(\text{Income}_i, 0) \cdot \text{clip}\big(1 - \min(\text{DebtRatio}_i, 1.5),\, 0,\, 1\big)}{\max(\text{Dependents}_i, 0) + 1}$$
   - **Mức độ sử dụng hạn mức thẻ bình quân trên mỗi khoản vay đang mở**:
     $$\text{UtilizationPerLine}_i = \frac{\max(\text{RevolvingUtil}_i, 0)}{\max(\text{OpenLines}_i, 0) + 1}$$

---

## 3. Cơ sở toán học các mô hình và Kiến trúc `CreditHybridNet`

### 3.1. Nhóm Baseline cổ điển

1. **Logistic Regression (với chuẩn hóa $Z$-score và điều chuẩn $L_2$)**:
   Mô hình giả định log-odds của xác suất vỡ nợ là hàm tuyến tính của đặc trưng chuẩn hóa $z_i \in \mathbb{R}^d$, đi qua hàm **Sigmoid**:
   $$\hat{p}_i = \mathbb{P}(Y=1 \mid z_i) = \sigma(w^\top z_i + b) = \frac{1}{1 + e^{-(w^\top z_i + b)}}$$
   Tham số $(w, b)$ được tìm bằng cách cực tiểu hóa hàm mất mát **Binary Cross-Entropy có điều chuẩn $L_2$** (khi bật `class_weight="balanced"`, mỗi mẫu nhận trọng số $c_y = \frac{N}{2 N_y}$):
   $$\mathcal{L}(w, b) = -\sum_{i=1}^{N} c_{y_i}\big[y_i \ln \hat{p}_i + (1 - y_i)\ln(1 - \hat{p}_i)\big] + \frac{1}{2C}\|w\|_2^2$$

2. **Decision Tree (CART) & Random Forest**:
   - **Tạp chất Gini** tại nút lá $m$ với tỷ lệ lớp dương $p_{m1}$:
     $$G(m) = 1 - \sum_{k \in \{0,1\}} p_{mk}^2 = 2\,p_{m1}(1 - p_{m1})$$
     Điểm chia tối ưu cực đại hóa độ giảm tạp chất $\Delta G = G(m) - \frac{N_L}{N_m}G(m_L) - \frac{N_R}{N_m}G(m_R)$.
   - **Mệnh đề (Giảm phương sai của Random Forest — Breiman, 2001)**:
     Giả sử tập hợp gồm $B$ cây quyết định $T_1(x), \dots, T_B(x)$ có phân phối đồng nhất, cùng phương sai $\text{Var}(T_b(x)) = \sigma^2$ và hệ số tương quan đôi một $\rho \ge 0$. Khi đó phương sai của dự đoán trung bình $\bar{T}_B(x) = \frac{1}{B}\sum_{b=1}^{B} T_b(x)$ là:
     $$\text{Var}\big(\bar{T}_B(x)\big) = \rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2$$
     *Ý nghĩa*: Khi tăng số lượng cây $B$, số hạng $\frac{1-\rho}{B}\sigma^2 \to 0$, trong khi kỹ thuật chọn ngẫu nhiên tập con đặc trưng tại mỗi nút giúp giảm tương quan $\rho$, từ đó giảm phương sai tổng thể mà không làm tăng mạnh độ chệch (*bias*).

### 3.2. Nhóm GBDT hiện đại (XGBoost, LightGBM, CatBoost)

Các thuật toán Gradient Boosted Decision Trees xây dựng mô hình cộng tính gồm $T$ cây trên không gian log-odds:
$$\hat{y}_i^{(T)} = \sum_{t=1}^{T} \eta\, f_t(x_i), \qquad \hat{p}_i^{(T)} = \sigma\big(\hat{y}_i^{(T)}\big)$$
với tốc độ học $\eta \in (0, 1]$ (*learning rate*).

- **Định lý (Xấp xỉ Taylor bậc hai và Nghiệm đóng của GBDT — Chen & Guestrin, 2016)**:
  Tại bước $t$, hàm mục tiêu với hàm mất mát khả vi bậc hai $l(y_i, \hat{y}_i)$ và điều chuẩn cấu trúc cây $\Omega(f_t) = \gamma J + \frac{1}{2}\lambda \sum_{j=1}^{J} w_j^2$ ($J$ là số lá, $w_j$ là trọng số lá $j$) được xấp xỉ bởi khai triển Taylor bậc hai quanh $\hat{y}_i^{(t-1)}$:
  $$\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{N}\left[g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i)\right] + \gamma J + \frac{1}{2}\lambda \sum_{j=1}^{J} w_j^2$$
  trong đó với hàm mất mát Log-Loss $l(y, \hat{y}) = -y\ln\sigma(\hat{y}) - (1-y)\ln(1-\sigma(\hat{y}))$, đạo hàm bậc nhất và bậc hai có dạng giải tích đơn giản:
  $$g_i = \frac{\partial l(y_i, \hat{y}_i^{(t-1)})}{\partial \hat{y}_i^{(t-1)}} = \hat{p}_i^{(t-1)} - y_i, \qquad h_i = \frac{\partial^2 l(y_i, \hat{y}_i^{(t-1)})}{\partial (\hat{y}_i^{(t-1)})^2} = \hat{p}_i^{(t-1)}\big(1 - \hat{p}_i^{(t-1)}\big)$$
  Đặt $I_j$ là tập các mẫu rơi vào lá $j$, với $G_j = \sum_{i \in I_j} g_i$ và $H_j = \sum_{i \in I_j} h_i$. Lấy đạo hàm theo $w_j$ và cho bằng $0$, ta thu được nghiệm tối ưu đóng duy nhất (vì $H_j + \lambda > 0$):
  $$w_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \tilde{\mathcal{L}}^{(t)*}(q) = -\frac{1}{2}\sum_{j=1}^{J}\frac{G_j^2}{H_j + \lambda} + \gamma J$$
  Từ đó suy ra **công thức độ lợi tách nút (Split Gain)**:
  $$\mathcal{L}_{\text{split}} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma$$

- **Khác biệt kiến trúc giữa 3 mô hình GBDT hiện đại** (ra đời 2016–2017, được dùng làm benchmark đối chứng mạnh nhất trong khảo sát *Baesens et al., arXiv:2605.18147, 05/2026*):
  - **XGBoost**: tăng trưởng cây theo chiều sâu (*depth-wise*) trên histogram xấp xỉ (`tree_method="hist"`).
  - **LightGBM**: tăng trưởng theo lá có độ lợi $\mathcal{L}_{\text{split}}$ lớn nhất (*leaf-wise*, giới hạn `num_leaves=31`), nhanh hơn rõ rệt trên 105.000 mẫu.
  - **CatBoost**: xây cây đối xứng (*Oblivious / Symmetric Trees*), toàn bộ nút cùng tầng dùng chung một điều kiện chia, tạo đúng $2^D$ lá ($D=6$), giúp hạn chế quá khớp (*overfitting*).

> [!NOTE]
> Khảo sát `arXiv:2605.18147` (05/2026) còn đánh giá nhóm *Tabular Foundation Models* (`TabPFN`, `TabICL`) dựa trên cơ chế học trong ngữ cảnh (*in-context learning*). Tuy nhiên các mô hình này tối ưu cho tập dữ liệu vừa/nhỏ ($< 10\text{k–}50\text{k}$ dòng) và đòi hỏi GPU lớn khi suy luận trên 105.000 mẫu, nên đồ án tập trung vào nhóm GBDT & Ensemble phù hợp triển khai CPU thời gian thực.

### 3.3. Kiến trúc đề xuất `CreditHybridNet` và Mệnh đề gộp xác suất trong không gian Log-Odds

`CreditHybridNet` kết hợp 3 đặc trưng từ `DomainFeatureTransformer` với bộ ước lượng hai tầng `UncertaintyHybridEstimator`:
- **Tầng 1 (Out-of-Fold)**: Chia tập train theo 3-fold `StratifiedKFold`, mỗi fold dự đoán xác suất $\hat{p}_{i,m}$ ($m \in \{\text{XGB}, \text{LGBM}, \text{Cat}\}$) hoàn toàn ngoài mẫu huấn luyện để tránh rò rỉ sang tầng 2.
- **Tầng 2 (Không gian Log-Odds + Độ bất đồng mô hình)**:
  Cắt biên $\tilde{p}_{i,m} = \text{clip}(\hat{p}_{i,m},\, 10^{-5},\, 1 - 10^{-5})$, chuyển sang **log-odds** và tính **độ bất đồng giữa 3 mô hình** (*inter-model disagreement*):
  $$\ell_{i,m} = \text{logit}(\tilde{p}_{i,m}) = \ln\frac{\tilde{p}_{i,m}}{1 - \tilde{p}_{i,m}}, \qquad \bar{\ell}_i = \frac{1}{3}\sum_{m=1}^{3} \ell_{i,m}, \qquad s_i = \sqrt{\frac{1}{3}\sum_{m=1}^{3}(\ell_{i,m} - \bar{\ell}_i)^2}$$
  Xác suất tổng hợp cuối cùng của `CreditHybridNet` được tính bởi *Logistic Regression* ($C = 1.0$) trên vector 4 chiều $[\ell_{i,1}, \ell_{i,2}, \ell_{i,3}, s_i]$:
  $$\hat{p}_i^{\text{hybrid}} = \sigma\!\left(\beta_0 + \sum_{m=1}^{3} \beta_m \ell_{i,m} + \beta_4 s_i\right)$$

- **Mệnh đề (Cơ sở Bayes / Log-Linear Opinion Pool của phép gộp trong không gian Log-Odds)**:
  Theo Định lý Bayes, log-odds hậu nghiệm có dạng cộng tuyến tính của log-odds tiên nghiệm và tổng log tỷ số hợp lý:
  $$\ln\frac{\mathbb{P}(Y=1 \mid x)}{\mathbb{P}(Y=0 \mid x)} = \ln\frac{\mathbb{P}(Y=1)}{\mathbb{P}(Y=0)} + \ln\frac{p(x \mid Y=1)}{p(x \mid Y=0)}$$
  Khi tổng hợp $M$ bộ ước lượng xác suất $\tilde{p}_m(x)$ theo quy tắc nhân có trọng số (**Log-Linear Opinion Pool**):
  $$\hat{p}(x) \propto \prod_{m=1}^{M} \tilde{p}_m(x)^{\beta_m} \quad \Longleftrightarrow \quad \text{logit}(\hat{p}(x)) = \beta_0 + \sum_{m=1}^{M} \beta_m \text{logit}(\tilde{p}_m(x))$$
  *Hệ quả thực tiễn*: Khác với `StackingClassifier` mặc định (nén $\sigma(\cdot)$ trực tiếp lên $\hat{p}_{i,m} \in [0, 1]$, vốn gần tuyến tính ở vùng trung tâm và mất độ phân giải ở vùng đuôi nhỏ), việc biến đổi qua hàm $\text{logit}$ giữ được độ phân giải tuyến tính của bằng chứng rủi ro ngay tại vùng xác suất vỡ nợ thấp ($p \in [0.01, 0.15]$) — đúng vùng chứa các ngưỡng quyết định `t_approve` và `t_reject`.

---

## 4. Hiệu chỉnh xác suất, Định lý Ngưỡng chi phí & Lý thuyết SHAP

### 4.1. Hiệu chỉnh xác suất bằng Isotonic Regression
Một mô hình phân loại được gọi là **hiệu chỉnh chuẩn** (*well-calibrated*) nếu với mọi $p \in [0, 1]$:
$$\mathbb{P}(Y = 1 \mid \hat{P} = p) = p$$
Do các mô hình cây/ensemble cho ra điểm số chưa hiệu chỉnh chuẩn, ta học ánh xạ đơn điệu không giảm $\hat{p} = g(s)$ trên tập $\mathcal{D}_{\text{val}}$ (đã sắp theo thứ tự tăng dần $s_{(1)} \le \dots \le s_{(N_{\text{val}})}$) bằng bài toán **Isotonic Regression** (giải bằng thuật toán *Pool Adjacent Violators Algorithm — PAVA*):
$$\min_{\hat{p}_{(1)}, \dots, \hat{p}_{(N_{\text{val}})}} \sum_{i=1}^{N_{\text{val}}} \big(y_{(i)} - \hat{p}_{(i)}\big)^2 \qquad \text{với điều kiện } 0 \le \hat{p}_{(1)} \le \hat{p}_{(2)} \le \dots \le \hat{p}_{(N_{\text{val}})} \le 1$$

- **Mệnh đề (Bảo toàn thứ tự xếp hạng — Rank Preservation)**:
  Vì hàm hiệu chỉnh $g(\cdot)$ là đơn điệu không giảm ($s_a < s_b \Rightarrow g(s_a) \le g(s_b)$), phép hiệu chỉnh Isotonic bảo toàn thứ tự xếp hạng rủi ro của mô hình trên $\mathcal{D}_{\text{test}}$ (chỉ làm gộp các điểm rất gần nhau thành bậc thang), nên các thước đo xếp hạng như `ROC-AUC`, `PR-AUC`, `KS` trước và sau hiệu chỉnh gần như giữ nguyên trong khi giá trị xác suất tuyệt đối $\hat{p}$ tiến sát tần suất vỡ nợ thực tế.

### 4.2. Định lý Ngưỡng quyết định tối ưu Bayes theo chi phí (Elkan, 2001)

- **Định lý**: Cho bài toán phân loại nhị phân với chi phí sai lầm $C_{\text{FN}} > 0$ (duyệt nhầm người vỡ nợ) và $C_{\text{FP}} > 0$ (từ chối nhầm người tốt), chi phí dự đoán đúng bằng $0$. Nếu $\hat{p}(x) = \mathbb{P}(Y=1 \mid x)$ là xác suất hậu nghiệm đã hiệu chỉnh chuẩn, quy tắc cực tiểu hóa kỳ vọng tổn thất chọn quyết định **Từ chối** khi và chỉ khi:
  $$\hat{p}(x) \ge t^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$$
- **Chứng minh**: Với một hồ sơ $x$ có xác suất vỡ nợ $\hat{p} = \hat{p}(x)$:
  - Kỳ vọng chi phí nếu **Duyệt** ($A$): $\mathbb{E}[\text{Cost} \mid A, x] = \hat{p}\cdot C_{\text{FN}} + (1 - \hat{p})\cdot 0 = \hat{p}\,C_{\text{FN}}$.
  - Kỳ vọng chi phí nếu **Từ chối** ($R$): $\mathbb{E}[\text{Cost} \mid R, x] = \hat{p}\cdot 0 + (1 - \hat{p})\cdot C_{\text{FP}} = (1 - \hat{p})\,C_{\text{FP}}$.
  Ta nên chọn Từ chối khi kỳ vọng chi phí Từ chối nhỏ hơn hoặc bằng kỳ vọng chi phí Duyệt:
  $$(1 - \hat{p})\,C_{\text{FP}} \le \hat{p}\,C_{\text{FN}} \iff C_{\text{FP}} \le \hat{p}\,(C_{\text{FP}} + C_{\text{FN}}) \iff \hat{p} \ge \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} \qquad \square$$

- **Đối chiếu lý thuyết và thực nghiệm trong đồ án**:
  Với $C_{\text{FN}} = 100$ và $C_{\text{FP}} = 5$, công thức lý thuyết cho ngưỡng:
  $$t_{\text{theory}}^* = \frac{5}{5 + 100} = \frac{1}{21} \approx 0.0476 \;(4.76\%)$$
  Trong thực nghiệm trên $\mathcal{D}_{\text{val}}$, ta tối thiểu hóa tổng thiệt hại rời rạc:
  $$\text{TotalCost}(t) = C_{\text{FN}} \sum_{i \in \mathcal{D}_{\text{val}}} \mathbb{I}(\hat{p}_i < t \land y_i = 1) + C_{\text{FP}} \sum_{i \in \mathcal{D}_{\text{val}}} \mathbb{I}(\hat{p}_i \ge t \land y_i = 0)$$
  Nghiệm thực nghiệm thu được cho mô hình mặc định (`Stacking Ensemble`) là **`t_approve = 0.0473` (4,73%)**, khớp rất sát với nghiệm lý thuyết $4.76\%$, chứng tỏ `IsotonicRegression` đã hiệu chỉnh xác suất rất tốt. Vùng thẩm định thủ công được xác định bằng:
  $$t_{\text{reject}} = \min(3\,t_{\text{approve}},\, 0.99) = 0.1419 \;(14.19\%)$$
  tạo nên 3 vùng: `APPROVE` ($\hat{p} < 0.0473$), `REVIEW` ($0.0473 \le \hat{p} < 0.1419$) và `REJECT` ($\hat{p} \ge 0.1419$).

### 4.3. Lý thuyết Trò chơi Hợp tác: Giá trị Shapley & SHAP (Lundberg & Lee, 2017)

Để giải thích đóng góp của từng đặc trưng $j \in F = \{1, \dots, d\}$ vào dự đoán của mô hình $f(x)$ tại hồ sơ $x$, **SHAP** áp dụng **Giá trị Shapley** (Shapley, 1953) coi mỗi đặc trưng như một người chơi trong liên minh $S \subseteq F \setminus \{j\}$:
$$\phi_j(f, x) = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(|F| - |S| - 1)!}{|F|!} \big[v_x(S \cup \{j\}) - v_x(S)\big]$$
với hàm giá trị kỳ vọng có điều kiện $v_x(S) = \mathbb{E}[f(X) \mid X_S = x_S]$.

- **Định lý (Tính duy nhất của phân bổ SHAP — Lundberg & Lee, 2017)**:
  Trong lớp các mô hình giải thích cộng tính $g(z') = \phi_0 + \sum_{j=1}^{|F|} \phi_j z'_j$, $\phi_j(f, x)$ cho bởi công thức Shapley là **nghiệm duy nhất** thỏa mãn đồng thời 4 tiên đề:
  1. **Local Accuracy (Efficiency)**: $f(x) = \phi_0 + \sum_{j=1}^{|F|} \phi_j(f, x)$ (tổng các đóng góp bằng đúng chênh lệch giữa dự đoán tại $x$ và giá trị kỳ vọng nền $\phi_0 = \mathbb{E}[f(X)]$).
  2. **Missingness**: Nếu đặc trưng $j$ vắng mặt ($z'_j = 0$) thì $\phi_j = 0$.
  3. **Symmetry**: Hai đặc trưng có đóng góp biên như nhau trong mọi liên minh $S$ có $\phi_j = \phi_k$.
  4. **Consistency (Monotonicity)**: Nếu mô hình thay đổi làm đóng góp biên của đặc trưng $j$ tăng hoặc giữ nguyên ở mọi liên minh $S$, thì $\phi_j$ không giảm.

- **Mệnh đề (Hệ quả cho mô hình tuyến tính & Thuật toán TreeSHAP)**:
  - Với mô hình tuyến tính $f(z) = w^\top z + b$ trên các biến độc lập đã chuẩn hóa có $\mathbb{E}[Z_j] = 0$, giá trị Shapley rút gọn thành $\phi_j = w_j z_j$ (đây chính là công thức được cài đặt trong `_shap_values_for_row` của `main.py` cho *Logistic Regression*, sau đó hiển thị kèm giá trị gốc từ `_display_frame`).
  - Với cây quyết định, thuật toán **TreeSHAP** tính chính xác toàn bộ tổng tổ hợp $2^{|F|}$ trong thời gian đa thức $O(T L D^2)$ ($T$ cây, $L$ lá tối đa, $D$ độ sâu tối đa). Với hai mô hình gộp (`Stacking Ensemble` và `CreditHybridNet`), hệ thống dùng **TreeSHAP xấp xỉ** trên thành phần `XGBoost` bên trong để đảm bảo phản hồi thời gian thực.

---

## 5. Các thước đo đánh giá, Kiểm định Bootstrap và Kết quả thực nghiệm

### 5.1. Định nghĩa toán học các thước đo trên tập Test ($\mathcal{D}_{\text{test}}$, $N = 22.500$)

1. **ROC-AUC và Mệnh đề tương đương Mann–Whitney U**:
   Với điểm rủi ro $s(x)$, xét đường cong $(\text{FPR}(t), \text{TPR}(t))$ khi quét ngưỡng $t$:
   $$\text{TPR}(t) = \frac{\text{TP}(t)}{\text{TP}(t) + \text{FN}(t)}, \qquad \text{FPR}(t) = \frac{\text{FP}(t)}{\text{FP}(t) + \text{TN}(t)}, \qquad \text{ROC-AUC} = \int_{0}^{1} \text{TPR}(\text{FPR}^{-1}(u))\,du$$
   - **Mệnh đề**: $\text{ROC-AUC}$ bằng xác suất mô hình xếp điểm một hồ sơ vỡ nợ ngẫu nhiên $X^+$ cao hơn một hồ sơ trả tốt ngẫu nhiên $X^-$ (tương đương thống kê Mann–Whitney U chuẩn hóa):
     $$\text{ROC-AUC} = \mathbb{P}\big(s(X^+) > s(X^-)\big) + \frac{1}{2}\mathbb{P}\big(s(X^+) = s(X^-)\big)$$

2. **PR-AUC (Average Precision)**:
   Phản ánh độ chính xác trên lớp thiểu số (vỡ nợ) khi mất cân bằng nặng; mức cơ sở ngẫu nhiên bằng $\pi \approx 0.0668$:
   $$\text{PR-AUC} = \text{AP} = \sum_{n} (R_n - R_{n-1}) P_n, \qquad P_n = \frac{\text{TP}_n}{\text{TP}_n + \text{FP}_n}, \quad R_n = \frac{\text{TP}_n}{\text{TP}_n + \text{FN}_n}$$

3. **Thống kê Kolmogorov–Smirnov (KS)**:
   Đo khoảng cách cực đại giữa hàm phân phối tích lũy điểm của nhóm tốt $F_0(t)$ và nhóm vỡ nợ $F_1(t)$:
   $$\text{KS} = \sup_{t \in \mathbb{R}} \big|F_1(t) - F_0(t)\big| = \max_{t} \big|\text{TPR}(t) - \text{FPR}(t)\big|$$

4. **Recall@20%**:
   Sắp xếp giảm dần $N$ hồ sơ theo điểm rủi ro $\pi(1), \dots, \pi(N)$ và chọn $k = \lfloor 0.2 N \rfloor$ hồ sơ rủi ro cao nhất:
   $$\text{Recall@20\%} = \frac{\sum_{i=1}^{k} y_{\pi(i)}}{\sum_{i=1}^{N} y_i}$$

5. **Kiểm định Khoảng tin cậy & So sánh cặp bằng Paired Percentile Bootstrap ($B = 500$)**:
   Ở mỗi vòng $b = 1, \dots, 500$, lấy mẫu ngẫu nhiên **có hoàn lại** đúng $N = 22.500$ chỉ số từ $\mathcal{D}_{\text{test}}$ (dùng chung một tập chỉ số cho mọi mô hình để giảm phương sai so sánh cặp). Khoảng tin cậy 95% của thước đo $\theta_m$ và hiệu số giữa `CreditHybridNet` ($A$) với mô hình $B$ là:
   $$\text{CI}_{95\%}(\theta_m) = \big[\theta_{m,(2.5\%)}^*,\, \theta_{m,(97.5\%)}^*\big], \qquad \Delta^{(b)} = \theta_A^{*(b)} - \theta_B^{*(b)}, \qquad \text{CI}_{95\%}(\Delta) = \big[\Delta_{(2.5\%)}^*,\, \Delta_{(97.5\%)}^*\big]$$
   Chênh lệch có ý nghĩa thống kê ở mức $\alpha = 0.05$ khi và chỉ khi $0 \notin \text{CI}_{95\%}(\Delta)$.

### 5.2. Thí nghiệm Ablation cho `CreditHybridNet` (chọn thiết kế trên Validation)

| Biến thể Ablation | Val PR-AUC | Test ROC-AUC | Test PR-AUC | Ghi chú |
|---|---:|---:|---:|---|
| **`Hybrid + 3 đặc trưng tài chính (đầy đủ)`** | **0.3999** | 0.8661 | 0.4019 | **Được chọn theo Val PR-AUC** |
| `Hybrid không có 3 đặc trưng tài chính` | 0.3992 | 0.8662 | 0.4024 | Bỏ `DomainFeatureTransformer` |
| `XGBoost + 3 đặc trưng tài chính` | 0.4002 | 0.8658 | 0.3992 | Cải thiện Val PR-AUC so với XGBoost gốc |
| `XGBoost (không có đặc trưng mới)` | 0.3972 | 0.8657 | 0.3989 | Mô hình đơn lẻ cơ sở |

**Nhận xét Ablation**: Việc bổ sung 3 đặc trưng tài chính giúp cải thiện `Val PR-AUC` cho cả `XGBoost` đơn lẻ (`0.3972 → 0.4002`) và kiến trúc Hybrid (`0.3992 → 0.3999`), nên biến thể đầy đủ được chọn một cách khách quan từ tập Validation. Trên tập Test, chênh lệch giữa có và không có 3 đặc trưng ở mô hình gộp là rất nhỏ (`0.4019` so với `0.4024`), cho thấy tổ hợp 3 họ GBDT sâu đã tự học được phần lớn tương tác phi tuyến từ 13 biến gốc.

### 5.3. Bảng đối chứng trên tập Test (22.500 hồ sơ, Bootstrap 500 lần cho KTC 95%)

| Mô hình | Nhóm | Val PR-AUC | Test ROC-AUC [KTC 95%] | Test PR-AUC [KTC 95%] | KS | Recall@20% | Chi phí |
|---|---|---:|---|---|---:|---:|---:|
| **CatBoost** | GBDT hiện đại | 0.3995 | 0.8663 [0.8567–0.8767] | **0.4027** [0.3754–0.4287] | 0.5756 | 73.1% | 53,140 |
| **Stacking Ensemble** *(mặc định)* | Ensemble | **0.4002** | **0.8664** [0.8568–0.8768] | 0.4020 [0.3748–0.4302] | 0.5776 | 73.3% | 53,025 |
| **`CreditHybridNet` (Đề xuất)** | Đề xuất | 0.3999 | 0.8661 [0.8567–0.8765] | 0.4019 [0.3755–0.4296] | 0.5755 | 73.5% | 53,255 |
| **LightGBM** | GBDT hiện đại | 0.3992 | 0.8650 [0.8555–0.8752] | 0.4007 [0.3745–0.4290] | 0.5764 | **73.5%** | **52,215** |
| **XGBoost (Tuned)** | GBDT hiện đại | 0.3972 | 0.8657 [0.8560–0.8760] | 0.3989 [0.3715–0.4274] | **0.5783** | 72.9% | 53,015 |
| Random Forest | Baseline | 0.3913 | 0.8592 [0.8494–0.8700] | 0.3893 [0.3622–0.4162] | 0.5690 | 72.4% | 54,835 |
| Logistic Regression | Baseline | 0.3728 | 0.8493 [0.8389–0.8600] | 0.3788 [0.3544–0.4052] | 0.5406 | 69.3% | 58,065 |
| Decision Tree | Baseline | 0.3652 | 0.8520 [0.8416–0.8636] | 0.3661 [0.3401–0.3936] | 0.5557 | 71.3% | 55,690 |

### 5.4. Kết quả kiểm định cặp & Phân tích chi phí
- **So với cả 3 mô hình Baseline**: $0 \notin \text{CI}_{95\%}(\Delta)$ ở cả $\text{PR-AUC}$ lẫn $\text{ROC-AUC}$ (có ý nghĩa thống kê ở mức 95%):
  - Hơn `Logistic Regression`: $\Delta\text{PR-AUC} \in [+0.0114, +0.0337]$, $\Delta\text{ROC-AUC} \in [+0.0127, +0.0209]$.
  - Hơn `Decision Tree`: $\Delta\text{PR-AUC} \in [+0.0255, +0.0460]$, $\Delta\text{ROC-AUC} \in [+0.0101, +0.0179]$.
  - Hơn `Random Forest`: $\Delta\text{PR-AUC} \in [+0.0055, +0.0196]$, $\Delta\text{ROC-AUC} \in [+0.0046, +0.0094]$.
- **So với nhóm GBDT hiện đại & Stacking Ensemble**: Tất cả khoảng tin cậy 95% của $\Delta$ đều chứa $0$ (ví dụ so với `Stacking Ensemble`: $\Delta\text{PR-AUC} \in [-0.0032, +0.0030]$; so với `XGBoost`: $\Delta\text{PR-AUC} \in [-0.0008, +0.0069]$). Như vậy, **5 mô hình dẫn đầu đạt hiệu năng tương đương nhau về mặt thống kê** quanh trần ~`0.865–0.866` ROC-AUC của tập dữ liệu 10 đặc trưng này. Điểm giá trị thêm của `CreditHybridNet` là cung cấp trực tiếp các biến tài chính dễ diễn giải nghiệp vụ và tỷ lệ đẩy vào vùng `REVIEW` gọn hơn (`16,34%` so với `21,36%` của `Stacking Ensemble`).
- **Phân tích chi phí và giả định**: So với hai chiến lược ngây thơ **Duyệt tất cả** (`150,400`) và **Từ chối tất cả** (`104,980`), mô hình mặc định (`Stacking Ensemble`) đưa chi phí xuống **`53,025`** (giảm **49,5%**). Lưu ý: con số này tính tại ngưỡng nhị phân $t_{\text{approve}}$ (coi mọi hồ sơ có $\hat{p} \ge t_{\text{approve}}$, kể cả vùng `REVIEW`, như bị từ chối khi chưa có quyết định của con người), chưa cộng chi phí nhân sự thẩm định và tỷ lệ `100 : 5` là giả định mô phỏng.

![Hình 1: Đường cong ROC và Precision-Recall trên tập Validation](outputs/roc_pr_validation.png)

![Hình 2: Biểu đồ Calibration trên tập Test](outputs/calibration_test.png)

![Hình 3: Giải thích mức độ ảnh hưởng các đặc trưng bằng SHAP](outputs/shap_summary.png)

---

## 6. Kiến trúc triển khai Web / API / SQLite / Docker

```mermaid
flowchart LR
    UI["Giao diện Web (static/index.html)"] -->|"POST /predict"| API["FastAPI Server (main.py)"]
    API -->|"Tiền xử lý"| PREP["preprocessing.py"]
    PREP -->|"Dự đoán & Calibration"| PKL["credit_model.pkl (8 mô hình)"]
    PKL -->|"Giải thích rủi ro"| SHAP["TreeSHAP / Đóng góp tuyến tính"]
    API -->|"Lưu lịch sử & hàng chờ REVIEW"| DB["SQLite (outputs/history.db)"]
    UI -->|"GET /reviews, POST /reviews/{id}"| API
    UI -->|"GET /history, GET /comparison"| API
```

- **Backend (`main.py`)**: FastAPI nạp model một lần qua `lifespan`, kiểm tra dữ liệu bằng `Pydantic`, trả kèm `explanationMethod` nêu rõ phương pháp giải thích của từng mô hình.
- **Lưu trữ & Quy trình `REVIEW` (`SQLite`)**: Lưu tự động mọi lượt chấm vào `outputs/history.db`; các hồ sơ `REVIEW` chuyển vào trạng thái `PENDING_REVIEW` để cán bộ tín dụng nhập tên, ghi chú thẩm định và chốt `APPROVED_MANUAL` / `REJECTED_MANUAL`.
- **Docker (`Dockerfile`)**: Đóng gói trên `python:3.11-slim` (cài `libgomp1` cho LightGBM), gắn volume `-v ${PWD}/outputs:/app/outputs` để lưu bền vững dữ liệu SQLite.

---

## 7. Hạn chế và Hướng phát triển

1. **Hạn chế hiện tại**:
   - Thử nghiệm mới thực hiện trên **1 lần chia dữ liệu cố định (`SEED = 42`)** của bộ dữ liệu Mỹ năm 2011; cần kiểm chứng thêm bằng Repeated Stratified K-Fold và dữ liệu tín dụng gần đây hơn trước khi áp dụng thực tế.
   - Giải thích SHAP cho mô hình Ensemble hiện là xấp xỉ qua thành phần `XGBoost`.
   - Hàm chi phí chưa mô hình hóa riêng chi phí nhân sự thẩm định vùng `REVIEW` và sự phụ thuộc của thiệt hại vào quy mô từng khoản vay (*Exposure at Default*).
2. **Hướng phát triển**:
   - Thử nghiệm nhóm *Tabular Foundation Models* (`TabPFN v2`, `TabICL`) trên các phân khúc danh mục ít dữ liệu.
   - Bổ sung theo dõi dịch chuyển phân phối (*Population Stability Index — PSI*) và cơ chế học lại từ kết quả thẩm định thực tế.

---

## Tài liệu tham khảo
1. Baesens, B., Goethals, A., Lessmann, S., et al. (05/2026). *Tabular Foundation Models for Credit Risk Prediction: A Dedicated Review and Empirical Comparison*. arXiv:2605.18147.
2. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
3. Elkan, C. (2001). *The Foundations of Cost-Sensitive Learning*. IJCAI.
4. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
5. Shapley, L. S. (1953). *A Value for n-Person Games*. Contributions to the Theory of Games.
6. *Advanced User Credit Risk Prediction Model using LightGBM, XGBoost and Tabnet with SMOTEENN* (08/2024). arXiv:2408.03497.
7. Kaggle Competition (2011). *Give Me Some Credit*.
