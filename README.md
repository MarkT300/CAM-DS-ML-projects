# Applied Data Science & Machine Learning Portfolio

A collection of five end-to-end data science and machine learning notebooks covering time-series forecasting, natural language processing (NLP), unsupervised anomaly detection, supervised classification, and customer segmentation.

---

## Repository Overview

| # | Domain / Project | Primary Techniques | Core Libraries |
| :--- | :--- | :--- | :--- |
| 1 | **Retail Book Sales Forecasting** (`Sales_Demand_Forecasting_Time_Series.ipynb`) | SARIMA, XGBoost (Lag & `sktime`), Hybrid ARIMA-XGBoost | `pmdarima`, `xgboost`, `sktime`, `hyperopt` |
| 2 | **Gym Review NLP & Topic Modeling** (`Topic_Project_NLP_PureGym.ipynb`) | BERTopic, Gensim LDA, BERT Emotion Classification, Local LLM Synthesis | `bertopic`, `transformers`, `gensim`, `ollama` |
| 3 | **Ship Engine Anomaly Detection** *(Notebook 3)* | IQR Baseline, One-Class SVM, Isolation Forest, PCA | `scikit-learn`, `matplotlib-venn`, `seaborn` |
| 4 | **Student Retention & Dropout Prediction** *(Notebook 4)* | Phased Modeling, XGBoost, Keras MLPs, SHAP Explainability | `xgboost`, `tensorflow`/`keras`, `shap` |
| 5 | **E-Commerce Customer Segmentation** *(Notebook 5)* | RFM Feature Engineering, K-Means, Hierarchical Clustering, PCA & t-SNE | `scikit-learn`, `scipy`, `pandas` |

---

## Project Details

### 1. Retail Book Sales Demand Forecasting
* **File:** `Sales_Demand_Forecasting_Time_Series.ipynb`
* **Objective:** Preprocess Nielsen BookScan Point-of-Sale (POS) transaction records and compare classical statistical, machine learning, and hybrid time-series forecasting models across weekly and monthly horizons.
* **Workflow:**
  1. Ingests multi-worksheet Excel catalogs and POS timelines, standardizing book categories via regex (`standardize_category`).
  2. Resamples sales into uniform weekly (`'W'`) and monthly (`'ME'`) series with zero-imputation, followed by ADF stationarity and ACF/PACF diagnostics.
  3. Fits seasonal ARIMA baselines (`m=52` via `auto_arima`), 12-week lookback `XGBRegressor` models tuned with Hyperopt TPE, `sktime` `TransformedTargetForecaster` pipelines, and sequential ARIMA-residual XGBoost hybrids.
  4. Evaluates out-of-sample performance over a 32-week (8-month) test horizon and caches `.pkl` model checkpoints via `joblib`.
* **Data & Dependencies:** Requires Google Drive mounted at `/content/gdrive` with `ISBN List.xlsx` and `UK Weekly Trended Timeline from 200101_202429.xlsx`. Uses `pmdarima`, `xgboost`, `sktime`, `hyperopt`, `statsmodels`, `joblib`, and `openpyxl`.

---

### 2. Customer Feedback NLP & Topic Modeling (PureGym)
* **File:** `Topic_Project_NLP_PureGym.ipynb`
* **Objective:** Extract operational pain points, emotional distributions, and executive recommendations from 12 months of Google and Trustpilot customer reviews across UK gym locations.
* **Workflow:**
  1. Downloads multi-channel review spreadsheets and standardizes location names using `difflib.get_close_matches` (`0.75` similarity threshold) to fix typos without merging distinct clubs.
  2. Cleans text via NLTK tokenization/stopword removal and isolates negative sentiment (`Score < 3`).
  3. Extracts thematic clusters using **BERTopic** (with custom cosine distance handling) alongside a 10-topic **Gensim LDA** model (`pyLDAvis`) for cross-validation.
  4. Classifies review emotions (`Anger`, `Sadness`, `Joy`, `Fear`, `Love`, `Surprise`) via `bhadresh-savani/bert-base-uncased-emotion` and runs a local **Ollama** (`phi4-mini`) server to synthesize 1,000 1-star reviews into executive recommendations.
* **Data & Dependencies:** Pulls `.xlsx` exports directly from Google Sheets endpoints. Best run on a GPU runtime (e.g., NVIDIA L4) with `bertopic`, `transformers`, `gensim`, `pyLDAvis`, `nltk`, `wordcloud`, and local `ollama` CLI.

---

### 3. Ship Engine Sensor Anomaly Detection
* **File:** *Ship Engine Anomaly Detection Notebook* *(Note: rename file in repo if currently untitled)*
* **Objective:** Detect abnormal operating states across 19,535 ship engine sensor readings using univariate statistical thresholds and multivariate unsupervised algorithms.
* **Workflow:**
  1. Loads 6 continuous engine parameters (`Engine rpm`, `Lub oil pressure`, `Fuel pressure`, `Coolant pressure`, `lub oil temp`, `Coolant temp`) and conducts distribution/Spearman correlation EDA.
  2. Establishes a univariate Interquartile Range (IQR) baseline, flagging rows with $\ge 2$ out-of-bounds features (~2.16% anomaly rate).
  3. Normalizes features with `StandardScaler` and grid-searches RBF-kernel **One-Class SVM** (`nu`, `gamma`) and **Isolation Forest** (`contamination`) targeting a 1%–5% anomaly rate.
  4. Projects the 6D feature space into 2D via **PCA** and maps model consensus using 2-way Venn diagrams (`venn2`).
* **Data & Dependencies:** Fetches `engine.csv` directly from GitHub (`fourthrevlxd/cam_dsb`). Uses `scikit-learn`, `pandas`, `numpy`, `seaborn`, and `matplotlib-venn`.

---

### 4. Multi-Stage Student Retention & Dropout Prediction
* **File:** *Student Dropout Prediction Notebook* *(Note: rename file in repo if currently untitled)*
* **Objective:** Predict student course completion (`1`) versus dropout (`0`) across three progressive institutional checkpoints while preventing data leakage.
* **Workflow:**
  1. Cleans raw student records, computes continuous `Age` relative to `2025-12-31`, and drops high-cardinality (`>200` states) and sparse (`>50%` missing) features.
  2. Structures training across three temporal stages: **Stage 1** (demographics/course metadata), **Stage 2** (+ authorized/unauthorized absences), and **Stage 3** (+ module assessment counts and pass/fail metrics).
  3. Uses stratified train/validation/test splits (`80/20`, then `90/10`) to handle the ~15% minority dropout class, fitting `OneHotEncoder` strictly on training folds.
  4. Compares `GridSearchCV`-tuned **XGBoost** classifiers against **Keras/TensorFlow** MLPs (with Dropout and Early Stopping), evaluating ROC-AUC, Precision, Recall, F1, and **SHAP** waterfall feature attributions.
* **Data & Dependencies:** Loads three stage-specific datasets via Google Drive links. Uses `xgboost`, `tensorflow`, `keras`, `shap`, and `scikit-learn`.

---

### 5. E-Commerce Customer Segmentation
* **File:** *Customer Segmentation Notebook* *(Note: currently saved as `ship_engine_anomaly_detection.ipynb` — rename to `customer_segmentation.ipynb` to avoid collision with Project 3)*
* **Objective:** Segment e-commerce customers into actionable behavioral cohorts using transactional order histories.
* **Workflow:**
  1. Ingests `951,669` order records from `CUSTOMERS_CLEAN.zip` and removes duplicate entries.
  2. Engineers customer-level behavioral features relative to `2017-01-20`: **Recency**, **Frequency**, **Customer Lifetime Value (CLV)**, **Average Unit Cost**, and **Customer Age**.
  3. Filters extreme outliers via IQR bounds and standardizes variables using `StandardScaler`.
  4. Determines optimal cluster count ($k=5$) via Elbow curves, Silhouette coefficients, and average-linkage Hierarchical Dendrograms (on a 20k sample), then fits **K-Means** and visualizes segments in 2D with **PCA** (67% variance explained) and **t-SNE** (perplexities `5`–`45`).
* **Data & Dependencies:** Fetches `CUSTOMERS_CLEAN.zip` via GitHub raw URL. Uses `scikit-learn`, `scipy`, `pandas`, `numpy`, `matplotlib`, and `seaborn`.

---

## Quickstart & Environment Setup

1. **Clone the repository** and open any `.ipynb` file in **Google Colab** or **JupyterLab**.
2. **Install notebook-specific dependencies** (uncomment/run the top setup cell in each notebook):
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn scipy openpyxl joblib
   pip install pmdarima xgboost sktime hyperopt lightgbm keras-tuner
   pip install bertopic transformers gensim pyLDAvis nltk wordcloud
   pip install tensorflow shap matplotlib-venn
