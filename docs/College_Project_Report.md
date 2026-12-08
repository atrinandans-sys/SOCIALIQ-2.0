# SOCIALIQ – AI-Powered Social Media Analytics System

**Final Year Project Report**
Department of Computer Engineering / Information Technology
Academic Year: ____________   Guide: ____________________   Team: ____________________

> Diagrams are written in Mermaid. They render automatically in GitHub, GitLab, VS Code (with a Mermaid extension) and <https://mermaid.live>. Export them as PNG for printing.

---

## 1. Project Abstract

Social media platforms generate large volumes of performance data (likes, comments, shares, views and follower counts), yet most creators and small businesses only look at raw totals. SOCIALIQ is a Python web application that converts such data into decisions. It ingests Instagram, YouTube and Facebook exports in CSV or Excel form, validates and cleans them, and stores them in SQLite. It then computes engagement KPIs, compares platforms, classifies comment sentiment as Positive, Neutral or Negative, predicts post engagement with Random Forest and Linear Regression models, segments the audience with K-Means clustering, and produces prioritised recommendations on posting times, content formats, categories and captions. The results are presented in a Streamlit dashboard with dark and light themes, interactive Plotly charts and KPI cards. Live data is retrieved only through official platform APIs and only with the user's credentials; the bundled datasets are clearly labelled synthetic samples. On the evaluation dataset of 897 cleaned posts and 2,199 comments the Random Forest model reached R² = 0.697 on the hold-out set, the sentiment classifier agreed with reference labels for 90.5% of comments, and the recommendation engine identified a Sunday 19:00 posting slot and reel-format content as the strongest levers. The system is modular, tested with 29 automated tests, and is designed to run on a standard Windows laptop with provided batch launchers.

**Keywords:** social media analytics, sentiment analysis, engagement prediction, Random Forest, K-Means, Streamlit, recommendation system.

---

## 2. Introduction

Creators, marketing teams and student organisations publish content on several platforms at once. Each platform reports its own numbers in its own format, and the questions that matter (*When should I post? Which format works? Are people reacting positively? Is my audience growing?*) require combining these numbers, cleaning them and comparing them over time. Spreadsheets can do this for small datasets, but they do not scale well, they do not provide predictive or clustering techniques, and they require manual effort every time new data arrives.

Data science offers a more systematic approach. Data pipelines standardise and clean records; statistical summaries describe performance; natural language processing extracts opinion from comments; supervised regression estimates engagement for planned posts; and unsupervised clustering reveals natural audience segments. SOCIALIQ integrates these steps into one application with a graphical interface so that a non-programmer can use them.

## 3. Problem Statement

Social media managers need to decide what to publish, when and in what format, using historical performance data that is fragmented across platforms, noisy (duplicates, missing values, invalid entries) and rarely analysed beyond simple totals. Existing tools are either expensive commercial suites or single-platform dashboards that do not expose the underlying models. There is a need for an affordable, transparent, self-hosted system that:

1. accepts data from several platforms and cleans it automatically,
2. measures and compares performance,
3. understands audience sentiment,
4. predicts engagement and segments the audience, and
5. explains what to do next in plain language.

## 4. Objectives

1. Build a modular Python system with separate data, backend, machine-learning, database and frontend layers.
2. Implement validated CSV and Excel upload with duplicate removal, missing-value imputation and type correction.
3. Compute engagement KPIs, follower growth, platform comparisons and top-performing posts.
4. Classify comments as Positive, Neutral or Negative and visualise distribution and trends.
5. Train and evaluate Random Forest and Linear Regression models for engagement prediction.
6. Segment the audience with K-Means and select k objectively.
7. Generate actionable recommendations for posting time, content format, category and captions.
8. Provide a responsive Streamlit dashboard with dark and light themes.
9. Persist datasets, processed records and results in SQLite.
10. Use only official APIs with user-supplied credentials, and never generate fake live data.

## 5. Literature Survey

**Sentiment analysis of social text.** Opinion mining has been surveyed extensively. Liu [1] defines the task as classifying opinions and their targets, and Pozzi et al. [2] discuss the particular difficulties of social media text: short length, slang, emoticons, sarcasm and informal spelling. Two families of methods dominate. Lexicon-based methods score text by summing the polarity of known words; VADER [3] is a well-known rule-based model tuned for social media, including emoticons and intensifiers. Machine-learning methods train classifiers on labelled examples. TextBlob [4], which SOCIALIQ uses, provides a pattern-based polarity lexicon with intensifier and negation handling, and it is simple enough to be explained in a viva.

**Engagement prediction.** Regression models have been used to estimate post engagement from content and timing features. Random Forests [5] are an ensemble of decision trees that averages many bootstrapped trees; they capture non-linear interactions (for example, a post performing well only at certain hours) and provide feature importance. Linear regression is the interpretable baseline. Comparing a flexible model against a simple baseline on held-out data is standard practice.

**Audience segmentation.** K-Means [6] partitions observations into k clusters by minimising within-cluster variance. Choosing k is a known problem; the elbow method inspects inertia, and the silhouette coefficient [7] measures how well each point fits its own cluster compared with the nearest other cluster. SOCIALIQ reports both.

**Tools.** Scikit-learn [8] provides the learning algorithms, pandas [9] and NumPy [10] the data handling, Matplotlib [11] and Plotly [12] the visualisation, and Streamlit [13] the interactive interface. NLTK [14] supplies the natural-language toolkit used for stop-word handling. SQLite [15] provides an embedded, zero-configuration relational database that suits single-user applications.

**Platform data access.** Each platform offers official APIs with terms of use and authentication requirements, for example the YouTube Data API v3 [16] and the Instagram and Facebook Graph APIs [17]. A responsible analytics tool must use them within those terms.

*Note to student: add 3–5 IEEE or Springer papers from your own literature search on sentiment analysis and engagement prediction, and cite them in the same numbered style.*

## 6. Existing System

Current options fall into three groups. Native analytics dashboards (Instagram Insights, YouTube Studio, Meta Business Suite) show platform-specific figures but do not combine platforms, do not classify sentiment across comments in bulk, and do not expose predictive models. Commercial social media management suites provide broader functions but are costly and opaque. Manual spreadsheet analysis is flexible but error-prone, slow to repeat and unable to segment or forecast without considerable effort.

**Limitations of the existing approach:** fragmented data; no cleaning or validation; no automated sentiment; no engagement prediction; recommendations, when offered, are generic rather than based on the user's own history.

## 7. Proposed System

SOCIALIQ addresses these limitations with an end-to-end pipeline:

- **Ingestion and validation.** Uploaded files are parsed, column names are normalised, required fields are checked and platform aliases (`ig`, `yt`, `fb`) are standardised.
- **Cleaning.** Exact and key-based duplicates are removed, unparseable dates are dropped, negative counts are nullified, missing numeric values are imputed by platform median, and a preprocessing report is shown to the user.
- **Storage.** Processed posts, comments, dataset metadata and analysis results are written to SQLite, so analyses survive restarts and can be reloaded.
- **Analytics and ML.** KPIs, comparisons, growth and trends are computed with pandas. Sentiment is scored with TextBlob. Random Forest and Linear Regression are trained on engineered features, evaluated on a hold-out set and by cross-validation. K-Means segments the audience with automatic k.
- **Recommendations.** A rule engine works on the computed statistics. Each recommendation states the evidence, a priority and a concrete action.
- **Presentation.** A Streamlit dashboard with eight pages, a sidebar, dark and light themes, KPI cards and interactive charts.

**Key design principles:** transparency (every recommendation shows its evidence), reproducibility (fixed random seeds), honesty about data provenance (synthetic data is labelled), and safety (no unauthorised scraping; API calls require credentials).

## 8. System Architecture

The system follows a layered architecture. The presentation layer (Streamlit) calls the service layer (backend, ML), which uses the persistence layer (SQLite). Utilities and configuration are shared.

```mermaid
flowchart TB
    subgraph Presentation["Presentation layer (frontend/)"]
        APP[app.py<br/>navigation, theme, dataset selectors]
        PAGES[pages.py<br/>8 dashboard pages]
        THEME[theme.py<br/>dark/light CSS, KPI cards, Plotly styling]
    end
    subgraph Service["Service layer"]
        LOADER[data_loader.py<br/>validate, clean, impute]
        ANALYTICS[analytics.py<br/>KPIs, growth, trends]
        SENT[sentiment.py<br/>TextBlob polarity]
        RECO[recommender.py<br/>rule-based insights]
        ML[ml/models.py<br/>RF, LR, K-Means]
        API[social_api.py<br/>official APIs, credential-gated]
    end
    subgraph Data["Data layer"]
        DB[(SQLite<br/>socialiq.db)]
        FILES[[Uploaded CSV / Excel]]
        SAMPLE[[Synthetic sample CSVs]]
    end
    subgraph External["External (optional, with credentials)"]
        OFFICIAL[(Official platform APIs)]
    end
    APP --> PAGES
    APP --> THEME
    PAGES --> THEME
    PAGES --> LOADER
    PAGES --> ANALYTICS
    PAGES --> SENT
    PAGES --> RECO
    PAGES --> ML
    PAGES --> API
    PAGES --> DB
    FILES --> LOADER
    SAMPLE --> LOADER
    LOADER --> DB
    DB --> APP
    RECO --> ANALYTICS
    RECO --> SENT
    API --> OFFICIAL
```

**Technology mapping:** Python 3.12 (runtime); Streamlit 1.67 (UI); pandas and NumPy (data); scikit-learn (ML); Matplotlib and Plotly (charts); TextBlob and NLTK (NLP); SQLite via the standard `sqlite3` module (persistence); Requests (official API calls).

## 9. Data Flow Diagram

### 9.1 Level 0 (context diagram)

```mermaid
flowchart LR
    U((Analyst / Creator))
    S[SOCIALIQ System]
    P[(Platform exports<br/>CSV / Excel)]
    O[(Official APIs<br/>optional)]
    U -- uploads datasets, selects analyses --> S
    P -- posts and comments --> S
    O -- account statistics --> S
    S -- dashboards, predictions, recommendations --> U
```

### 9.2 Level 1 (main processes)

```mermaid
flowchart TB
    A[1.0 Ingest & validate] --> B[2.0 Clean & preprocess]
    B --> C[(D1 Posts / Comments tables)]
    C --> D[3.0 Analytics & KPIs]
    C --> E[4.0 Sentiment analysis]
    C --> F[5.0 Machine learning]
    D --> G[6.0 Recommendation engine]
    E --> G
    F --> G
    F --> H[(D2 Analysis results)]
    G --> H
    D --> I[7.0 Dashboard rendering]
    E --> I
    F --> I
    G --> I
    C --> I
    H --> I
    J[(D3 Official API credentials<br/>environment variables)] --> K[8.0 Official API connector]
    K --> I
```

## 10. UML Diagrams

### 10.1 Use case diagram

```mermaid
flowchart LR
    Analyst([Analyst / Creator])
    Admin([Developer / Admin])
    subgraph SOCIALIQ
        UC1(Upload & validate dataset)
        UC2(Load synthetic sample)
        UC3(View KPIs & platform comparison)
        UC4(Explore engagement & growth)
        UC5(Analyse comment sentiment)
        UC6(Predict engagement)
        UC7(Segment audience)
        UC8(Get recommendations)
        UC9(Save / export results)
        UC10(Fetch official API stats)
        UC11(Run automated tests)
    end
    Analyst --> UC1
    Analyst --> UC2
    Analyst --> UC3
    Analyst --> UC4
    Analyst --> UC5
    Analyst --> UC6
    Analyst --> UC7
    Analyst --> UC8
    Analyst --> UC9
    Analyst --> UC10
    Admin --> UC11
```

### 10.2 Class diagram (principal classes)

```mermaid
classDiagram
    class DataLoader {
        +read_dataset(source, filename) DataFrame
        +validate_columns(df, required, kind)
        +prepare_posts(raw) tuple
        +prepare_comments(raw) tuple
    }
    class Analytics {
        +compute_kpis(df) dict
        +platform_comparison(df) DataFrame
        +follower_growth(df, freq) DataFrame
        +interactions_trend(df, freq) DataFrame
        +top_posts(df, n, by) DataFrame
    }
    class SentimentEngine {
        +polarity_score(text) float
        +analyze_comments(df) DataFrame
        +sentiment_distribution(df) DataFrame
        +sentiment_trend(df, freq) DataFrame
        +top_keywords(df, label, n) DataFrame
    }
    class MLModels {
        +train_engagement_models(df) dict
        +predict_engagement(models, scenario) dict
        +cluster_audience(df, k) dict
    }
    class Recommender {
        +best_posting_times(df, top_n) DataFrame
        +category_ranking(df, column) DataFrame
        +content_improvement_tips(df) list
        +generate_recommendations(posts, comments) list
    }
    class DBManager {
        +init_db()
        +save_dataset(name, kind, source, df) int
        +load_posts(id) DataFrame
        +load_comments(id) DataFrame
        +save_analysis(id, type, payload)
    }
    class SocialAPI {
        +credential_status() dict
        +fetch_account_stats(platform) dict
    }
    class Pages {
        +render_home(...)
        +render_platform_comparison(...)
        +render_engagement(...)
        +render_audience(...)
        +render_sentiment(...)
        +render_ml(...)
        +render_recommendations(...)
    }
    Pages ..> DataLoader
    Pages ..> Analytics
    Pages ..> SentimentEngine
    Pages ..> MLModels
    Pages ..> Recommender
    Pages ..> DBManager
    Pages ..> SocialAPI
    Recommender ..> Analytics
    Recommender ..> SentimentEngine
    DataLoader ..> DBManager
```

### 10.3 Sequence diagram (upload → analysis)

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit page
    participant DL as data_loader
    participant DB as db_manager (SQLite)
    participant ML as ml.models
    User->>UI: Upload posts CSV, click "Validate & save"
    UI->>DL: read_dataset(file)
    DL-->>UI: raw DataFrame (or DataValidationError)
    UI->>DL: prepare_posts(raw)
    DL-->>UI: clean DataFrame + preprocessing report
    UI->>DB: save_dataset(name, "posts", df)
    DB-->>UI: dataset_id
    UI-->>User: success message, report, sidebar updated
    User->>UI: Open "ML Prediction"
    UI->>DB: load_posts(dataset_id)
    DB-->>UI: posts DataFrame
    UI->>ML: train_engagement_models(posts)
    ML-->>UI: models, metrics, predictions, importance
    UI-->>User: KPI cards, charts, metrics table
    User->>UI: Click "Save model metrics"
    UI->>DB: save_analysis(dataset_id, "ml_metrics", metrics)
```

### 10.4 Activity diagram (data validation)

```mermaid
flowchart TD
    A([Upload file]) --> B{Extension CSV/XLSX/XLS?}
    B -- No --> E1[Show unsupported-type error] --> Z([End])
    B -- Yes --> C{File readable and non-empty?}
    C -- No --> E2[Show read error] --> Z
    C -- Yes --> D{Required columns present?}
    D -- No --> E3[Show missing-column error] --> Z
    D -- Yes --> F[Remove duplicates]
    F --> G[Parse dates, drop invalid]
    G --> H[Nullify negatives, impute missing]
    H --> I[Derive hour, weekday, interactions, ER]
    I --> J[(Save to SQLite)]
    J --> K[Show preprocessing report] --> Z
```

## 11. Database Design

SOCIALIQ uses four SQLite tables with a one-to-many relationship from `datasets` to the data tables.

```mermaid
erDiagram
    DATASETS ||--o{ POSTS : contains
    DATASETS ||--o{ COMMENTS : contains
    DATASETS ||--o{ ANALYSIS_RESULTS : produces
    DATASETS {
        INTEGER dataset_id PK
        TEXT name
        TEXT kind
        TEXT source
        INTEGER row_count
        TEXT created_at
    }
    POSTS {
        INTEGER id PK
        INTEGER dataset_id FK
        TEXT platform
        TEXT post_id
        TEXT post_date
        INTEGER post_hour
        TEXT day_of_week
        TEXT content_type
        TEXT category
        REAL caption_length
        REAL hashtags
        REAL likes
        REAL comments
        REAL shares
        REAL views
        REAL followers
        REAL total_interactions
        REAL engagement_rate
    }
    COMMENTS {
        INTEGER id PK
        INTEGER dataset_id FK
        TEXT platform
        TEXT post_id
        TEXT comment_date
        TEXT comment_text
        TEXT sentiment_label
        REAL sentiment_score
    }
    ANALYSIS_RESULTS {
        INTEGER result_id PK
        INTEGER dataset_id FK
        TEXT analysis_type
        TEXT payload
        TEXT created_at
    }
```

**Normalisation.** The schema is in third normal form: dataset metadata is stored once and referenced by foreign key; derived values (`total_interactions`, `engagement_rate`, `day_of_week`) are stored to avoid recomputation but are reproducible from the base counts.

**Integrity.** Foreign keys are enforced with `PRAGMA foreign_keys = ON`, and deleting a dataset cascades to its posts, comments and results. The `kind` column is restricted by a `CHECK` constraint. Indexes on `dataset_id` (and on `dataset_id, analysis_type`) keep lookups fast.

**Analysis results** are stored as JSON payloads, which allows metrics and recommendations of different shapes to share one table.

## 12. Implementation

The implementation follows the module structure in the README. The principal algorithms are summarised below.

**12.1 Engagement rate.**

ER = (likes + comments + shares) / followers × 100

Followers are the count at the time of posting, so the metric is comparable across time.

**12.2 Cleaning pipeline (`prepare_posts`).** The steps are: exact duplicate removal; duplicate `post_id` removal; platform normalisation; date parsing with invalid rows dropped; negative values converted to missing; imputation of missing numeric values with the per-platform median, falling back to the global median; clipping of followers to at least 1; categorical defaults; derivation of posting hour and weekday; and computation of interactions and engagement rate.

**12.3 Sentiment.** Each comment receives a polarity score in [−1, 1] from TextBlob. Labels are assigned with thresholds at ±0.05. If TextBlob is unavailable, a lexicon fallback computes (positive − negative) / (positive + negative) over a curated word list, so the application never fails because of a missing library.

**12.4 Engagement models.** Inputs are platform, content type, category and weekday (one-hot encoded), and posting hour, caption length, hashtag count, followers and a weekend flag (standardised). The target is engagement rate. Random Forest uses 200 trees, maximum depth 10 and at least two samples per leaf. Linear Regression is the baseline. An 80/20 split with random state 42 is used, plus 5-fold cross-validation on the full data.

**12.5 Evaluation metrics.**

- MAE = (1/n) Σ |yᵢ − ŷᵢ|
- RMSE = √((1/n) Σ (yᵢ − ŷᵢ)²)
- R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²

**12.6 Audience clustering.** Six features (likes, comments, shares, engagement rate, posting hour, followers) are standardised. K-Means (`n_init = 10`) is run for k = 2…6. The silhouette score for each k is computed and the maximum is selected unless the user fixes k. Segments are named by rank of average engagement.

**12.7 Recommendation engine.** The engine computes statistics and turns each into a recommendation with a priority:

- Best weekday/hour slot with at least four posts (average ER).
- Format and category uplift; priority is High when the best option beats the worst by 20% or more.
- Caption-length and hashtag-count buckets, each requiring at least three posts per bucket.
- Best platform by ER and slowest platform by monthly follower growth.
- Engagement trend: last three months against the previous three.
- Sentiment: a negative share of at least 25% triggers a response recommendation; a positive share of at least 50% triggers an amplification recommendation.

**12.8 Theming.** A `THEMES` dictionary defines the colour tokens for dark and light modes. The CSS is injected on each run, and Plotly figures use the matching template (`plotly_dark` or `plotly_white`) with transparent backgrounds.

**12.9 Error handling.** Expected errors inherit from `SocialIQError` and are displayed as friendly messages. Unexpected exceptions are logged with a traceback to `logs/socialiq.log` and a generic message is shown. SQLite errors are wrapped in `DatabaseError` and roll back the transaction.

**12.10 Official API connectors.** Each connector reads its credentials from environment variables and returns `CredentialError` if they are absent. HTTP and network failures are converted to user-readable `SocialIQError` messages. No simulated data is produced.

## 13. Testing

Testing was carried out at three levels: unit tests for each module, integration tests that run the database and the ML pipeline together, and end-to-end tests that drive the real Streamlit script.

| ID | Area | Test | Expected result | Status |
|---|---|---|---|---|
| T1 | Ingestion | Unsupported extension (`.txt`) | `DataValidationError` | Pass |
| T2 | Ingestion | Empty file | `DataValidationError` | Pass |
| T3 | Validation | Missing `likes` column | Error naming the column | Pass |
| T4 | Ingestion | Excel upload with spaced headers and aliases | Parsed and normalised | Pass |
| T5 | Cleaning | Duplicates, nulls, negatives, invalid dates | Removed or imputed; report counts correct | Pass |
| T6 | Comments | Empty comment strings | Removed and reported | Pass |
| T7 | Analytics | KPI totals and platform coverage | Totals reconcile | Pass |
| T8 | Analytics | Follower growth on sample | Non-decreasing growth per platform | Pass |
| T9 | Analytics | Top-N ordering | Descending by metric | Pass |
| T10 | Sentiment | Polarity direction on known phrases | Positive > 0, negative < 0 | Pass |
| T11 | Sentiment | Accuracy against reference labels | ≥ 80% agreement (achieved 90.5%) | Pass |
| T12 | Sentiment | Distribution sums to 100% | Within 0.2 points | Pass |
| T13 | ML | Both models train; metrics finite | MAE, RMSE, R² finite | Pass |
| T14 | ML | Random Forest R² on hold-out | > 0.3 (achieved 0.697) | Pass |
| T15 | ML | Predictions non-negative | ≥ 0 | Pass |
| T16 | ML | Training with fewer than 20 rows | `ModelError` | Pass |
| T17 | Clustering | Fixed k = 4 | Four segments | Pass |
| T18 | Clustering | Automatic k within range | 2 ≤ k ≤ 6 | Pass |
| T19 | Recommendations | Posting times ranked | Descending average ER | Pass |
| T20 | Recommendations | Required fields present and sorted by priority | Pass | Pass |
| T21 | Database | Save, load, list, analysis store, cascade delete | Round trip exact | Pass |
| T22 | Database | Invalid table name | Rejected | Pass |
| T23 | APIs | No credentials | Refused; status all false | Pass |
| T24 | UI | Streamlit app loads; sample data loads; all 8 pages render without exceptions | No exceptions | Pass |
| T25 | UI | Light theme toggle | Renders without exceptions | Pass |
| T26 | Runtime | `streamlit run app.py` starts; health endpoint | HTTP 200, `ok` | Pass |

**Result:** 29 automated tests passed in approximately 19 seconds (`python -m pytest`). Defects found during development and fixed: a deprecated rounding call on datetime columns (replaced with a numeric-only helper); duplicate recommendation titles for caption and hashtag tips (tips became structured topics); and an unstable posting-slot recommendation based on three posts (minimum raised to four).

**Manual testing** was performed on the dashboard covering each page, filter combination, dataset upload with a deliberately malformed file, deletion of a dataset, and the what-if predictor.

## 14. Results and Discussion

All results below were produced by the code in this repository on the bundled synthetic dataset (906 raw post rows, 2,200 raw comments; random seed 42). Because the data are synthetic, the findings demonstrate the pipeline and its behaviour; they are not claims about real audiences.

### 14.1 Data preparation

| Check | Count |
|---|---|
| Rows received | 906 |
| Exact duplicates removed | 6 |
| Invalid dates removed | 3 |
| Negative values nullified | 2 |
| Missing numeric values imputed | 82 |
| Clean rows stored | 897 |

Comments: 2,200 received, 1 duplicate removed, 2,199 stored.

### 14.2 Platform and content performance

| Platform | Posts | Total interactions | Avg engagement rate (%) |
|---|---|---|---|
| Instagram | 353 | 694,397 | 6.67 |
| YouTube | 269 | 928,764 | 4.91 |
| Facebook | 275 | 364,214 | 2.79 |

Across all posts, the average engagement rate was 4.95% and total interactions were 1,987,375. Reels (8.01%) and shorts (5.75% average, highest total interactions) outperformed static links (2.12%) and text posts (2.00%). Entertainment (5.72%) led the categories and Education (3.64%) trailed.

### 14.3 Machine-learning results

| Model | MAE | RMSE | R² (hold-out) | 5-fold CV R² (mean ± sd) |
|---|---|---|---|---|
| Random Forest | 1.220 | 1.672 | **0.697** | 0.666 ± 0.017 |
| Linear Regression | 1.394 | 1.873 | 0.620 | 0.615 ± 0.030 |

Training used 717 posts and testing used 180. The Random Forest outperformed the linear baseline on every metric and was more stable across folds. The gap confirms that engagement depends non-linearly on timing and format. The most important features were posting hour (0.290), the Facebook platform indicator (0.259), follower count (0.092), the reel format (0.075) and the long-video format (0.054).

### 14.4 Audience segmentation

Silhouette scores were 0.375 (k = 2), 0.316 (k = 3), 0.294 (k = 4), 0.298 (k = 5) and 0.309 (k = 6). The automatic selection therefore chose k = 2, which is the most cohesive partition. It separated 612 posts with an average engagement rate of 3.79% (named *Dormant*) from 285 posts averaging 7.45% (named *Viral Core*). The Viral Core posts had higher likes, comments and shares and were published slightly later in the day on average. The elbow curve decreased steadily without a clear bend, which is why the silhouette criterion was used as the main guide.

### 14.5 Sentiment analysis

| Reference ↓ / Predicted → | Negative | Neutral | Positive |
|---|---|---|---|
| Negative (565) | 473 | 92 | 0 |
| Neutral (697) | 0 | 697 | 0 |
| Positive (938) | 0 | 117 | 821 |

Overall agreement was **90.5%** (1,991 of 2,200). The classifier never confused positive with negative comments; its errors were all between a polar label and Neutral. On the cleaned data, the distribution was 37.3% Positive, 41.2% Neutral and 21.5% Negative.

*Limitation:* the reference labels were assigned by the generator, not by human annotators, so the agreement figure measures consistency with the template design rather than with real audience opinion. Human-labelled data would be needed for a real-world accuracy claim.

### 14.6 Recommendations generated

On the sample data the engine produced eight prioritised recommendations, including:

- **High:** publish on Sundays around 19:00 (average 8.55% across nine posts); prioritise reel formats (8.01% versus 2.00% for text posts, a 300% difference); prioritise Entertainment content.
- **Medium:** use very long captions (250+ characters, 6.37%); keep hashtags at 3–5 (5.22%); lean into Instagram (6.67% average); accelerate follower growth on YouTube (lowest monthly growth at 1.99%).
- **Low:** engagement is growing (+9.2% over the last three months compared with the previous three).

The posting-time recommendation requires at least four posts per slot. The top three slots were Sunday 19:00, Saturday 09:00 and Saturday 20:00, each with eight to nine posts, so the ranking rests on a reasonable sample.

### 14.7 Discussion

The results show that the pipeline performs its intended functions. Cleaning removed and repaired the deliberately injected defects. The predictive model captured non-linear structure better than the baseline. Sentiment classification was consistent with the reference labels, and the recommendations were directly traceable to the statistics that produced them, which makes them easy to verify in a viva.

The principal limitations are data-related. Synthetic data cannot establish real-world effects, the models are correlational, and the sentiment lexicon may miss sarcasm. These limitations are stated in the README and are addressed in the future scope.

## 15. Conclusion

SOCIALIQ demonstrates that a modest, well-structured Python application can turn raw social media exports into validated data, measured performance, sentiment insight, predictive estimates, audience segments and concrete recommendations. The modular design keeps business logic independent of the user interface, the 29 automated tests guard each layer, and the Streamlit dashboard makes the results accessible to non-programmers. The project meets its objectives: it ingests and cleans data, performs the requested analytics and machine learning, provides recommendations and a themed dashboard, persists data in SQLite, and uses official APIs only with user credentials.

## 16. Future Scope

1. **Real-time ingestion.** Schedule official API pulls (YouTube Data API v3, Instagram and Facebook Graph APIs) to refresh datasets automatically, subject to platform review and rate limits.
2. **Better language models.** Replace or complement the lexicon with a transformer-based classifier (for example a fine-tuned BERT model), add sarcasm detection, and support Hindi and other regional languages.
3. **Image and video analysis.** Extract features from thumbnails and frames with computer vision to relate visual attributes to engagement.
4. **Time-series forecasting.** Forecast follower counts and engagement with ARIMA or Prophet.
5. **Hyperparameter tuning and explainability.** Use grid or Bayesian search and SHAP values to explain individual predictions.
6. **Multi-user support.** Add authentication, roles and a PostgreSQL backend for team deployments.
7. **Automated reporting.** Generate scheduled PDF or Word reports with the document-generation skills of the platform.
8. **Mobile-first layout.** Refine the responsive design for phones and tablets.

## 17. References

1. B. Liu, *Sentiment Analysis and Opinion Mining*. San Rafael, CA, USA: Morgan & Claypool, 2012.
2. F. A. Pozzi, E. Fersini, E. Messina and B. Liu, *Sentiment Analysis in Social Networks*. Burlington, MA, USA: Morgan Kaufmann, 2016.
3. C. J. Hutto and E. Gilbert, "VADER: A parsimonious rule-based model for sentiment analysis of social media text," in *Proc. 8th Int. AAAI Conf. Weblogs and Social Media (ICWSM)*, 2014, pp. 216–225.
4. S. Loria, *TextBlob: Simplified Text Processing*. [Online]. Available: https://textblob.readthedocs.io
5. L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.
6. J. MacQueen, "Some methods for classification and analysis of multivariate observations," in *Proc. 5th Berkeley Symp. Math. Statistics and Probability*, 1967, vol. 1, pp. 281–297.
7. P. J. Rousseeuw, "Silhouettes: A graphical aid to the interpretation and validation of cluster analysis," *J. Computational and Applied Mathematics*, vol. 20, pp. 53–65, 1987.
8. F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
9. W. McKinney, "Data structures for statistical computing in Python," in *Proc. 9th Python in Science Conf.*, 2010, pp. 56–61.
10. C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.
11. J. D. Hunter, "Matplotlib: A 2D graphics environment," *Computing in Science & Engineering*, vol. 9, no. 3, pp. 90–95, 2007.
12. Plotly Technologies Inc., *Plotly Python Open Source Graphing Library*. [Online]. Available: https://plotly.com/python/
13. Streamlit Inc., *Streamlit Documentation*. [Online]. Available: https://docs.streamlit.io
14. S. Bird, E. Klein and E. Loper, *Natural Language Processing with Python*. Sebastopol, CA, USA: O'Reilly Media, 2009.
15. SQLite Consortium, *SQLite Documentation*. [Online]. Available: https://www.sqlite.org/docs.html
16. Google LLC, *YouTube Data API v3 Documentation*. [Online]. Available: https://developers.google.com/youtube/v3
17. Meta Platforms Inc., *Instagram Platform and Graph API Documentation*. [Online]. Available: https://developers.facebook.com/docs/instagram-api
