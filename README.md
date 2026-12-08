# SOCIALIQ 2.0 — Social Media Intelligence & ML Platform

![CI](https://github.com/atrinandans-sys/SOCIALIQ-2.0/actions/workflows/ci.yml/badge.svg?branch=main)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange)
![NLP](https://img.shields.io/badge/NLP-Text%20Analytics-purple)
![SQLite](https://img.shields.io/badge/Database-SQLite-blue)

A password-protected, local-first analytics platform for exploring social media performance, analyzing audience feedback, experimenting with engagement prediction and generating data-driven recommendations.

Developed as a B.Tech CSE (AI & ML) final-year portfolio project.

[Setup guide](docs/DEPLOYMENT.md) · [Architecture](docs/ARCHITECTURE.md) · [Portfolio and interview pack](docs/PORTFOLIO.md) · [CI workflow](https://github.com/atrinandans-sys/SOCIALIQ-2.0/actions)

## Key features

| Module | Capabilities |
| --- | --- |
| Data engineering | CSV/Excel ingestion, validation, cleaning, linkage audit and SQLite snapshots |
| Social media analytics | Instagram, Facebook and YouTube comparison, engagement trends and KPIs |
| Audience insights | K-Means segmentation |
| NLP | TextBlob sentiment, TF-IDF, NMF topics, optional pretrained RoBERTa sentiment and DistilRoBERTa emotion |
| Machine learning | Linear Regression, Ridge, Random Forest, Gradient Boosting, optional XGBoost, chronological evaluation and what-if analysis |
| Forecasting | Weekly recorded-interaction forecasts with baseline comparisons |
| Recommendations | Posting slots, content categories, formats, caption length and hashtag-count guidance |
| Intelligence workspace | Local rule-based assistant, filters, descriptive insights, Excel and optional PDF reports |
| Engineering | Password gate, automated tests, GitHub Actions and Docker Compose configuration |

## Dashboard screenshots

Illustrative demo outputs; not live platform metrics.

### Secure Login

![Secure Login](screenshots/secure-login.webp)

### Data Management

![Data Management](screenshots/data-management.webp)

### Home Dashboard

![Home Dashboard](screenshots/home-dashboard.webp)

### Platform Comparison

![Platform Comparison](screenshots/platform-comparison.webp)

### Engagement Analytics

![Engagement Analytics](screenshots/engagement-analytics.webp)

### Audience Insights

![Audience Insights](screenshots/audience-insights.webp)

### Sentiment Analysis

![Sentiment Analysis](screenshots/sentiment-analysis.webp)

### ML Prediction

![ML Prediction](screenshots/ml-prediction.webp)

### AI Recommendations

![AI Recommendations](screenshots/ai-recommendations.webp)

### NLP Intelligence

![NLP Intelligence](screenshots/nlp-intelligence.webp)

### Advanced ML Forecasting

![Advanced ML Forecasting](screenshots/advanced-ml-forecasting.webp)

### Intelligence Workspace

![Intelligence Workspace](screenshots/intelligence-workspace.webp)

## Architecture overview

```mermaid
flowchart TD
    A[CSV / Excel uploads] --> B[Validation and preprocessing]
    B --> C[SQLite dataset snapshots]
    C --> D[Analytics / NLP / ML]
    D --> E[Streamlit dashboard]
    D --> F[Recommendations and reports]
    G[Password gate] --> E
```

## Technology stack

Python 3.12 · Streamlit · Pandas · NumPy · scikit-learn · Plotly · Matplotlib · TextBlob · NLTK · SQLite · Requests · pytest. Optional: XGBoost, pretrained transformer models and PDF reporting dependencies.

## Quick start (Windows CMD)

```cmd
git clone https://github.com/atrinandans-sys/SOCIALIQ-2.0.git
cd SOCIALIQ-2.0
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

For a fresh installation, generate a private password hash and copy the example configuration:

```cmd
python scripts\generate_password_hash.py
copy .streamlit\secrets.toml.example .streamlit\secrets.toml
```

Set the generated hash in `.streamlit/secrets.toml` locally. Existing users can reuse their private configuration instead. Never commit this file.

```cmd
python -m streamlit run app.py
```

Open http://localhost:8501 and load the synthetic sample data through Data Management. See the setup guide for optional dependencies and Docker instructions.

## Testing and CI

The GitHub Actions workflow completed successfully on commit `428c9c6` (workflow run #3). The run reported a non-blocking Node.js 20 deprecation warning for the workflow actions. The exact current test count is not asserted here.

```cmd
python -m pytest -q
```

## Data privacy and limitations

- Bundled sample CSVs are synthetic demonstration data. Optional extended datasets have unverified provenance and are not intended for public distribution.
- Official API connectors require user-provided credentials; live data access is optional, not a verified deployment.
- The local password gate uses a salted PBKDF2-SHA256 hash; public hosting requires additional access controls and HTTPS.
- Recommendations and predictions are exploratory, not guarantees of engagement or virality. See the detailed evaluation limitations below.
- The local data assistant is rule-based, not an LLM. No production deployment is claimed.

## Developer

**Atrinandan Surkutlawar** — B.Tech CSE (AI & ML) | Data Science and Machine Learning portfolio.

[GitHub profile](https://github.com/atrinandans-sys)

---

## Original technical documentation and development history

SOCIALIQ is an intelligent analytics platform for Instagram, YouTube and Facebook. It cleans and stores social media data, measures performance and audience behaviour, classifies comment sentiment, predicts engagement with machine learning, segments the audience with K-Means, and produces prioritised, data-driven recommendations in an interactive Streamlit dashboard.

> **Data notice.** The bundled datasets (`data/sample/*.csv`) are **synthetic** and were generated by `scripts/generate_sample_data.py` for demonstration only. They are not real social media data. Live data is only retrieved through the **official** platform APIs, and only when you supply your own credentials.

---

## 1. Features

| **Module**             | **What it does**                                                                                                                            |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Data management        | Upload CSV/Excel, validate columns, remove duplicates, fix invalid dates and negative values, impute missing values, store in SQLite        |
| Social media analytics | Likes, comments, shares, engagement rate, follower growth, top posts, platform comparison                                                   |
| Sentiment analysis     | Positive / Neutral / Negative classification (TextBlob), distribution, platform split, weekly trend, keywords                               |
| Machine learning       | Random Forest and Linear Regression engagement prediction (MAE, RMSE, R², 5-fold CV); K-Means audience segmentation with silhouette-based k |
| AI recommendations     | Best posting times, high-performing formats and categories, caption/hashtag tips, prioritised actions, CSV export                           |
| Dashboard              | Dark/light theme, sidebar navigation, KPI cards, interactive Plotly charts, Matplotlib correlation heatmap                                  |
| Database               | SQLite tables for datasets, posts, comments and saved analysis results                                                                      |

## 2. Technology stack

Python 3.10+ · Streamlit · Pandas · NumPy · scikit-learn · Matplotlib · Plotly · TextBlob / NLTK · SQLite · Requests · pytest

## 3. Project structure

```
socialiq/
├── app.py                      # Streamlit entry point (navigation, theme, dataset selection)
├── config.py                   # Paths, column schemas, constants
├── requirements.txt
├── setup_windows.bat           # One-click setup on Windows
├── run_windows.bat             # One-click launch on Windows
├── test_windows.bat            # Runs the automated tests
├── pytest.ini
├── .streamlit/config.toml      # Streamlit theme defaults
├── backend/                    # Business logic (no UI code)
│   ├── data_loader.py          #   ingestion, validation, cleaning, preprocessing
│   ├── analytics.py            #   KPIs, platform comparison, growth, trends
│   ├── sentiment.py            #   comment sentiment analysis
│   ├── recommender.py          #   AI recommendation engine
│   └── social_api.py           #   official API connectors (credential-gated)
├── ml/
│   └── models.py               # Random Forest, Linear Regression, K-Means
├── database/
│   └── db_manager.py           # SQLite persistence layer
├── frontend/                   # Streamlit UI
│   ├── pages.py                #   the eight dashboard pages
│   └── theme.py                #   theming, KPI cards, Plotly styling
├── utils/
│   └── helpers.py              # logging, custom exceptions, formatting
├── scripts/
│   └── generate_sample_data.py # synthetic data generator
├── data/
│   └── sample/                 # synthetic posts and comments CSVs
├── tests/
│   └── test_pipeline.py        # module tests + Streamlit page smoke tests
└── docs/
    └── College_Project_Report.md

```

Layering: `frontend` calls `backend`, `ml` and `database`; `backend` and `ml` never import Streamlit, which keeps the logic testable on its own.

## 4. Installation and running on Windows

### Prerequisites

1. **Python 3.12 (recommended for this release)** from [https://www.python.org/downloads/](https://www.python.org/downloads/). During installation, tick **"Add python.exe to PATH"**.
2. Any modern browser (Chrome, Edge or Firefox).

### Step 1 – Extract the project

Unzip `SOCIALIQ.zip` to a folder without special characters, for example `C:\Projects\socialiq`.

### Step 2 – Set up (once)

Double-click **`setup_windows.bat`**. It will:

1. create a virtual environment in `.venv`,
2. install everything in `requirements.txt`,
3. regenerate the synthetic sample datasets.

Setup takes roughly 2–5 minutes the first time.

### Step 3 – Run

Double-click **`run_windows.bat`**. Your browser opens at [**http://localhost:8501**](http://localhost:8501/). Keep the black console window open while you use the dashboard; press `Ctrl+C` in it to stop the server.

### Manual commands (PowerShell or Command Prompt)

```
cd C:\Projects\socialiq
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts\generate_sample_data.py
streamlit run app.py
```

### Optional: NLTK stop-word corpus

The application works without it (it falls back to a built-in list). To use the full NLTK list:

```
.venv\Scripts\activate
python -m nltk.downloader stopwords
```

## 5. Using the dashboard (demonstration walkthrough)

1. **📂 Data Management → Sample data**: click **Load sample posts** and **Load sample comments**.
2. **🏠 Home Dashboard**: KPI cards, monthly interactions and platform share.
3. **⚖️ Platform Comparison**: compare Instagram, YouTube and Facebook; see the platform × format heatmap.
4. **📈 Engagement Analytics**: filter by platform and date; explore trends, follower growth, top posts and correlations.
5. **👥 Audience Insights**: K-Means segments with elbow and silhouette charts.
6. **💬 Sentiment Analysis**: sentiment distribution, platform split, weekly trend, keywords and a comment explorer.
7. **🤖 ML Prediction**: model metrics, actual-vs-predicted plot, feature importance and the what-if predictor.
8. **💡 AI Recommendations**: prioritised actions, best posting slots, category ranking and CSV download.

Use the **Theme** switch at the top of the sidebar to toggle dark and light modes.

### Uploading your own data

Go to **📂 Data Management → Upload & validate** and choose a file.

**Posts file.** Required columns: `platform, post_date, likes, comments, shares, followers`. Optional: `post_id, views, content_type, category, caption` (or `caption_length`), `hashtags`, `post_hour`. Use `YYYY-MM-DD HH:MM` for `post_date`. Platform names such as `ig`, `yt` and `fb` are accepted and normalised.

**Comments file.** Required: `platform, comment_text`. Optional: `post_id, comment_date` (needed for the sentiment trend).

Excel (`.xlsx` / `.xls`) files are supported in the same way. Column names are case-insensitive and spaces are converted to underscores.

## 6. Connecting official APIs (optional)

SOCIALIQ can read account-level statistics from the official APIs. It never simulates data.

| **Platform** | **API**                                        | **Environment variables**                         |
| ------------ | ---------------------------------------------- | ------------------------------------------------- |
| YouTube      | YouTube Data API v3 (API key)                  | `YOUTUBE_API_KEY`, `YOUTUBE_CHANNEL_ID`           |
| Instagram    | Instagram Graph API (business/creator account) | `INSTAGRAM_ACCESS_TOKEN`, `INSTAGRAM_BUSINESS_ID` |
| Facebook     | Facebook Graph API (Page access token)         | `FACEBOOK_PAGE_TOKEN`, `FACEBOOK_PAGE_ID`         |

Set them for the current Command Prompt session before running `run_windows.bat`:

```
set YOUTUBE_API_KEY=your-key
set YOUTUBE_CHANNEL_ID=UCxxxxxxxxxxxxxxxxxxxx
```

Then open **Home Dashboard → Official API connections** and press **Fetch live account statistics**. Without credentials the section simply reports "not configured".

Post-level analysis is based on exports you upload, because the official APIs require app review and permissions that a student project cannot assume.

## 7. Running the tests

```
test_windows.bat
```

or `python -m pytest -v`. The original test suite covered data cleaning, analytics, sentiment accuracy, ML training and evaluation, clustering, recommendations, database round-trips, credential gating, and an end-to-end Streamlit run that visits every page in both themes.

## 8. Configuration

Edit `config.py` to change column schemas, random seed, test-split size, the minimum number of posts per posting slot, or sentiment thresholds. To use a different database file, set the environment variable `SOCIALIQ_DB_PATH`.

## 9. Troubleshooting

| **Symptom**                                               | **Fix**                                                                           |
| --------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `'python' is not recognized`                              | Reinstall Python and tick **Add python.exe to PATH**, or open a new terminal.     |
| `run_windows.bat` says the virtual environment is missing | Run `setup_windows.bat` first.                                                    |
| Port 8501 already in use                                  | Run `streamlit run app.py --server.port 8502`.                                    |
| "Missing required post column(s)"                         | Check the header row of your file against the column list in section 5.           |
| Excel upload error                                        | Run `pip install openpyxl`, or save the file as CSV.                              |
| Sentiment shows only neutral comments                     | Install TextBlob (`pip install textblob`); the lexicon fallback is less accurate. |
| Dashboard shows an unexpected error                       | See `logs\socialiq.log` for the full traceback.                                   |

## 10. Limitations

- Sentiment uses a general-purpose lexicon classifier. It is reasonable for short English comments but cannot detect sarcasm or other languages reliably.
- The machine-learning models predict engagement from post attributes. They do not model causality and need several hundred posts for stable results.
- Official APIs expose different fields per platform, so post-level data is taken from uploads rather than fetched live.

## 11. Licence and acknowledgements

Built for an academic final-year project. Libraries: Streamlit, pandas, NumPy, scikit-learn, Matplotlib, Plotly, TextBlob, NLTK, Requests.

## Secure dashboard password

SOCIALIQ now displays a password gate before it initializes the database or renders any dashboard page. The password is not stored in source code; only a salted PBKDF2-SHA256 hash is configured.

### First-time setup (Windows)

1. Open Command Prompt in the `socialiq` project folder.
2. Install dependencies if needed: `pip install -r requirements.txt`.
3. Run `python scripts/generate_password_hash.py` and choose a strong password of at least 12 characters. The password is entered privately; only its hash is printed.
4. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
5. Replace the placeholder with the `password_hash` line printed by the script.
6. Start the app using `streamlit run app.py`.

The `secrets.toml` file is ignored by Git. Never send it to anyone or include it in a shared ZIP. To change the password, generate a new hash and replace the value in `secrets.toml`, then restart the app. Alternatively set the `SOCIALIQ_PASSWORD_HASH` environment variable to the full hash string; it takes precedence over Streamlit secrets. Use **Lock / Log out** in the sidebar to lock the dashboard. Authentication is scoped to the active Streamlit browser session. For access beyond a trusted local machine/network, use HTTPS and an additional server/network access-control layer.

## SOCIALIQ 2.0 — Phase 1: data engineering

This version adds a **Portfolio data & quality** tab in Data Management. Click **Audit and load combined data** to preprocess the bundled synthetic sample and supplied 2026 CSVs, report cleaning and comment-to-post linkage, and save both clean datasets in one SQLite transaction. Both datasets are selected together. Original datasets are not overwritten; each import creates a new snapshot. The quality report remains available for the current browser session.

Data provenance: the sample is synthetic; the supplied 2026 CSVs have unverified origins. The combined data is a portfolio demonstration, not verified live data. Cleaning results: 2,416 raw posts → 2,393 clean posts; 6,200 raw comments → 6,198 clean comments. All retained comments match a post by platform and post ID. Missing numeric values are imputed by the existing cleaning pipeline; this does not establish that imputed values are factual observations.

### Upgrade from the secure 1.0 version (Windows)

Extract the new ZIP into a separate directory. Do not overwrite your old project. Copy your existing private `.streamlit/secrets.toml` to the new `socialiq/.streamlit/` folder; the password does not need to be generated again. If you use an environment variable instead, keep it configured. If you want your existing saved datasets, stop the old app and copy its `data/socialiq.db` to the corresponding new folder (optional; never share the database if it contains private data).

In CMD inside the new `socialiq` folder:

```
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Subsequent runs only require activation and the final command. The new server configuration binds to loopback (127.0.0.1) for local-only access. Public hosting, PostgreSQL, new ML/NLP models and verified live API data are not part of Phase 1.

## Phase 2 — NLP Intelligence Lab

Open **NLP Intelligence** after logging in and selecting a comments dataset. The existing Sentiment Analysis page remains unchanged. Choose platforms, a sample size (25–1000, deterministic seed 42), and number of topics; click Run NLP analysis. Baseline TextBlob/lexicon sentiment, TF-IDF + NMF topics, and observed hashtag counts and weekly trends work with base requirements only. Hashtags are counted from all matching comments; topics and predictions use the sampled comments. Numeric post hashtag counts do not contain hashtag names. No actual tags are invented.

Optional English transformer models (pretrained, not trained by SOCIALIQ):

- [https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) (RoBERTa, 3 classes)
- [https://huggingface.co/j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) (7 emotions)

Install optional dependencies from the activated Python 3.12 environment:

```
python -m pip install --default-timeout=120 --retries 5 -r requirements-nlp.txt

```

Select the desired models before running. First use downloads weights to the local Hugging Face cache; no API key required. CPU inference may be slow; try 25 comments. Model errors are shown explicitly and never replaced with fake transformer outputs. Confidence is the top class score, not calibrated accuracy. Model agreement is not accuracy; representative human-labeled data is required for evaluation. English models are not validated here for Hindi/Hinglish, sarcasm or emoji-heavy comments. CSV results are available for download; handle comment text privately.

### Upgrade from Phase 1 without reinstalling packages

Stop Streamlit. Extract Phase 2 in a new directory. Copy your existing private `.streamlit/secrets.toml` and, if present, `data/socialiq.db` from Phase 1 into the corresponding new folders. Copy the DB only after closing the old app; if SQLite WAL files remain, keep the old database intact and use SQLite backup instead. Do not share your secrets file. You can reuse the Phase 1 virtual environment by running its Python executable with `-m streamlit run app.py` from the new project folder. Install optional NLP requirements using the same executable if desired. No password regeneration is needed. Keep Phase 1 as a backup.

## Phase 3 — Advanced ML & Forecasting

This release adds a separate **Advanced ML & Forecasting** navigation page. The original ML and NLP pages, CSV files, SQLite database schema and login remain available. Copy your private `.streamlit/secrets.toml` locally from Phase 2 (never share it). With the old app stopped, optionally copy `data/socialiq.db` to retain imported snapshots. Do not overwrite your Phase 2 folder.

### Windows startup

From the extracted `socialiq` directory, activate your existing Phase 1 or Phase 2 virtual environment (use its actual path). The base and optional NLP dependencies from prior phases remain unchanged. For optional XGBoost:

```
python -m pip install --default-timeout=120 --retries 5 -r requirements-ml.txt
python -m streamlit run app.py
```

XGBoost is optional; the other models work with base requirements. If no dataset is selected, use Data Management > Portfolio data & quality > Audit and load combined data. Choose Advanced ML & Forecasting, optionally filter by platform, check Include optional XGBoost if installed, and click Train & evaluate models. Forecasting has a separate tab and button. Models run locally; no paid API is used.

### Evaluation methodology and limitations

- Median baseline, Ridge, Random Forest, Gradient Boosting and optional XGBoost. Same-day posts stay together. The earliest 60% of distinct dates train the candidates, the next 20% select by MAE, and the final 20% are held out for reporting. Each candidate is refitted on train + validation before test.
- MAE/RMSE are percentage points; R² may be negative. The selected model may be the baseline. One-hot encoders and scaling fit only on training data within each fit. Outcome columns (likes, comments, shares, views and the target) are excluded from predictors. Test permutation importance is descriptive.
- The inherited ingestion pipeline imputes numeric fields across the full dataset, including outcome fields. Consequently this is chronological model evaluation on cleaned demo data, not a fully leakage-free raw-data benchmark. Posting-time follower counts and fixed outcome measurement windows are not independently verified. A real-world benchmark requires those and train-only cleaning on raw chronological splits. No causal or real-world accuracy claims.
- Weekly forecast sums recorded interactions by **post date**, not by date of the interactions. The first and last observed boundary weeks are excluded; empty internal weeks count as zero recorded interactions, not verified zero real activity. Last-week, four-week and eight-week mean forecasts are compared using rolling one-week-ahead validation MAE, then evaluated on later weeks. Forecasts are recursive, bridge the excluded final week, and start the next Monday. One-step errors do not establish multi-step accuracy; no calibrated intervals are provided. Missing records and dataset provenance affect results.
- CSV exports contain metrics, test predictions and forecasts. No trained model or personal login secret is shipped. The UI needs local testing if Streamlit is not installed in the test environment.

Run `python -m pytest -q` for backend tests and the conditional Streamlit smoke test. Run `python -m pytest -q tests/test_advanced_ml.py` for Phase 3 tests.

## Phase 4 — Intelligence Workspace

Reuse your existing environment and copy your private `.streamlit/secrets.toml` (never share it). With the previous app stopped, optionally copy its `data/socialiq.db` to retain imported data. Install `python -m pip install -r requirements-reports.txt` for PDF export. Start with `python -m streamlit run app.py`. Load/select datasets and open **Intelligence Workspace**. Choose platform, content type and post date filters. The workspace displays KPIs, interactive charts and descriptive insights. The data assistant is a local rule-based intent router, not an LLM; it supports the example questions in its UI and does not send data anywhere. Excel and PDF exports contain scoped aggregate data, not raw comments. Linked comments match platform and post ID, regardless of comment date; choose related datasets. All other pages are preserved. Dataset provenance remains unverified; do not claim live data or causal recommendations. Logout clears session state. Existing local authentication remains in place.