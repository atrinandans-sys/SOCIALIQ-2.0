# SOCIALIQ 2.0 | Portfolio pack

## LinkedIn project announcement (edit before posting)

I developed SOCIALIQ 2.0, an end-to-end social media analytics and machine learning project built with Python and Streamlit.

The application includes data validation and cleaning, SQLite persistence, platform and engagement analytics, audience segmentation, NLP-based sentiment and emotion analysis, engagement prediction, weekly forecasting, and downloadable PDF/Excel reports. It also includes a local rule-based data assistant and password-protected access.

I added chronological model evaluation, baseline comparisons, MAE/RMSE/R² reporting and Docker/GitHub Actions configuration to make the project easier to reproduce and evaluate.

The demo uses synthetic and (in my private local version) unverified supplied datasets; it is not a verified live social media feed. Transformer models are pretrained and optional. Docker and CI configuration are provided; I will share confirmed deployment and CI results after running them.

GitHub: [insert your repository URL after publishing]

#DataScience #MachineLearning #Python #NLP #Streamlit #PortfolioProject

## ATS-friendly resume entry

**SOCIALIQ 2.0 — Social Media Analytics & ML Platform** | Python, SQL (SQLite), Pandas, scikit-learn, Streamlit, Plotly

- Developed a modular analytics pipeline for social media posts and comments, including schema validation, deduplication, missing-value handling, and transactional SQLite imports.
- Implemented engagement prediction with chronological validation, median baseline, Ridge, Random Forest, Gradient Boosting and optional XGBoost; evaluated models using MAE, RMSE and R².
- Integrated TF-IDF/NMF topic analysis, K-Means segmentation, optional pretrained RoBERTa/DistilRoBERTa inference, and interactive dashboard reporting.
- Added password-protected access, a local rule-based data assistant, PDF/Excel exports and Docker/CI configuration.

Use only bullets you can demonstrate and explain. Do not claim accuracy on real data, production deployment, completed CI, or live API integration without verification. Add repository URL and measured test results after checking them.

## Interview preparation

| Question | Answer |
|---|---|
| What problem does SOCIALIQ solve? | It consolidates uploaded social media exports and provides descriptive analytics, ML experiments and reporting across platforms. |
| Why SQLite? | Lightweight relational storage for a single-machine application; transactions keep paired imports consistent. It is not a distributed production database. |
| How is engagement defined? | (Likes + comments + shares) divided by followers times 100, using the dataset's recorded counts. |
| How did you handle missing values? | Validation and cleaning with numeric imputation; inherited full-dataset imputation can leak future information, so current scores are exploratory. |
| Why chronological splitting? | Train on earlier dates, select on later validation dates, then report on the held-out latest dates to better reflect forecasting scenarios. |
| Why a baseline? | A complex model should improve on a simple reference; otherwise the baseline may be preferable. |
| MAE vs RMSE vs R²? | MAE is average absolute error, RMSE penalizes larger errors, R² compares residual variation to a mean-based reference and can be negative. |
| How does the NLP module work? | TextBlob/lexicon baseline, TF-IDF and NMF topics; optional pretrained English RoBERTa and DistilRoBERTa classify sentiment and emotion. No custom transformer training. |
| Is the chatbot an LLM? | No. It uses intent matching and deterministic aggregations on the selected dataset. |
| How is the password protected? | Salted PBKDF2-SHA256, constant-time hash comparison and server-side Streamlit session state; the secret file is excluded from version control. Local-only by default. |
| Is this live data? | No verified live post-level feed. Optional legacy account-statistics connectors require credentials and current API compatibility checks. |
| Why Docker and CI? | Docker provides a reproducible runtime; CI is configured to run tests on pushes and pull requests. Both must be run before claiming verification. |
| How would you improve it? | Verify data provenance, collect permissioned real exports, split raw data before preprocessing, evaluate NLP on labeled multilingual data, implement stronger multi-user auth and HTTPS for hosting. |

## Demo sequence (4–6 minutes)

1. Show login; use a private password without displaying it.
2. Data Management: load synthetic sample or private combined data and explain the audit.
3. Platform Comparison and Audience Insights: show KPIs and segments.
4. NLP Intelligence: run baseline analysis; show transformer results only if the models actually run.
5. Advanced ML & Forecasting: train, compare baseline and models, explain chronological holdout and forecast limitations.
6. Intelligence Workspace: ask a supported question and export a report. Log out.
7. Show GitHub README, architecture and actual test status. Never expose your secret or database.
