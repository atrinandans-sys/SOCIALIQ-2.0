# Local deployment & publishing checklist

## Windows — easiest path

Extract into a separate folder. Copy your existing `.streamlit/secrets.toml` locally from Phase 4; no password regeneration is needed. Stop the previous app before copying its SQLite database (optional). If WAL files remain, use a consistent SQLite backup. Use your existing virtual environment, or create one with `py -3.12 -m venv venv`.

From the new `socialiq` folder (CMD), if using the existing Phase 1 environment:

```cmd
call "D:\DOWNLOADS\AAAA\SOCIALIQ_2.0_Phase1\socialiq\venv\Scripts\activate.bat"
python -m pip install --default-timeout=120 -r requirements-reports.txt
python -m streamlit run app.py
```

Install optional NLP and ML requirements if they were not installed previously. `requirements-all.txt` installs all groups; PyTorch can be large. Adapt the activation path to your actual environment. Open http://localhost:8501 and log in.

## Docker Desktop — optional, local-only

Install/start Docker Desktop with a working Linux container engine. Keep your existing `.streamlit/secrets.toml` in the project directory (must be an actual file readable by the container). Close the local Streamlit instance so port 8501 is free. In the project root:

```cmd
docker compose up --build -d
docker compose ps
```

Open http://localhost:8501. Load the synthetic sample; the Docker image intentionally excludes the extra CSV pair and does not automatically import your Windows SQLite database. The default build includes PDF reports and core ML/NLP; optional models require rebuilding:

```cmd
set INSTALL_XGBOOST=true
set INSTALL_NLP=true
docker compose up --build -d
```

The CPU PyTorch image build is large. First model inference downloads pretrained weights. `docker compose logs -f socialiq` shows server logs; `docker compose down` stops the app without deleting named volumes. Do not use `down -v` unless you intend to delete the stored database and model cache. No public URL is created. The Docker build and run must be verified on your machine.

## GitHub

Use the separately supplied GitHub-ready ZIP (synthetic data only). Review all files and screenshots before publishing. Create an empty GitHub repository, initially private, named `SOCIALIQ`; do not initialize it with a README if pushing this local repository. Install Git if needed. Open CMD in the extracted `socialiq` folder:

```cmd
git init
git add .
git status --short
git diff --cached --stat
git commit -m "Initial SOCIALIQ 2.0 portfolio release"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/SOCIALIQ.git
git push -u origin main
```

Replace YOUR_USERNAME. Before commit, confirm no secret files, private data, database, virtual environment, tokens or private screenshots are staged. GitHub Actions runs on push or pull request; check the actual result. Add sanitized dashboard screenshots and demo video, review third-party dependencies/model licenses and choose a repository license only if you have the rights. Make public only when comfortable. No GitHub repository or cloud deployment has been created by this archive.
