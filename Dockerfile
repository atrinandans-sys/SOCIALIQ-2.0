FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg HOME=/home/socialiq HF_HOME=/app/runtime/huggingface \
    SOCIALIQ_DB_PATH=/app/runtime/socialiq.db
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 socialiq
WORKDIR /app
COPY requirements*.txt ./
RUN python -m pip install --default-timeout=120 -r requirements.txt -r requirements-reports.txt
ARG INSTALL_XGBOOST=false
ARG INSTALL_NLP=false
RUN if [ "$INSTALL_XGBOOST" = "true" ]; then python -m pip install --default-timeout=120 -r requirements-ml.txt; fi \
    && if [ "$INSTALL_NLP" = "true" ]; then python -m pip install --default-timeout=120 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu && python -m pip install --default-timeout=120 -r requirements-nlp.txt; fi
COPY --chown=socialiq:socialiq . /app
RUN mkdir -p /app/runtime /app/logs && chown -R socialiq:socialiq /app/runtime /app/logs
USER socialiq
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
