# Architecture

```mermaid
flowchart TD
    U[Browser on localhost] --> A[Streamlit app and authentication gate]
    S[Private password hash] --> A
    A --> P[Dashboard navigation and filters]
    F[CSV or Excel uploads / synthetic demo] --> I[Validation and data cleaning]
    I --> D[(SQLite dataset snapshots)]
    P --> D
    D --> B[Analytics and recommendations]
    D --> N[TextBlob / TF-IDF / NMF / optional transformers]
    D --> M[Segmentation / regression / forecasting]
    B --> W[Intelligence Workspace]
    N --> P
    M --> P
    W --> R[Rule-based assistant and PDF / Excel reports]
    P --> V[Interactive charts]
```

The Streamlit server runs locally. Compose publishes the container port on host loopback only, mounts the password hash file read-only, and persists the SQLite database and model cache in a named volume. The Docker build excludes private extra CSV files. Optional model weights are fetched at first use. No external LLM service is required. The official API connectors are separate credential-gated account-statistics experiments; they are not the ingestion pipeline for the demo.

## Security boundaries

One private password, not multi-user identity or authorization. Session logout clears the current session, but this is not internet-facing security. Do not expose the port publicly; add HTTPS, an identity/access gateway, rate limiting and security review before remote deployment. Do not publish database files, credentials, private screenshots or unverified datasets.
