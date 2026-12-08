# CabCast Deployment Guide

This guide covers the free-tier production deployment architecture, CI/CD pipeline, configuration, verification, and rollback procedures for **CabCast**.

> [!NOTE]
> Public deployment URLs should be added only after you connect your GitHub repository to Render and Streamlit Community Cloud and verify the live endpoints.

---

## 1. Architecture Overview

CabCast splits its serving layer across two free-tier cloud hosts backed by GitHub source control and GitHub Actions CI/CD:

```mermaid
flowchart LR
    User["User Browser (HTTPS)"]
    ST["Streamlit Community Cloud\nsrc/dashboard/app.py\n(4 Workspaces + Gold Parquet + Lookup)"]
    API["Render Free Web Service\nDocker: src.api.main:app\n(FastAPI + LightGBM + CQR + Feature Parquets)"]
    CARTO["CARTO Basemaps CDN\nbasemaps.cartocdn.com\ntiles.basemaps.cartocdn.com"]
    GH["GitHub Repository\n(~84 MB code, Gold, Features, Registry & Models)"]
    GHA["GitHub Actions\n.github/workflows/ci-cd.yml"]

    User -->|"UI + Plotly + MapLibre GL"| ST
    ST -->|"GET /health, POST /forecast\n(CABCAST_API_URL)"| API
    User -->|"GET /carto/* tiles & style.json\n(HTTPS proxy, no key exposed)"| API
    API -->|"Upstream HTTPS + server-side CARTO_API_KEY"| CARTO
    GH -->|"Push / PR"| GHA
    GHA -->|"Deploy hook on main CI pass\n(RENDER_DEPLOY_HOOK_URL)"| API
    GH -->|"Auto-sync main"| ST
```

### Why this split works
- **FastAPI on Render (`render.yaml`, `Dockerfile`)** owns model loading (`output/mlflow.db` + `mlruns/1/models/m-5f5efa4ac501417998a1beebf5de7e0d/` + `output/models/uncertainty/`), historical feature inference (`data/features/`, 62.37 MB), and the server-side `CARTO_API_KEY` basemap proxy (`/carto/...`).
- **Streamlit Community Cloud (`src/dashboard/app.py`)** runs the four read-only analytics workspaces (`Overview`, `Demand Explorer`, `Forecast & Positioning`, `MLOps & Monitoring`) using `data/gold/` (8.56 MB streamed via PyArrow), `data/bronze/reference/` (1.01 MB), `output/model_evaluation/` (0.35 MB), and `output/mlflow.db` metadata, while forwarding `/forecast` requests to `CABCAST_API_URL`.
- **Historical Data & Artifacts in Git (~84 MB total):** Raw Bronze (`2.59 GB`) and Silver (`2.76 GB`) trip Parquet files and Airflow runtime logs remain excluded via `.gitignore`. Only serving-essential partitions, reference tables, evaluation JSONs, and the registered model version 1 artifacts are tracked.
- **Cross-OS MLflow Portability:** `src/models/model_loader.py` resolves `models:/CabCast_Demand_Forecaster/1` from `output/mlflow.db` and transparently remaps local `mlruns/...` artifact paths onto `<CABCAST_BASE_DIR>/mlruns/...` when running inside Linux containers or CI runners without altering or retraining the registered model.
- **HTTPS Proxy & CORS Compatibility:** `src/api/main.py` honors `X-Forwarded-Proto` / `X-Forwarded-Host` / `Forwarded` headers when rewriting CARTO `style.json` asset URLs so MapLibre GL loads tiles over `https://` without mixed-content blocks behind Render's TLS proxy, and configures `CORSMiddleware` via `CABCAST_CORS_ORIGINS`.

---

## 2. Hosting Services & Free-Tier Limitations

| Service | Role | Key Free-Tier Limits & Operational Impact |
|---|---|---|
| **GitHub** | Source control & artifact hosting | 100 MB per-file hard limit (largest tracked CabCast file is `3.9 MB`); repo stays ~84 MB by excluding `data/bronze/*.parquet` (2.59 GB) and `data/silver/` (2.76 GB). |
| **Render (Free Web Service)** | FastAPI backend (`cabcast-api`) | **512 MB RAM** (local 2-zone + CQR forecast measured `297.3 MB` steady / `313.5 MB` peak working set — avoid massive concurrent all-zone requests); **0.1 shared CPU**; **ephemeral filesystem** (no persistent disk across restarts); **sleeps after 15 min inactivity** (~30–60s cold start on first wake). |
| **Streamlit Community Cloud** | Frontend dashboard | **~1 GB RAM**; **ephemeral filesystem** (in-session Data Quality Guard uploads or governance audit writes reset on container reboot/redeploy); sleeps after inactivity and wakes on visit. |
| **GitHub Actions** | CI/CD pipeline | Runs tests, startup checks, and config checks on PRs/pushes to `main`; triggers Render deploy hook only after CI passes. |

---

## 3. Build & Startup Commands

### FastAPI Backend
- **Confirmed Render / Docker startup command:**
  ```bash
  python -m uvicorn src.api.main:app --host 0.0.0.0 --port $PORT
  ```
- **Local API startup (PowerShell):**
  ```powershell
  .\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
  ```
- **Docker build & local container run:**
  ```bash
  docker build -t cabcast-api:latest .
  docker run --rm -p 8000:8000 -e PORT=8000 -e CARTO_API_KEY="<your-carto-key>" cabcast-api:latest
  ```

### Streamlit Frontend
- **Streamlit Community Cloud entrypoint:** `src/dashboard/app.py`
- **Local dashboard startup (PowerShell):**
  ```powershell
  $env:CABCAST_API_URL = "http://127.0.0.1:8000"
  .\.venv\Scripts\streamlit.exe run src/dashboard/app.py
  ```

---

## 4. Environment Variables & Secrets

Never commit `.env`, `.streamlit/secrets.toml`, API keys, or deploy hooks.

| Variable | Where to Set | Required | Example / Purpose |
|---|---|---|---|
| `CARTO_API_KEY` | Render Environment (Secret) / local `.streamlit/secrets.toml` | For CARTO basemap tiles | Server-side CARTO API key used by `/carto/...` proxy; never sent to browser. |
| `CABCAST_CORS_ORIGINS` | Render Environment | Yes (Production) | Comma-separated allowed frontend origins, e.g. `https://<your-app>.streamlit.app`. Defaults to local Streamlit `http://localhost:8501,http://127.0.0.1:8501`. |
| `CABCAST_CORS_ORIGIN_REGEX` | Render Environment | Optional | Optional regex for preview URLs, e.g. `^https://[a-zA-Z0-9-]+\.streamlit\.app$`. |
| `CABCAST_BASE_DIR` | Render (`render.yaml` / `Dockerfile`) | Set to `/app` in Docker | Base directory for `data/`, `output/`, and `mlruns/`. |
| `MLFLOW_DISABLE_AGENT_HINT` | Render (`render.yaml` / `Dockerfile`) | Recommended (`1`) | Silences MLflow trace hint log noise during model loading. |
| `PORT` | Render (injected automatically) | Managed by Render | Port bound by `uvicorn` (`--port $PORT`). |
| `CABCAST_API_URL` | Streamlit Community Cloud **Secrets** (TOML) or Env | Yes | Public Render API base URL, e.g. `CABCAST_API_URL = "https://<your-render-service>.onrender.com"`. |
| `RENDER_DEPLOY_HOOK_URL` | GitHub Repository **Secrets** | Optional (recommended) | Render deploy hook URL triggered by `.github/workflows/ci-cd.yml` only after CI succeeds on `main`. |

---

## 5. Manual Setup Steps (GitHub, Render & Streamlit Community Cloud)

### Step A: GitHub Repository Preparation
1. Review `git status` to confirm no secrets (`.env`, `.streamlit/secrets.toml`), raw/silver Parquet files, or temporary logs are staged.
2. Commit the project and deployment files on `main` and push to your GitHub repository.
3. Confirm the **Test and Validate Deployment** workflow passes under the repository **Actions** tab.

### Step B: Render FastAPI Backend Setup
1. Sign in to [Render](https://render.com) and choose **New + -> Blueprint** (or **New + -> Web Service**).
2. Connect your GitHub repository (`main` branch).
   - `render.yaml` configures a `free` Docker web service named `cabcast-api` using `./Dockerfile`, `/health` check, and `autoDeploy: false`.
3. In the Render service **Environment** settings, add secrets:
   - `CARTO_API_KEY` = your CARTO API key
   - `CABCAST_CORS_ORIGINS` = `http://localhost:8501` initially (update to your exact `https://<your-app>.streamlit.app` URL after Step C)
4. Trigger your initial manual deploy in Render (or configure the deploy hook below):
   - Copy the **Deploy Hook URL** from Render Service **Settings -> Deploy Hook**.
   - In GitHub **Settings -> Secrets and variables -> Actions**, add `RENDER_DEPLOY_HOOK_URL` with that URL so future pushes to `main` deploy automatically **only after CI passes**.
   - Alternatively, if using Render's native GitHub auto-deploy instead of the hook, set Render's **Auto-Deploy** option to **After CI Checks Pass**.
5. Record the live Render service URL (format: `https://<service-name>.onrender.com`).

### Step C: Streamlit Community Cloud Frontend Setup
1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io) with GitHub.
2. Click **Create app** -> select your GitHub repository, branch `main`, and main file path:
   `src/dashboard/app.py`
3. Open **Advanced settings**:
   - Select **Python 3.13** (matches `requirements.txt` and model environment).
   - In **Secrets**, add:
     ```toml
     CABCAST_API_URL = "https://<service-name>.onrender.com"
     ```
4. Deploy the app and copy its public URL (format: `https://<app-name>.streamlit.app`).
5. Return to Render **Environment**, update `CABCAST_CORS_ORIGINS` to `https://<app-name>.streamlit.app`, and save (triggers restart/redeploy).

---

## 6. CI/CD Workflow

`.github/workflows/ci-cd.yml` runs on every `pull_request` to `main`, `push` to `main`, and manual `workflow_dispatch`:
1. **Dependency caching:** `actions/setup-python@v5` with Python `3.13` and `pip` cache keyed on `requirements.txt`.
2. **Hygiene & config checks:** Verifies no `.env`, `.streamlit/secrets.toml`, `data/raw/`, `data/silver/`, or `data/bronze/*.parquet` files are tracked; validates `Dockerfile`, `.dockerignore`, `render.yaml`, and `.streamlit/config.toml`.
3. **Full automated test suite:** Runs `python -m pytest tests -q` (unit + integration tests without retraining or full historical pipeline ingestion).
4. **Live startup smoke checks:** Starts `uvicorn src.api.main:app` and checks `GET /health`, imports all dashboard workspace modules, and starts headless `streamlit run src/dashboard/app.py` to check `GET /_stcore/health`.
5. **Gated deploy (`deploy` job):** Runs only on `push` to `main` with `needs: [ci]`. If `RENDER_DEPLOY_HOOK_URL` is configured, triggers a Render deployment via `POST`; broken commits fail `ci` and never trigger deployment.

---

## 7. Deployment Verification

Replace `<render-api-url>` and `<streamlit-app-url>` with your deployed URLs after setup:

1. **API health & info:**
   ```bash
   curl -sSf https://<render-api-url>/health
   curl -sSf https://<render-api-url>/
   ```
   Expected `/health`: `{"status":"ok","service":"CabCast Forecast API"}` (wait up to 60s if the Render free instance was asleep).

2. **Registered model & CQR forecast integration:**
   ```bash
   curl -sSf -X POST https://<render-api-url>/forecast \
     -H "Content-Type: application/json" \
     -d '{"origin_timestamp":"2022-12-31T23:00:00","zone_ids":[132,161],"include_uncertainty":true}'
   ```
   Expected: HTTP 200, `"model_name": "CabCast_Demand_Forecaster"`, `"model_version": "1"`, 48 hourly predictions, and `"confidence_level": 0.8`.

3. **CARTO proxy HTTPS compatibility:**
   ```bash
   curl -sSf https://<render-api-url>/carto/basemaps/gl/voyager-gl-style/style.json | head -c 500
   ```
   Expected: JSON where rewritten `/carto/...` tile/sprite/glyph URLs begin with `https://<render-api-url>/carto/...` and no API key appears in the response.

4. **Streamlit dashboard (all four workspaces):**
   - Open `https://<streamlit-app-url>`.
   - **Overview:** Verify API health shows `Reachable`, historical window shows `Jan 2019 – Dec 2022`, and registered model shows `READY · v1`.
   - **Demand Explorer:** Verify MapLibre taxi-zone map renders over CARTO basemap tiles without mixed-content errors, and Historical demand shifts replay loads.
   - **Forecast & Positioning:** Run Forecast Studio for `2022-12-31` with uncertainty enabled and test Hotspot positioning.
   - **MLOps & Monitoring:** Verify Registry & governance, Data Quality Guard, and Historical demand drift render cleanly.

---

## 8. Troubleshooting & Rollback

### Common Issues
- **First `/health` or `/forecast` times out (~30–60s):** Normal Render Free Tier cold-start wake-up after 15 minutes of inactivity. Retry once after ~45s.
- **Dashboard shows API `Unavailable`:** Check `CABCAST_API_URL` in Streamlit Secrets (no trailing `/health`), verify Render service is running, and confirm `/health` returns 200 directly.
- **Map polygons appear but CARTO basemap tiles fail:**
  - Verify `CARTO_API_KEY` is set in Render Environment variables.
  - Inspect `style.json` from `https://<render-api-url>/carto/basemaps/gl/voyager-gl-style/style.json`: URLs must start with `https://` (not `http://`).
- **CORS error in browser console:** Ensure `CABCAST_CORS_ORIGINS` on Render exactly matches the `https://<app>.streamlit.app` origin (no trailing slash).
- **Render 512 MB Memory Limit exceeded (HTTP 502 / restart):** Avoid sending simultaneous large all-zone forecast requests; keep zone selections focused or upgrade Render instance plan if high concurrency is required.

### Rollback
- **Render:** Open Render Dashboard -> `cabcast-api` -> **Events** -> select the previous healthy deploy and click **Rollback to this deploy**.
- **Git / Streamlit Cloud:** Revert the offending commit on `main` (`git revert <sha>` and push); CI re-validates, Streamlit Cloud automatically syncs the reverted commit, and the deploy hook updates Render.
