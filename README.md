# NewsPulse-AI

**An end-to-end AI-powered news intelligence and forecasting platform**

NewsPulse-AI is an end-to-end Natural Language Processing (NLP) and machine learning platform that processes news articles, identifies companies and entities, analyzes sentiment and topics, tracks company-level intelligence, and forecasts news activity and sentiment trends.

The platform combines an experimentation workflow built through Jupyter notebooks with reusable production modules, PostgreSQL persistence, MLflow experiment tracking, a FastAPI backend, a React dashboard, Docker deployment, DVC data/model versioning, and GitHub Actions CI/CD.

> **Project scope:** NewsPulse-AI forecasts news activity and sentiment patterns. It is not a stock-price prediction system and does not provide investment recommendations.

---

## 1. Project Highlights

- News article ingestion, validation, and duplicate handling.
- Text cleaning and preprocessing for downstream NLP tasks.
- Named Entity Recognition (NER) and company/entity linking.
- Article-level sentiment analysis.
- Topic classification.
- Company-level entity sentiment analysis.
- PostgreSQL persistence for articles, predictions, entities, and analysis records.
- Daily news-volume and sentiment forecasting.
- Multiple forecasting models with validation-based comparison.
- Forecast evaluation, backtesting, diagnostics, and prediction intervals.
- MLflow experiment tracking and model registry integration.
- DVC tracking for datasets and model artifacts.
- FastAPI REST API.
- React-based interactive dashboard.
- Docker Compose deployment with PostgreSQL and Nginx.
- GitHub Actions CI/CD with Docker Hub image publishing.

---

## 2. System Architecture

The following diagram represents the main application workflow, from incoming news articles through NLP analysis, persistence, forecasting, and user-facing services.

```mermaid
flowchart TD
    A["News Articles / Input Data"] --> B["Data Ingestion and Validation"]
    B --> C["Duplicate Detection"]
    C --> D["Text Preprocessing"]

    D --> E["NLP Analysis Pipeline"]

    E --> F["Named Entity Recognition"]
    E --> G["Article Sentiment"]
    E --> H["Topic Classification"]

    F --> I["Entity Linking"]
    I --> J["Company / Entity Sentiment"]
    G --> K["Article Predictions"]
    H --> K
    J --> K

    K --> L[("PostgreSQL Database")]

    L --> M["Analytics and Historical Data"]
    M --> N["Forecasting Pipeline"]

    N --> O["Naive / Moving Average"]
    N --> P["SES / Holt-Winters"]
    N --> Q["ARIMA / XGBoost"]

    O --> R["Forecast Evaluation"]
    P --> R
    Q --> R

    R --> S["Metrics / Backtesting / Diagnostics"]
    S --> T["Forecast Results and Persistence"]
    T --> L

    U["MLflow Tracking and Model Registry"] -.-> E
    U -.-> N

    V["DVC Data and Model Versioning"] -.-> B
    V -.-> N

    L --> W["FastAPI Backend"]
    W --> X["React Dashboard"]

    Y["GitHub Actions CI/CD"] --> Z["Docker Hub"]
    Z --> AA["Docker Deployment"]
    AA --> W
    AA --> X
    AA --> L
```

### Application layers

| Layer | Responsibility |
|---|---|
| Data layer | Ingestion, validation, and dataset management |
| Preprocessing | Text cleaning, normalization, and tokenization |
| NLP layer | NER, entity linking, sentiment, and topic analysis |
| Entity intelligence | Company mentions and entity-level sentiment |
| Database | Persistent storage using PostgreSQL |
| Forecasting | News-volume and sentiment time-series forecasting |
| Evaluation | Metrics, backtesting, diagnostics, and intervals |
| Experiment tracking | MLflow experiments and model metadata |
| Versioning | DVC data and model artifact tracking |
| Backend | FastAPI endpoints and application services |
| Frontend | React dashboard and visual analytics |
| Deployment | Docker, Docker Compose, and Nginx |
| CI/CD | GitHub Actions testing and Docker Hub publishing |

---

## 3. Notebook Experimentation: NB01–NB12

The Jupyter notebooks form the experimentation and development foundation of NewsPulse-AI. They are used to explore data, develop analytical components, evaluate approaches, and prepare the functionality that is organized into reusable production modules under `src/`.

The notebook workflow covers the project's data and NLP development, entity intelligence, sentiment and topic analysis, forecasting experiments, and evaluation.

The daily forecasting panel developed in the notebook workflow is particularly important to the forecasting component.

### NB06: Daily forecasting panel

The NB06 daily panel is stored at:

`data/processed/nb06_daily_panels.parquet`

Dataset characteristics:

| Property | Value |
|---|---|
| Observations | 43 |
| Features | 16 |
| Date range | 2025-10-01 to 2025-11-12 |
| Training observations | 29 |
| Validation observations | 7 |
| Test observations | 7 |
| Target used in the forecasting example | `articles` |

The dataset contains article counts, positive, negative and neutral sentiment counts, sentiment index (`SI`), topic-volume features, and a split indicator.

The train, validation, and test partitions support model development and evaluation while keeping the test partition separate from model selection.

**Important:** The notebooks are the experimentation layer. The reusable implementation used by the application is organized in `src/`.

---

## 4. Production Source Code

The production implementation is organized into reusable Python packages rather than depending on notebook execution.

### `src/` structure

```text
src/
├── application.py
├── config.py
├── constants.py
├── exception.py
├── forecasting_pipeline.py
├── logger.py
├── pipeline.py
├── utils.py
│
├── data/
│   ├── data_validation.py
│   ├── schemas.py
│   └── ingestion.py
│
├── database/
│   ├── base.py
│   ├── check_db.py
│   ├── crud.py
│   ├── models.py
│   ├── session.py
│   └── analytics.py
│
├── preprocessing/
│   ├── artifacts.py
│   ├── text_cleaner.py
│   ├── text_preprocessor.py
│   └── tokenizer.py
│
├── ner/
│   ├── alias_utils.py
│   ├── artifacts.py
│   ├── entity_linker.py
│   ├── extractor.py
│   ├── ner_model.py
│   ├── rules.py
│   └── schemas.py
│
├── sentiment/
│   └── predictor.py
│
├── topic_classification/
│   └── predictor.py
│
├── entity_sentiment/
│   ├── model.py
│   └── predictor.py
│
├── forecasting/
│   ├── data.py
│   └── models.py
│
├── evaluation/
│   ├── backtesting.py
│   ├── diagnostics.py
│   ├── evaluator.py
│   ├── intervals.py
│   └── metrics.py
│
└── model_registry/
    ├── metadata.py
    ├── registry.py
    └── tracking.py
```

### Main production components

**Data ingestion and validation**

The data layer handles incoming article data, validates its structure, and provides the foundation for the analysis pipeline.

**Text preprocessing**

The preprocessing package contains reusable text-cleaning and tokenization functionality for preparing article content for NLP models.

**Named Entity Recognition and entity linking**

The `src/ner/` package handles entity extraction, entity resolution, alias processing, and company/entity linking.

**Article sentiment**

The `src/sentiment/` package provides article-level sentiment prediction.

**Topic classification**

The `src/topic_classification/` package provides topic prediction for news content.

**Entity-level sentiment**

The `src/entity_sentiment/` package handles sentiment associated with extracted entities, allowing sentiment to be analyzed in relation to a particular company or entity.

**Analysis pipeline**

`src/pipeline.py` coordinates the analysis workflow. It brings together the reusable production components and manages article analysis and persistence through the application layer.

**Database layer**

The `src/database/` package contains SQLAlchemy models, database sessions, CRUD operations, and analytics-related functionality.

---

## 5. Forecasting System

The forecasting component analyzes historical news activity and sentiment patterns.

It is designed to forecast news-related time series, such as article volume and sentiment activity, rather than market prices.

### Registered forecasting experiments

The forecasting model registry exposes the following nine model implementations:

| Experiment | Model |
|---|---|
| EXP-01a | Naive |
| EXP-01b | Seasonal naive |
| EXP-02a | Moving Average (3) |
| EXP-02b | Moving Average (7) |
| EXP-03a | Simple Exponential Smoothing |
| EXP-03b | Holt-Winters |
| EXP-04a | ARIMA |
| EXP-04b | ARIMA with weekend handling |
| EXP-05 | XGBoost with lag features |

The model functions are available through:

`src/forecasting/models.py`

The forecasting pipeline is implemented in:

`src/forecasting_pipeline.py`

The pipeline can use historical data retrieved through the forecasting data service or supplied history, generates forecasts for the requested horizon, evaluates results when validation data is available, and persists forecast runs and forecast records.

### Forecast evaluation

The evaluation package provides:

- MAE — Mean Absolute Error.
- RMSE — Root Mean Squared Error.
- WAPE — Weighted Absolute Percentage Error.
- MAPE — Mean Absolute Percentage Error.
- sMAPE — Symmetric Mean Absolute Percentage Error.
- Backtesting.
- Forecast diagnostics.
- Prediction intervals.
- Evaluation result reporting.

Model selection should be based on validation results and backtesting. The test partition is kept separate for final holdout evaluation rather than being used to select the model.

---

## 6. Model Tracking and Registry

NewsPulse-AI integrates MLflow for experiment tracking and model management.

The production integration is organized under:

`src/model_registry/`

| Module | Responsibility |
|---|---|
| `tracking.py` | MLflow experiment and run tracking |
| `registry.py` | Model registry operations |
| `metadata.py` | Model metadata management |

MLflow is used to track experiments, evaluation results, artifacts, and model-related metadata.

### Start the local MLflow server

Run this in a separate terminal:

```powershell
conda activate NewsPulse-AI
cd C:\Users\ASUS\Desktop\AI_Projects\NewsPulse-AI

mlflow server `
    --host 127.0.0.1 `
    --port 5000 `
    --backend-store-uri sqlite:///./mlflow.db `
    --artifacts-destination ./mlartifacts
```

Set the tracking URI in the application terminal:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
```

MLflow health endpoint:

`http://127.0.0.1:5000/health`

---

## 7. PostgreSQL Database

PostgreSQL is used for persistent storage of application data, NLP analysis results, entity information, and forecasting results.

The database layer uses SQLAlchemy.

### Main database tables

| Table | Purpose |
|---|---|
| `articles` | Stores news articles |
| `companies` | Stores company records |
| `company_aliases` | Stores company aliases |
| `analysis_runs` | Tracks article analysis runs |
| `article_predictions` | Stores article-level predictions |
| `entity_mentions` | Stores extracted entity mentions |
| `entity_sentiments` | Stores entity-level sentiment |
| `forecast_runs` | Stores forecasting execution records |
| `forecasts` | Stores forecast observations |

The database session, models, CRUD operations, and analytics functionality are maintained in `src/database/`.

---

## 8. FastAPI Backend

The FastAPI application exposes the production analysis and forecasting functionality through REST endpoints.

The API is organized under `api/`.

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Application root |
| GET | `/api/v1/health` | Application and dependency health |
| POST | `/api/v1/articles/analyze` | Submit an article for analysis |
| GET | `/api/v1/articles` | Retrieve article records |
| POST | `/api/v1/forecasts` | Generate a forecast |
| GET | `/api/v1/forecasting/models` | Retrieve available forecasting models |

### Start the API locally

```powershell
conda activate NewsPulse-AI
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

API health check:

`http://127.0.0.1:8000/api/v1/health`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

The health endpoint reports application pipeline and database availability.

---

## 9. React Dashboard

The frontend is implemented using React and Vite.

The dashboard provides a user-facing interface for interacting with the NewsPulse-AI backend.

### Dashboard capabilities

- Application and API health information.
- Database and pipeline status.
- Article analysis submission.
- Article history and analysis results.
- Forecasting target and model selection.
- Forecast horizon configuration.
- Forecast result visualization.
- Time-series charts and analytical summaries.

### Frontend technologies

- React
- Vite
- Recharts
- Lucide
- Oxlint

### Start the frontend locally

```powershell
cd frontend
npm ci
npm run dev
```

The local development server uses:

`http://127.0.0.1:5173`

The Vite development configuration proxies `/api` requests to the FastAPI service at `http://127.0.0.1:8000`.

### Frontend production checks

```powershell
npm run lint
npm run build
```

---

## 10. DVC: Data and Model Versioning

DVC is used to version datasets and model artifacts independently of ordinary Git file storage.

The project has an existing DVC remote named `localstorage`, configured outside the project repository.

### Existing tracked artifacts

The DVC-managed paths include:

- `models/`
- `data/raw/`
- `data/interim/`
- `data/processed/`
- `data/external/`

The corresponding `.dvc` pointer files are maintained in the Git repository.

### DVC configuration files

| File | Purpose |
|---|---|
| `.dvc/config` | DVC project configuration |
| `.dvc/config.local` | Local remote configuration |
| `models.dvc` | Model artifact tracking |
| `data/raw.dvc` | Raw dataset tracking |
| `data/interim.dvc` | Interim dataset tracking |
| `data/processed.dvc` | Processed dataset tracking |
| `data/external.dvc` | External dataset tracking |
| `params.yaml` | Forecasting configuration parameters |
| `dvc.yaml` | DVC pipeline stage configuration |

### Useful DVC commands

```powershell
# Display configured remotes
dvc remote list

# Check data and pipeline status
dvc status

# Check local cache against the configured remote
dvc status -c

# Push tracked data and model artifacts
dvc push

# Pull tracked data and model artifacts
dvc pull
```

The configured local remote is machine-specific. A GitHub Actions runner cannot access a local Windows filesystem remote unless that storage is separately made accessible to the runner.

---

## 11. Docker Deployment

The application is containerized using Docker and Docker Compose.

### Docker project structure

```text
docker/
├── Dockerfile
├── Dockerfile.ci-api
├── Dockerfile.ci-frontend
├── docker-compose.yaml
└── nginx.conf

docker-requirements.txt
.dockerignore
.env.docker
```

### Container architecture

| Service | Purpose | Host port |
|---|---|---|
| PostgreSQL | Persistent application database | 5433 |
| FastAPI | Backend service | 8001 |
| Nginx / React | Frontend and API reverse proxy | 8080 |

The application uses a persistent Docker volume for PostgreSQL data.

### Start the Docker application

From the project root:

```powershell
docker compose -f docker/docker-compose.yaml --env-file .env.docker up -d --build
```

### Check running containers

```powershell
docker compose -f docker/docker-compose.yaml ps
```

### Check API health

```powershell
Invoke-RestMethod http://127.0.0.1:8001/api/v1/health
```

### Access the application

- Frontend: `http://127.0.0.1:8080`
- API: `http://127.0.0.1:8001`
- API documentation: `http://127.0.0.1:8001/docs`
- PostgreSQL: `127.0.0.1:5433`

### Stop the application

```powershell
docker compose -f docker/docker-compose.yaml down
```

This command stops and removes the Compose containers and network but preserves the named PostgreSQL data volume. Do not add `-v` when you want to preserve database data.

---

## 12. Docker Hub Images

The production images are published to Docker Hub.

| Service | Image |
|---|---|
| API | `amiitkr/newspulse-api:latest` |
| Frontend | `amiitkr/newspulse-frontend:latest` |

Pull the published images:

```powershell
docker pull amiitkr/newspulse-api:latest
docker pull amiitkr/newspulse-frontend:latest
```

The Docker Compose configuration can build the services locally, while the published images provide registry-based distribution.

---

## 13. CI/CD with GitHub Actions

The project uses GitHub Actions for automated testing, frontend validation, and Docker image publishing.

Workflow:

`.github/workflows/ci-cd.yml`

### CI/CD stages

**1. Python tests**

- Set up Python 3.11.
- Install Python dependencies.
- Install CPU-compatible PyTorch.
- Compile the application source and API modules.
- Execute the automated Python test suite.

**2. Frontend checks**

- Set up Node.js.
- Install frontend dependencies using `npm ci`.
- Run Oxlint.
- Build the production frontend.
- Upload the frontend build artifact for the image-publishing job.

**3. Docker image publishing**

- Run after the Python and frontend jobs succeed.
- Authenticate with Docker Hub using GitHub repository secrets.
- Build the API and frontend images.
- Tag images with `latest` and the commit SHA.
- Publish images to Docker Hub.

### GitHub Actions secrets

The workflow uses the following repository secrets:

| Secret | Purpose |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub account username |
| `DOCKERHUB_TOKEN` | Docker Hub access token |

Secrets are configured in GitHub repository settings and are not stored in source code.

The CI/CD workflow has been run successfully end-to-end, including image publishing.

---

## 14. Testing and Verification

The project includes automated tests for the forecasting and evaluation components, along with integration verification for the application workflow.

### Verified automated test results

| Test module | Result |
|---|---:|
| Evaluation metrics | 7 passed |
| Backtesting | 13 passed |
| Diagnostics | 24 passed |
| Prediction intervals | 21 passed |
| Evaluation integration | 27 passed |
| Forecasting models | 41 passed |
| Forecasting pipeline | 30 passed |
| **Total** | **163 passed** |

The final recorded local test command was:

```powershell
python -m pytest -q tests
```

Result:

```text
163 passed
```

### Additional verification

The following checks were also completed:

- Python source compilation.
- Application module import checks.
- Package export checks.
- PostgreSQL integration.
- Article analysis and database persistence.
- Entity extraction and entity sentiment persistence.
- Forecast generation and forecast persistence.
- Evaluation and diagnostics integration.
- MLflow experiment and artifact integration.
- API health checks.
- React lint and production build.
- Docker container health checks.
- Docker-based article analysis.
- Docker-based forecasting.
- GitHub Actions CI/CD and Docker Hub publishing.

---

## 15. Repository Structure

The main repository layout is organized as follows:

```text
NewsPulse-AI/
│
├── api/
│   └── main.py
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── external/
│
├── docker/
│   ├── Dockerfile
│   ├── Dockerfile.ci-api
│   ├── Dockerfile.ci-frontend
│   ├── docker-compose.yaml
│   └── nginx.conf
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.js
│
├── models/
│
├── notebooks/
│   └── NB01–NB12
│
├── reports/
│
├── scripts/
│
├── src/
│   ├── data/
│   ├── database/
│   ├── entity_sentiment/
│   ├── evaluation/
│   ├── forecasting/
│   ├── model_registry/
│   ├── ner/
│   ├── preprocessing/
│   ├── sentiment/
│   └── topic_classification/
│
├── tests/
│
├── .dvc/
├── .github/
│   └── workflows/
│       └── ci-cd.yml
│
├── .dockerignore
├── .gitignore
├── dvc.yaml
├── params.yaml
├── models.dvc
├── requirements.txt
├── docker-requirements.txt
└── README.md
```

The `.dvc` pointer files for the data directories are maintained at their respective locations in the repository.

---

## 16. Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python 3.11 |
| Data processing | Pandas, NumPy |
| NLP and machine learning | Existing project NLP and ML models |
| Forecasting | Statsmodels, ARIMA, XGBoost, exponential smoothing |
| Backend | FastAPI, Uvicorn |
| Database | PostgreSQL |
| ORM | SQLAlchemy |
| Experiment tracking | MLflow |
| Data/model versioning | DVC |
| Frontend | React, Vite, JavaScript |
| Visualization | Recharts |
| Code quality | Oxlint, Pytest |
| Containerization | Docker, Docker Compose |
| Web server / reverse proxy | Nginx |
| CI/CD | GitHub Actions |
| Image registry | Docker Hub |

---

## 17. Configuration and Security

The project uses environment-based configuration for services and database connections.

Important practices:

- Keep `.env.docker` local and do not commit it.
- Do not commit database passwords or API credentials.
- Store Docker Hub credentials in GitHub repository secrets.
- Keep local MLflow databases and generated tracking artifacts out of Git.
- Keep large datasets and model artifacts under DVC management rather than committing their contents directly to Git.
- Preserve the PostgreSQL Docker volume when stopping or rebuilding containers.

---

## 18. Project Outcome

NewsPulse-AI brings together experimentation, production NLP processing, entity intelligence, sentiment analysis, topic classification, forecasting, evaluation, database persistence, and a user-facing dashboard.

The project includes:

1. A notebook-based experimentation workflow.
2. A modular Python production implementation.
3. An integrated article analysis pipeline.
4. Company/entity extraction and sentiment analysis.
5. A PostgreSQL persistence layer.
6. A multi-model forecasting system.
7. Forecast evaluation and diagnostics.
8. MLflow experiment tracking and registry integration.
9. DVC-based data and model artifact tracking.
10. A FastAPI backend.
11. A React dashboard.
12. Docker-based application deployment.
13. GitHub Actions CI/CD and Docker Hub publishing.

**NewsPulse-AI is designed to transform unstructured news articles into structured, searchable, and analyzable intelligence, while providing forecasting capabilities for historical news and sentiment trends.**