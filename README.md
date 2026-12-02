# Olist Ecommerce Analytics & Decision Support

Constrained, evidence-first analytics for ecommerce operations, with a 14-page BI application and a local AI assistant. The public demo runs on **synthetic data only** and is designed for reproducible, offline review.

> **Release candidate:** `v1.0.1-rc1` · **AI application:** `s14_1.0.3`
> **Historical versions:** project `v1.0.0` · AI `s14_1.0.2`
> Version source of truth: [`config/phase16_4_version.json`](config/phase16_4_version.json)

---

## 1. Project Overview

This project demonstrates an end-to-end ecommerce analytics stack: data quality and warehouse modeling, customer and seller analytics, logistics and customer-experience research, machine learning, strategy and experiment design, a Streamlit BI application, and a constrained local-LLM assistant.

The repository contains two clearly separated distributions:

| Distribution | Data | Purpose |
|---|---|---|
| **Public Demo** | 9 fixed-seed synthetic CSVs in `artifacts/public_demo/` | Portfolio, review, and reproducible demo |
| **Full Research Version** | Private Olist-derived research assets | Local research and formal acceptance (not published) |

The public repository does **not** contain real customer records, real order records, private research reports, database credentials, model weights, or historical release ZIP files.
Real research data, real customer/order records, and private reports are not included in the public repository.

## 2. Key Features

- Data-quality checks and a MySQL 8 warehouse model for orders, items, payments, reviews, sellers, products, and logistics.
- Customer analytics: RFM, retention, repurchase, cohort and survival analysis.
- Seller, category, logistics, and customer-experience analytics.
- Frozen machine-learning evaluation for logistics risk and repurchase propensity.
- Strategy simulation, resource optimization, and experiment sample-size / power analysis.
- 14-page Streamlit BI with a stable FastAPI contract (**50 BI operations**).
- Constrained AI assistant with intent routing, a local knowledge index, tool calls, evidence IDs, and numeric verification (**13 AI operations**).
- Typed-plan Text-to-SQL with SQLGlot AST policy, one-use plans, row limits, and isolated execution.
- Safe refusals for destructive SQL, arbitrary table access, and customer-identifier requests.

## 3. System Architecture

```text
                         ┌─────────────────────────────┐
                         │        Public Demo          │
                         │  artifacts/public_demo      │
                         │  9 synthetic CSVs (fixed    │
                         │  seed, SHA256 manifest)     │
                         └──────────────┬──────────────┘
                                        │ copy to data/raw for local demo
                                        ▼
┌──────────────┐    HTTP     ┌──────────────────┐    read-only    ┌──────────────┐
│  BI UI       │────────────▶│  BI API          │────────────────▶│  Local data  │
│  Streamlit   │             │  FastAPI (50)    │                 │  CSV / MySQL │
└──────────────┘             └──────────────────┘                 └──────────────┘
                                      ▲
                                      │ tool calls (BI API only)
┌──────────────┐    HTTP     ┌──────────────────┐
│  AI UI       │────────────▶│  AI API overlay  │──▶ knowledge index (BM25/hybrid)
│  Streamlit   │             │  FastAPI (13 AI) │──▶ constrained SQL executor
└──────────────┘             └──────────────────┘
```

- **BI UI → BI API → data**: the BI UI never connects to a database directly.
- **AI UI → AI API → BI API**: AI tools call the BI API for business metrics; they do not bypass it with the BI database account.
- **AI API → SQL executor**: formal SQL, when enabled, uses the dedicated read-only AI account and typed plans only.

## 4. Technology Stack

| Layer | Technologies |
|---|---|
| Language / runtime | Python 3.13, PowerShell 7 (Windows 10/11) |
| Data processing | pandas, NumPy, SciPy, statsmodels, scikit-learn |
| Warehouse | MySQL 8.0.36 (optional for the public demo), SQLAlchemy, PyMySQL |
| BI API | FastAPI, Uvicorn, Pydantic |
| BI UI | Streamlit, Plotly |
| AI assistant | FastAPI overlay, local Qwen models (optional), BGE-M3 knowledge index (optional), BM25 / dense / hybrid retrieval |
| SQL safety | SQLGlot AST policy, typed plans, read-only execution |
| Testing | pytest, Playwright (Edge) |

## 5. Project Structure

```text
.
├─ app/                     Streamlit BI and AI pages
├─ backend/                 FastAPI BI/AI APIs, repository and decision services
├─ src/                     Analytics, machine-learning, strategy and AI modules
├─ scripts/                 Launchers, validation and maintenance tools
├─ sql/                     Warehouse and analysis SQL
├─ tests/                   Public test subset
├─ config/                  Version registry and public configuration
├─ docs/                    Public API, user and delivery documentation
├─ artifacts/public_demo/   Verified synthetic demo CSVs + manifest
├─ requirements-*.txt       Pinned dependency sets
└─ README.md
```

The following are local-only and excluded from Git: `data/output/`, `data/raw/`, `models/`, `.bi_deps/`, `.bi_runtime/`, runtime logs, historical ZIPs, and private research reports.

## 6. Installation

Prerequisites: Python 3.13, PowerShell 7 (or PowerShell 5.1), and optional MySQL 8 for the full research version.

```powershell
cd <project-root>
python -m pip install -r requirements-lock.txt
```

The dependency sets are split for review:

- `requirements-bi.txt` — BI API/UI and data processing
- `requirements-ai.txt` — AI assistant and retrieval
- `requirements-ci.txt` — test and CI tooling
- `requirements-lock.txt` — combined lock file

No network-policy bypass is required or supported. If your host blocks package installation, use an already-provisioned Python environment.

## 7. Configuration

The public demo is configured through environment variables:

```powershell
$env:OLIST_PUBLIC_DEMO = '1'          # synthetic demo notice and demo boundary
$env:OLIST_BI_DATA_SOURCE = 'FROZEN_DEMO'
$env:OLIST_AI_ENABLE_MODEL = '0'      # deterministic ModelOff mode
$env:OLIST_AI_SQL_MODE = 'DISABLED'   # no SQL execution in the public demo
```

Optional full-research configuration uses `OLIST_BI_MYSQL_*` and `OLIST_AI_MYSQL_*` variables. Never commit secrets. `.env`, `.streamlit/secrets.toml`, `*.pem`, `*.key`, and database passwords are ignored by Git.

Ports are passed explicitly to the launchers and must differ between the BI and AI APIs.

## 8. Quick Start

The public demo reads the synthetic CSVs from `data/raw/`. Copy the verified assets there once:

```powershell
New-Item -ItemType Directory -Force data\raw | Out-Null
Copy-Item artifacts\public_demo\data\raw\*.csv data\raw\ -Force
```

Start the BI service pair:

```powershell
python -m scripts.dashboard_lifecycle start --data-source FROZEN_DEMO --api-port 8000 --ui-port 8501
```

Start the AI service pair (it verifies the BI API first):

```powershell
python -m scripts.ai_dashboard start --source FROZEN_DEMO --sql-mode DISABLED --api-port 8014 --ui-port 8514 --bi-api-port 8000 --model-off
```

Open:

- BI: `http://127.0.0.1:8501`
- AI: `http://127.0.0.1:8514/ai`
- BI API docs: `http://127.0.0.1:8000/docs`
- AI API docs: `http://127.0.0.1:8014/docs`

Stop:

```powershell
python -m scripts.ai_dashboard stop --api-port 8014
python -m scripts.dashboard_lifecycle stop
```

The launchers only stop processes they registered and verified; they do not terminate other Python or Edge processes.

## 9. BI Dashboard

The BI application exposes 14 pages:

1. Overview
2. Sales and orders
3. Customer value and RFM
4. Retention, repurchase and survival
5. Products and categories
6. Sellers
7. Logistics fulfillment
8. Customer satisfaction and text analytics
9. Logistics machine learning
10. Repurchase machine learning
11. Strategy simulation
12. Resource optimization
13. A/B experiment workbench
14. Data governance and monitoring

The public demo supports **Overview**, **Sales**, **Governance**, and the **AI assistant**. Pages that require private frozen research assets show an explicit `REQUIRED_ASSET_MISSING` message instead of fabricated data.

## 10. AI Intelligent Analytics

The AI assistant is deterministic in **ModelOff** mode:

- natural-language intent routing;
- BI tool calls with evidence IDs and source versions;
- numeric verification against the BI API response;
- BM25 / hybrid knowledge retrieval with citations (requires the private knowledge index; not shipped in the public repo);
- typed-plan Text-to-SQL validation (SQL execution disabled in the public demo);
- safe refusal of destructive SQL and customer-identifier requests.

The optional local model is not required for the public demo and is not shipped with the repository. When enabled locally, it only assists with bounded ranking, evidence selection and plan confirmation; the deterministic checks remain authoritative.

## 11. Synthetic Demo Dataset

`artifacts/public_demo/` contains:

- **9 synthetic CSV files**;
- **6,438 rows total**;
- fixed random seed **20261130**;
- a `manifest.json` with per-file SHA256, row counts, column lists and `data_nature: SYNTHETIC_DEMO`.

The synthetic IDs are generated from a fixed hash prefix and do not copy real customer, order, product or seller identifiers. Verify the assets with:

```powershell
python scripts/phase16_4_public_demo_validation.py --public-root <public-demo-root>
```

The validator refuses a full-research root (one containing `data/output` research CSVs) so that real data cannot be mistaken for the public demo.

## 12. Testing

```powershell
$env:PYTHONPATH = "<project-root>/.bi_deps;<project-root>"
python -m pytest -q -ra tests
```

The public repository includes a public test subset covering API contracts, SQL safety, evidence, missing-asset handling, and local-service security. The full research verification suite and its locked datasets remain private. Test results depend on the optional dependencies installed in your environment.

## 13. Security and Data Privacy

- No real customer, order, seller, or product records are published.
- The public demo uses only the verified synthetic assets in `artifacts/public_demo/`.
- No database passwords, API keys, private keys, or model weights are committed.
- `.env`, `secrets.toml`, `data/output/`, `data/raw/`, `models/`, `.bi_deps/`, `.bi_runtime/`, logs, backups, and historical ZIPs are excluded by `.gitignore`.
- SQL execution is disabled by default in the public demo; dangerous and customer-identifier requests are refused.
- `reports/15_project_final_report.md` and `docs/portfolio.md` are private full-research documents and are intentionally excluded from the public release.

## 14. Limitations

- The public demo uses synthetic data; its numbers are not real Olist results.
- The public demo does not include the private MySQL warehouse, real research datasets, model weights, or historical release archives.
- The private knowledge index is not included; deterministic tool answers work, but knowledge citations require the full-research package.
- Only Overview, Sales, Governance, and the AI ModelOff assistant are supported in the public demo; other pages require the private full research version.
- Text-to-SQL is limited to constrained typed plans, not arbitrary SQL generation.
- Three experience datasets in the private research version remain `SCHEMA_CONTRACT_PENDING`.
- The project is an offline decision-support system, not a production automation or trading system.

## 15. Future Development

- Complete the remaining experience-dataset schema contracts in the private research version.
- Expand the synthetic demo to cover more BI pages without exposing research metrics.
- Add packaging and one-command public-demo bootstrap.
- Extend CI to the public test subset and documentation checks.
- Continue hardening the constrained SQL and evidence contracts.

---

## License and Data Notice

The original Olist dataset is a public ecommerce dataset. The public demo in this repository is synthetic and is not a copy of real customer records. The private full-research distribution is not part of this repository.
