# Sales or No Sales
### Building an Intelligent Lakehouse for Retail Sales Forecasting

**CSCI E-103 — Data Engineering for Analytics**  
Harvard Extension School | Group 2 | December 8, 2026

## Project Overview

Sales or No Sales is an end-to-end data engineering, machine learning, and business intelligence project built on Databricks using the Kaggle Corporación Favorita grocery sales dataset.

Our team developed a lakehouse architecture that ingests historical retail data, simulates daily incremental arrivals, transforms data through Bronze and Silver Delta tables, generates sales forecasts using an MLflow-registered model, and produces reporting tables for business intelligence.

The solution demonstrates how a repeatable, orchestrated workflow can transform transactional data into actionable demand forecasts.

**Key implementation outcomes:**
- Approximately 3 million historical sales records
- 54 grocery stores across Ecuador
- 33 product families
- Incremental Bronze → Silver → Gold processing
- MLflow model registration and daily batch scoring
- Forecast-versus-actual evaluation and BI dashboards
- Successful end-to-end Databricks Job orchestration

## Business Objective

Forecast daily sales at the **date × store × product-family** level to support better retail decisions.

Potential applications include inventory replenishment, demand planning, promotional analysis, staffing, and performance monitoring.

While this project uses grocery sales data, its underlying architecture can be adapted to other industries that generate transactional data.

## Team & Responsibilities

| Member | Role | Primary Responsibilities |
|---|---|---|
| Adrian Ries | Data Architect / Lead | Architecture, data modeling, workspace setup, integration, orchestration, future-state design |
| Zac Davis | Data Engineer | Incremental ingestion, Bronze/Silver/Gold pipelines, Delta processing |
| Oakley Yang | Data Engineer | Data engineering development and support |
| Felicia O'Garro | Data Scientist | Engineering-to-Science integration, MLflow, operational scoring, forecast evaluation |
| Pruthvi Godhunkoppalu Rajendra | Data Scientist | Model development, benchmarking, training, validation |
| Ben Yang | BI Analyst | Reporting tables, dashboard development, access-control design |

Detailed individual contributions are documented separately in the course's Group Information Table.

## Dataset

**Source:** Kaggle — Store Sales: Time Series Forecasting (Corporación Favorita)

https://www.kaggle.com/competitions/store-sales-time-series-forecasting

The dataset includes:
- Historical daily sales and promotion information
- Store metadata and geographic attributes
- Oil prices
- Holidays and events
- Daily transaction counts
- Future prediction records

Historical sales data extends through August 15, 2017. Our project simulates incremental arrivals from this historical dataset to test operational daily processing.

The original dataset is not committed to the repository.

## System Architecture

The project uses a Databricks lakehouse with a Medallion Architecture and a separate machine learning workflow.

**Source Data → Landing → Bronze → Silver → MLflow Scoring → Gold Forecasts & Analytics → BI**

### Data Engineering

**Landing and Bronze**
- Simulated daily file arrivals for sales, transactions, and oil data
- Reference data ingestion for relatively static datasets
- Auto Loader and checkpoint-based incremental ingestion
- Raw Delta tables preserving source records and ingestion metadata

**Silver**
- Data typing, validation, deduplication, and standardization
- Incremental processing using Spark Structured Streaming with `availableNow`
- Delta MERGE operations based on business keys
- Quarantine handling for invalid records
- Change Data Feed for downstream incremental processing

**Engineering Gold**
- Business-ready sales aggregates
- Incremental recomputation of affected data
- MERGE-based updates and processing watermarks

### Data Science

The forecasting workflow uses Engineering's Silver tables as its authoritative source through six SQL compatibility views.

These views standardize the data contract without duplicating the underlying Engineering tables.

The Science pipeline includes:
- Time-aware feature engineering with sales lags, rolling averages, promotions, calendar effects, and external factors
- Model benchmarking and chronological validation
- Global LightGBM forecasting across 1,782 store/product-family series
- MLflow experiment tracking and Unity Catalog model registration
- Champion-model selection
- Scheduled-workflow-compatible daily scoring, separate from retraining
- Forecast history and forecast-versus-actual evaluation

**Registered model:**

`final_sales_project_group_2.gold.sales_forecaster`

The operational scorer loads the model using the `champion` alias, allowing a newly approved model version to replace the previous champion without changing the scoring notebook.

### Business Intelligence

The BI component provides:
- Forecast-versus-actual reporting
- Forecast accuracy metrics
- Store-level and product-family analysis
- Sales trends and promotional insights
- Reporting-table refresh workflows
- Analyst and executive access-control design

The exported dashboard definition is included in the repository as:

`notebooks/Retail Forecast Analytics Dashboard.lvdash.json`

**Integration note:** The successfully orchestrated BI refresh retains its existing development-schema reporting configuration, while the integrated Data Science workflow writes shared forecast outputs to the `gold` schema. Aligning the final BI reporting lineage with the shared Science Gold tables is a remaining integration enhancement.

## Model Performance

The final presentation reports the following results:

| Metric | Result |
|---|---|
| Selected algorithm | Global LightGBM |
| Validation RMSLE | 0.397 |
| Held-out test RMSLE | 0.405 |
| Improvement over best statistical baseline on test | 22.6% |
| Held-out test WAPE | 13.4% |
| Forecast horizon | 16 days |
| Store/product-family series | 1,782 |
| Forecasts per daily scoring run | 28,512 |

### Operational Forecast Evaluation

The simulated daily scoring workflow also retains forecasts and compares them with actual sales as subsequent dates arrive.

The presentation reports these operational results through **August 12, 2017**:

| Metric | Result |
|---|---|
| Matched forecasts evaluated | 162,162 |
| Operational RMSLE | 0.501 |
| WAPE | 17.6% |
| Forecast bias | −9.1% |

The operational metrics differ from held-out test results. One important limitation is that future promotion information was not available to the simulated daily scorer in the same way it was available during offline evaluation.

Integrating planned promotion data ahead of each forecasting date is therefore a priority future enhancement.

## Automated Jobs & Orchestration

Our workflows are implemented as Databricks Jobs using serverless compute.

The daily parent workflow executes three dependent stages:

1. **Engineering:** Simulate daily arrival and process Bronze, Silver, and Engineering Gold.
2. **Data Science:** Load the registered champion model, generate forecasts, and update forecast evaluation outputs.
3. **Business Intelligence:** Refresh reporting tables for the dashboard.

The parent workflow has completed successfully in approximately **six minutes**.

Additional Job configurations support model development and recurring historical-data processing.

### Job Configuration Evidence

The `docs/` directory contains exported configuration snapshots of five Databricks Jobs:

| Configuration file | Purpose |
|---|---|
| `engineering_daily_pipeline.yml` | Daily Engineering ingestion and transformations |
| `daily_scoring.yml` | Daily Science model scoring |
| `bi_daily_refresh.yml` | BI reporting refresh |
| `daily_end_to_end.job.yml` | Parent workflow orchestration |
| `sales_forecasting_daily` | Additional forecasting workflow configuration |

These files document the implemented Job settings and task dependencies. They are exported workspace configurations, not yet a complete deployable Databricks Declarative Automation Bundle.

The repository includes the source notebooks referenced by the Jobs.

## Unity Catalog & Data Governance

Our shared Unity Catalog is:

`final_sales_project_group_2`

The principal schemas include:

| Schema | Purpose |
|---|---|
| `favorita` | Engineering-managed Bronze, Silver, and aggregate data |
| `silver` | Shared Science-facing SQL views |
| `gold` | Forecasts, evaluation results, and analytical outputs |
| `dev_felicia` | Development and existing BI reporting artifacts |
| `dev_oakley` | Development workspace schema |

The physical table and view inventory is available in:

`docs/unity_catalog_inventory.csv`

The inventory was exported from Unity Catalog metadata and records the objects visible to the querying identity.

Unity Catalog is also used to manage the registered forecasting model and its access permissions.

## Technology Stack

| Technology | Application |
|---|---|
| Databricks Serverless | Cloud execution and workflow orchestration |
| Apache Spark / PySpark | Distributed processing and transformation |
| Delta Lake | Transactional tables, MERGE, Change Data Feed |
| Auto Loader / Structured Streaming | Incremental ingestion and micro-batch processing |
| Unity Catalog | Data organization, governance, model registry |
| MLflow | Experiment tracking and model lifecycle management |
| LightGBM | Sales forecasting |
| Databricks SQL & Dashboards | Reporting and visualization |
| Python / SQL | Engineering, analytics, and orchestration code |
| GitHub | Version control, feature branches, pull requests |

## Repository Structure

```text
csci-e103-sales-project/
├── docs/
│   ├── architecture.md
│   ├── engineering_daily_pipeline.yml
│   ├── daily_scoring.yml
│   ├── bi_daily_refresh.yml
│   ├── daily_end_to_end.job.yml
│   ├── sales_forecasting_daily
│   └── unity_catalog_inventory.csv
├── notebooks/
│   ├── monitoring/
│   │   └── 01_pipeline_health.ipynb
│   ├── 00_config.py
│   ├── 00_feature_lib.py
│   ├── 00a_silver_views.ipynb
│   ├── 01_simulate_landing.py
│   ├── 01_data_and_baselines.py
│   ├── 02_bronze_ingest.py
│   ├── 02_features_and_lightgbm.py
│   ├── 03_silver_stream.py
│   ├── 03_batch_scoring.py
│   ├── 04_gold_merge.py
│   ├── 04_bi_daily_reporting.py
│   ├── 04a_bi_inline_dashboard.py
│   ├── 05_bi_security_setup.py
│   └── Retail Forecast Analytics Dashboard.lvdash.json
├── src/
├── tests/
├── README.md
└── .gitignore
```

Additional source and supporting files are included in the repository.

## Development & Collaboration

The team used a GitHub feature-branch workflow integrated with Databricks Git folders.

1. Develop changes on individual feature branches.
2. Commit and push notebook or source changes.
3. Open pull requests into `main`.
4. Review and merge approved changes.
5. Run and validate shared Databricks workflows.

Databricks data tables, models, and runtime state exist independently of Git branches. Changes to shared data resources may affect other team members even when notebook development occurs on separate branches.

Operational Job configurations were managed in Databricks and exported to the repository for documentation.

## Validation & Monitoring

The implementation includes engineering data-quality checks, processing watermarks, incremental ingestion logs, model evaluation, and Databricks Job execution history.

The repository also includes:

`notebooks/monitoring/01_pipeline_health.ipynb`

This notebook provides read-only checks of important pipeline components, including ingestion status, layer availability, model-output health, and cross-team integration.

Successful Job execution demonstrates workflow orchestration. Validation of downstream data lineage and freshness remains a separate responsibility.

## Future Enhancements

### 1. Real-Time Data Integration

Replace simulated file arrivals with operational POS or CDC sources, potentially using Kafka or Kinesis with Structured Streaming.

Handle late events, deduplication, replay, and event-time processing while evaluating whether continuous ingestion is justified by the business's forecasting cadence.

### 2. CI/CD & Environment Management

Extend the current GitHub feature-branch and pull-request workflow into automated deployment and testing.

A proposed production approach includes:
- **Terraform:** Provision Databricks workspaces, infrastructure, identities, and foundational resources.
- **Databricks Declarative Automation Bundles (DABs):** Manage application Jobs and pipelines as deployable, version-controlled definitions.
- **GitHub Actions:** Validate changes and automate approved deployments.
- **Environment separation:** Establish development, staging, and production configurations.

These capabilities are proposed future enhancements and are not claimed as fully implemented CI/CD.

### 3. Disaster Recovery

Develop and test procedures for restoring source data, Delta tables, workflow state, and Job configurations.

Initial proposed objectives:
- **RPO:** No more than one hour of data loss
- **RTO:** Restoration within four hours

These are design targets, not validated recovery guarantees.

### 4. Model & Business Enhancements

- Incorporate planned promotions before the forecast date.
- Monitor prediction error and data drift.
- Automate challenger evaluation and controlled champion promotion.
- Complete the shared Gold-to-BI reporting integration.
- Expand to other locations, industries, and demand-planning applications.

## Project Deliverables & Evidence

| Deliverable | Location |
|---|---|
| Architecture and design documentation | `docs/architecture.md` |
| Implemented Job definitions | `docs/*.yml` and additional Job configuration |
| Unity Catalog object inventory | `docs/unity_catalog_inventory.csv` |
| Engineering source | `notebooks/` |
| Data Science and MLflow workflows | `notebooks/` |
| BI reporting and dashboard | `notebooks/` |
| Pipeline monitoring | `notebooks/monitoring/` |
| Reusable utilities | `src/` and supporting notebooks |
| Project tests | `tests/` |
| Presentation, contribution records, and individual evaluations | Course submission / shared Drive, as applicable |

## Project Status

**Final implementation completed — December 8, 2026.**

The team has implemented and successfully executed a Databricks workflow integrating incremental data engineering, MLflow-based batch scoring, and BI reporting refresh.

The project demonstrates a working foundation for operational demand forecasting, with documented next steps toward production-grade CI/CD, governance, reliability, and scalability.

---

**Harvard Extension School — CSCI E-103 — Group 2**  
*Sales or No Sales: Building an Intelligent Lakehouse for Retail Sales Forecasting*
