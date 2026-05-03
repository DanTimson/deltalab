# Lab 3 — Lakehouse на Polars + Delta Lake

Flight delay prediction pipeline: **Bronze -> Silver -> Gold -> ML**, with MLflow
tracking and Delta Lake feature coverage.

Dataset: US Flight Delays 2018–2024 (https://www.kaggle.com/datasets/shubhamsingh42/flight-delay-dataset-2018-2024)
Actually contains one month of BTS data; _years source files contain implementation that expected years of data.

---

## Quick start

Requires Kaggle credentials (`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY` env vars).

```bash
# Local
pip install -r requirements.txt
python src/pipeline.py --all

# Docker — start MLflow, then run stages
docker compose up mlflow -d
docker compose run app --all
```

Individual stages:

```bash
docker compose run app --stage clean       # wipe bronze/silver/gold for a full reset
docker compose run app --stage download
docker compose run app --stage bronze
docker compose run app --stage silver
docker compose run app --stage gold
docker compose run app --stage delta-ops
docker compose run app --stage ml

# Time travel: compare mean delay at version 0 vs version 3
docker compose run app --stage time-travel --version-a 0 --version-b 3
```

`--all` is safe to re-run: bronze skips years already present in the Delta table, silver uses MERGE so existing records are updated rather than duplicated. Use `--stage clean` only when a full reset is needed. Data files are written with host user permissions (via `UID`/`GID` passthrough in docker-compose).

After the pipeline completes, Delta tables are in `./data/` on the host. For MLflow:

```bash
mlflow ui --backend-store-uri file:///$(pwd)/mlflow_store/mlruns
```

---

## Incremental ingestion
 
The assignment requires each batch to arrive as a separate append, creating one Delta version per batch to demonstrate real version history. The dataset is January 2024 (~31 days), so splitting by day produces ~31 versions — each day's flights arrive as one commit:
 
```bash
docker compose run app --stage bronze   # appends ~31 daily versions
docker compose run app --stage silver
docker compose run app --stage gold
docker compose run app --stage ml
```
 
Bronze skips dates already present, so re-running is a no-op for ingested data. The notebook shows total version count and a sample of first/last versions.
 
---


## Layer design

### Bronze
CSVs in `data/raw/` are scanned lazily; one calendar day is collected into RAM and appended to the Delta table at a time. Each `FlightDate` produces exactly one new Delta commit:
 
```
version 0    ->  2024-01-01 data appended
version 1    ->  2024-01-02 data appended
...
version ~30  ->  2024-01-31 data appended
```
 
Already-present dates are skipped on re-run. `schema_mode="merge"` allows new columns in later batches without breaking existing versions (demonstrates schema evolution).


### Silver
Lazy transformation chain on bronze:

```python
pl.scan_delta(bronze_path)
  .filter(Cancelled == 0)
  .filter(ArrDelay.is_not_null())
  .filter(ArrDelay.abs() <= 600)
  .with_columns(...)    # hour, day_of_week, season, route, flight_key
  .unique(subset=["flight_key"])
  .collect()
```

Written with `partition_by=["year", "month"]`.
Re-runs use **MERGE** with a partition-aware predicate.

### Gold
Two mart tables rebuilt fully on each run:

| Table | Purpose |
|---|---|
| `gold/delay_aggregates` | Average + p95 ArrDelay by airport / carrier / hour / season |
| `gold/ml_features` | Row-level feature table for ML |

---

## explain()

```python
q = (
    pl.scan_delta("data/silver/flights")
    .filter(pl.col("year") == 2023)
    .filter(pl.col("IATA_Code_Operating_Airline") == "AA")
    .select(["FlightDate", "Origin", "Dest", "IATA_Code_Operating_Airline",
             "ArrDelay", "hour", "season", "route"])
    .group_by(["Origin", "IATA_Code_Operating_Airline"])
    .agg(pl.col("ArrDelay").mean().alias("avg_arr_delay"))
)
print(q.explain(optimized=True))
```

Typical output:

```
 AGGREGATE
 [mean([col("ArrDelay")]) AS "avg_arr_delay"]
 BY [col("Origin"), col("IATA_Code_Operating_Airline")]

   SIMPLE PROJECTION [8 cols]

     FILTER [(col("IATA_Code_Operating_Airline")) == (String(AA))]

       SCAN DELTA [data/silver/flights]
       PROJECT 8/23 COLUMNS               <- (A) projection pushdown
       SELECTION: [(col("year")) == (2023)] <- (B) partition pruning
```

**(A) Projection pushdown** — only the 8 needed columns are deserialised from each Parquet file; the remaining 15 are never read.

**(B) Partition pruning** — `year` is a partition column, so the Delta reader opens only `year=2023/` subdirectories. This does not appear as an explicit node in Polars' plan; it is handled by the `deltalake` reader before Polars sees any files.

`IATA_Code_Operating_Airline` is not a partition column, so its filter is a row-level predicate applied after reading. Z-ORDER on this column clusters row groups so that Parquet min/max statistics can skip non-matching groups.

---

## Partition strategy

Silver and gold are partitioned by `["year", "month"]`. With a single month of data this produces one partition (`year=2024/month=1`), so there is no partition pruning benefit in practice. The structure is still applicable for datasets spanning multiple months and would provide meaningful file elimination as data accumulates.

Z-ORDER on `["Origin", "IATA_Code_Operating_Airline"]` within each partition improves row-group skipping for the most common filter predicates.

---

## Delta features demonstrated

| Feature | Location | Notes |
|---|---|---|
| Append (incremental ingest) | `bronze.py` | One Delta version per year |
| MERGE (upsert) | `silver.py` | Partition-aware predicate on flight_key + year + month |
| OPTIMIZE (compaction) | `delta_ops.py` | `dt.optimize.compact()` |
| Z-ORDER | `delta_ops.py` | `dt.optimize.z_order(["Origin", "IATA_Code_Operating_Airline"])` |
| VACUUM | `delta_ops.py` | `dry_run=True` by default |
| Time travel | `delta_ops.py` | `DeltaTable(path, version=N)` |
| Schema evolution | `bronze.py` + `delta_ops.py` | `schema_mode="merge"` |

---

## ML notes

| Task | Models | Primary metric |
|---|---|---|
| Regression (ArrDelay minutes) | HistGradientBoosting vs RandomForest | RMSE |
| Classification (is_delayed = ArrDelay > 15 min) | HistGradientBoosting vs RandomForest | ROC-AUC |

Features: `IATA_Code_Operating_Airline`, `Origin`, `Dest`, `hour`, `day_of_week_num`, `month`, `season`, `route`, `Distance`, `CRSElapsedTime` — all known at scheduling time.

MLflow UI at `http://localhost:5000`. Each run logs model class, hyperparams, gold table version, metrics, fitted model, and feature importance CSV.
