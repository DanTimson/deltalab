"""
Bronze layer — raw CSV to Delta table.

Each calendar day is appended as a separate Delta commit, producing one version
per day in the transaction log.
"""

import datetime
from pathlib import Path
from loguru import logger
import polars as pl
from deltalake import DeltaTable


_SCHEMA_OVERRIDES: dict[str, type] = {
    "Year":                            pl.Int32,
    "Quarter":                         pl.Int32,
    "Month":                           pl.Int32,
    "DayofMonth":                      pl.Int32,
    "DayOfWeek":                       pl.Int32,
    "Flight_Number_Operating_Airline": pl.Int32,
    "CRSDepTime":                      pl.Int32,
    "CRSArrTime":                      pl.Int32,
    "DepTime":                         pl.Float32,
    "ArrTime":                         pl.Float32,
    "DepDelay":                        pl.Float32,
    "ArrDelay":                        pl.Float32,
    "TaxiOut":                         pl.Float32,
    "TaxiIn":                          pl.Float32,
    "WheelsOff":                       pl.Float32,
    "WheelsOn":                        pl.Float32,
    "Cancelled":                       pl.Float32,
    "Diverted":                        pl.Float32,
    "CRSElapsedTime":                  pl.Float32,
    "ActualElapsedTime":               pl.Float32,
    "AirTime":                         pl.Float32,
    "Distance":                        pl.Float32,
    "CarrierDelay":                    pl.Float32,
    "WeatherDelay":                    pl.Float32,
    "NASDelay":                        pl.Float32,
    "SecurityDelay":                   pl.Float32,
    "LateAircraftDelay":               pl.Float32,
}


def ingest_all_years(csv_dir: str, bronze_path: str,
                     years: list[int] | None = None) -> None:
    """
    Scan CSVs, filter to requested years, then append one day at a time.
    Each FlightDate produces exactly one new Delta version.
    Already-present dates are skipped so the function is idempotent.
    """
    csv_dir_p = Path(csv_dir)
    files = [str(f) for f in sorted(csv_dir_p.rglob("*.csv"))]
    if not files:
        raise FileNotFoundError(f"No CSV files found under {csv_dir_p}")

    lazy = pl.scan_csv(
        files,
        schema_overrides=_SCHEMA_OVERRIDES,
        null_values=["", "NA", "N/A"],
        infer_schema_length=10_000,
        ignore_errors=True,
    )

    if years is not None:
        lazy = lazy.filter(pl.col("Year").is_in(years))

    available_dates = sorted(
        lazy.select("FlightDate").unique().collect()["FlightDate"].drop_nulls().to_list()
    )

    if not available_dates:
        raise RuntimeError(f"No data found for years={years}")

    if DeltaTable.is_deltatable(bronze_path):
        existing = set(
            pl.scan_delta(bronze_path)
            .select("FlightDate").unique().collect()["FlightDate"].to_list()
        )
        target_dates = [d for d in available_dates if d not in existing]
        if not target_dates:
            logger.info("Bronze | all dates already present, nothing to append")
            return
        logger.info(f"Bronze | {len(existing)} dates already present, appending {len(target_dates)} new")
    else:
        target_dates = available_dates
        logger.info(f"Bronze | ingesting {len(target_dates)} dates")

    ingested_at = str(datetime.datetime.utcnow())

    for date in target_dates:
        batch = (
            lazy
            .filter(pl.col("FlightDate") == date)
            .with_columns(pl.lit(ingested_at).alias("_ingested_at"))
            .collect()
        )
        batch.write_delta(
            bronze_path,
            mode="append",
            delta_write_options={"schema_mode": "merge"},
        )
        ver = DeltaTable(bronze_path).version()
        logger.info(f"Bronze | date={date} | rows={len(batch):,} | version={ver}")