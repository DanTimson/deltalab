"""
Bronze layer — raw CSV to Delta table.

Loads all CSVs from the raw directory, extracts year from Year column,
and appends one batch per year so Delta version history reflects incremental
data arrival. Year is read from data rather than inferred from filenames.
"""

import datetime
from pathlib import Path
from loguru import logger
import polars as pl
from deltalake import DeltaTable


_SCHEMA_OVERRIDES: dict[str, type] = {
    "Year":                          pl.Int32,
    "Quarter":                       pl.Int32,
    "Month":                         pl.Int32,
    "DayofMonth":                    pl.Int32,
    "DayOfWeek":                     pl.Int32,
    "Flight_Number_Operating_Airline": pl.Int32,
    "CRSDepTime":                    pl.Int32,
    "CRSArrTime":                    pl.Int32,
    "DepTime":                       pl.Float32,
    "ArrTime":                       pl.Float32,
    "DepDelay":                      pl.Float32,
    "ArrDelay":                      pl.Float32,
    "TaxiOut":                       pl.Float32,
    "TaxiIn":                        pl.Float32,
    "WheelsOff":                     pl.Float32,
    "WheelsOn":                      pl.Float32,
    "Cancelled":                     pl.Float32,
    "Diverted":                      pl.Float32,
    "CRSElapsedTime":                pl.Float32,
    "ActualElapsedTime":             pl.Float32,
    "AirTime":                       pl.Float32,
    "Distance":                      pl.Float32,
    "CarrierDelay":                  pl.Float32,
    "WeatherDelay":                  pl.Float32,
    "NASDelay":                      pl.Float32,
    "SecurityDelay":                 pl.Float32,
    "LateAircraftDelay":             pl.Float32,
}


def _read_csv(path: Path) -> pl.DataFrame:
    return pl.read_csv(
        path,
        schema_overrides=_SCHEMA_OVERRIDES,
        null_values=["", "NA", "N/A"],
        ignore_errors=True,
        infer_schema_length=10_000,
    ).with_columns(
        pl.lit(path.name).alias("_source_file"),
        pl.lit(str(datetime.datetime.utcnow())).alias("_ingested_at"),
    )


def ingest_all_years(csv_dir: str, bronze_path: str,
                     years: list[int] | None = None) -> None:
    """
    Load all CSVs from csv_dir, split by year from Year column, append each year
    as a separate Delta commit.  Explicit `years` filters to a subset.
    """
    csv_dir_p = Path(csv_dir)
    files = sorted(csv_dir_p.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found under {csv_dir_p}")

    logger.info(f"Bronze | reading {len(files)} file(s)...")
    df = pl.concat([_read_csv(f) for f in files], how="diagonal_relaxed")

    # Year is already a dedicated column in BTS data
    df = df.with_columns(
        pl.col("Year").cast(pl.Int32).alias("_year")
    )

    available_years = sorted(df["_year"].drop_nulls().unique().to_list())
    target_years = [y for y in available_years if years is None or y in years]

    if not target_years:
        raise RuntimeError(
            f"No data found for years {years}. Available: {available_years}"
        )

    logger.info(f"Bronze | ingesting years: {target_years}")

    if DeltaTable.is_deltatable(bronze_path):
        existing = set(
            pl.scan_delta(bronze_path)
            .select("Year")
            .unique()
            .collect()["Year"]
            .to_list()
        )
        target_years = [y for y in target_years if y not in existing]
        if not target_years:
            logger.info("Bronze | all years already present, nothing to append")
            return
        logger.info(f"Bronze | skipping existing years, appending: {target_years}")

    for year in target_years:
        batch = df.filter(pl.col("_year") == year).drop("_year")
        batch.write_delta(
            bronze_path,
            mode="append",
            delta_write_options={"schema_mode": "merge"},
        )
        ver = DeltaTable(bronze_path).version()
        logger.info(f"Bronze | year={year} | rows={len(batch):,} | version={ver}")