"""
Silver layer — bronze -> cleaned, enriched, partitioned Delta table.

Cleaning rules
--------------
* Drop cancelled and diverted flights.
* Drop rows where ArrDelay is null.
* Outlier removal: |ArrDelay| > 600 min.
* Normalise IATA_Code_Operating_Airline: strip whitespace, upper-case.

Derived features
----------------
* hour          — scheduled departure hour (0-23) from CRSDepTime (HHMM int)
* day_of_week   — "Mon"..."Sun" from FlightDate
* day_of_week_num — 0 (Mon) ... 6 (Sun)
* season        — "winter" | "spring" | "summer" | "autumn"
* route         — "Origin-Dest"
* flight_key    — surrogate PK for MERGE deduplication

MERGE semantics
---------------
Repeated pipeline runs update existing records (when_matched_update_all)
and insert new ones (when_not_matched_insert_all).  The predicate spans
the business key and partition columns.
"""

from __future__ import annotations

import polars as pl
from deltalake import DeltaTable
from loguru import logger

import config



def _transform(bronze_lazy: pl.LazyFrame) -> pl.LazyFrame:
    """Full silver transformation chain — executed lazily."""
    return (
        bronze_lazy
        .filter(pl.col("Cancelled").fill_null(0.0) == 0.0)
        .filter(pl.col("Diverted").fill_null(0.0) == 0.0)
        .filter(pl.col("ArrDelay").is_not_null())
        .filter(pl.col("ArrDelay").abs() <= 600)
        .with_columns(
            pl.col("IATA_Code_Operating_Airline").str.strip_chars().str.to_uppercase(),
        )
        .with_columns(
            pl.col("FlightDate").str.to_date("%Y-%m-%d").alias("FlightDate"),
        )
        .rename({"Year": "year", "Month": "month", "DayOfWeek": "day_of_week_num"})
        .with_columns(
            # CRSDepTime is HHMM int: 1435 -> 14
            (pl.col("CRSDepTime") // 100).cast(pl.Int32).alias("hour"),
            pl.col("FlightDate").dt.strftime("%a").alias("day_of_week"),
            pl.concat_str(
                [pl.col("Origin"), pl.col("Dest")], separator="-"
            ).alias("route"),
        )
        .with_columns(
            pl.when(pl.col("month").is_in([12, 1, 2])).then(pl.lit("winter"))
              .when(pl.col("month").is_in([3, 4, 5])).then(pl.lit("spring"))
              .when(pl.col("month").is_in([6, 7, 8])).then(pl.lit("summer"))
              .otherwise(pl.lit("autumn"))
              .alias("season"),
        )
        .with_columns(
            pl.concat_str(
                [
                    pl.col("FlightDate").cast(pl.Utf8),
                    pl.col("IATA_Code_Operating_Airline"),
                    pl.col("Flight_Number_Operating_Airline").cast(pl.Utf8),
                    pl.col("Origin"),
                    pl.col("Dest"),
                ],
                separator="|",
            ).alias("flight_key")
        )
        .select([c for c in config.SILVER_KEEP_COLS if c != "FlightDate"] + ["FlightDate"])
        .unique(subset=["flight_key"], keep="first")
    )


def _initial_write(df: pl.DataFrame, silver_path: str) -> None:
    """Write silver table for the very first time (table does not exist)."""
    df.write_delta(
        silver_path,
        mode="overwrite",
        delta_write_options={
            "partition_by": ["year", "month"],
            "schema_mode": "overwrite",
        },
    )
    logger.info(f"Silver | initial write | rows={len(df):,}")


def _merge_write(df: pl.DataFrame, silver_path: str) -> None:
    """Upsert new silver data into an existing Delta table via MERGE."""
    dt = DeltaTable(silver_path)

    result = (
        dt.merge(
            source=df.to_arrow(),
            predicate=(
                "s.flight_key = t.flight_key "
                "AND s.year = t.year "
                "AND s.month = t.month"
            ),
            source_alias="s",
            target_alias="t",
        )
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute()
    )
    logger.info(
        f"Silver | MERGE | "
        f"inserted={result.get('num_target_rows_inserted', '?')} "
        f"updated={result.get('num_target_rows_updated', '?')}"
    )


def bronze_to_silver(bronze_path: str, silver_path: str) -> None:
    """
    Full bronze -> silver pipeline entry point.

    Runs the lazy transformation, collects, then either writes (first run)
    or MERGEs (subsequent runs) into the silver Delta table.
    """
    logger.info("Silver | scanning bronze table lazily...")

    bronze_lazy = pl.scan_delta(bronze_path)
    silver_df = _transform(bronze_lazy).collect()

    logger.info(f"Silver | transformed rows: {len(silver_df):,}")

    if DeltaTable.is_deltatable(silver_path):
        _merge_write(silver_df, silver_path)
    else:
        _initial_write(silver_df, silver_path)

    ver = DeltaTable(silver_path).version()
    logger.info(f"Silver | Delta version after write: {ver}")