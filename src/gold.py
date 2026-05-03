"""
Gold layer — silver -> two mart tables.

delay_aggregates
    Average (and p95) ArrDelay grouped by airport, carrier, hour, season,
    day_of_week, and route.  Intended for dashboards / reporting.

ml_features
    Row-level feature table ready for ML ingestion.
    Categorical columns are kept as strings; encoding happens in ml.py.

Both tables are written with mode="overwrite" — gold is always fully
recomputed from silver.  If you want incremental gold, replaceWhere on
year/month partitions is the right approach, but full overwrite keeps the
logic simple and deterministic for a lab.
"""

from __future__ import annotations

import polars as pl
from deltalake import DeltaTable
from loguru import logger

import config


def _build_aggregates(silver_lazy: pl.LazyFrame) -> pl.DataFrame:
    """
    Lazy chain: scan -> filter -> group_by -> agg -> collect.

    Returns a DataFrame with one row per (grouping dimension) combination.
    """
    return (
        silver_lazy
        .filter(pl.col("ArrDelay").is_not_null())
        .group_by(["Origin", "Dest", "IATA_Code_Operating_Airline", "hour", "season", "day_of_week", "month"])
        .agg(
            pl.col("ArrDelay").mean().alias("avg_arr_delay"),
            pl.col("ArrDelay").quantile(0.95).alias("p95_arr_delay"),
            pl.col("ArrDelay").median().alias("median_arr_delay"),
            pl.len().alias("flight_count"),
            (pl.col("ArrDelay") > config.DELAY_THRESHOLD_MIN)
                .mean()
                .alias("delay_rate"),
        )
        .collect()
    )


def _build_ml_features(silver_lazy: pl.LazyFrame) -> pl.DataFrame:
    """Row-level feature table ready for ML ingestion."""
    select_cols = list(dict.fromkeys(
        config.FEATURE_COLS + [config.TARGET_REG, "flight_key", "FlightDate", "year", "month"]
    ))
    return (
        silver_lazy
        .select(select_cols)
        .with_columns(
            (pl.col(config.TARGET_REG) > config.DELAY_THRESHOLD_MIN)
                .cast(pl.Int8)
                .alias(config.TARGET_CLF)
        )
        .drop_nulls(subset=config.FEATURE_COLS)
        .collect()
    )


def silver_to_gold(silver_path: str,
                   gold_agg_path: str,
                   gold_feat_path: str) -> None:
    """
    Build both gold tables from the silver Delta table.
    """
    logger.info("Gold | scanning silver table lazily...")
    silver_lazy = pl.scan_delta(silver_path)

    logger.info("Gold | building delay_aggregates...")
    agg_df = _build_aggregates(silver_lazy)
    agg_df.write_delta(
        gold_agg_path,
        mode="overwrite",
        delta_write_options={"schema_mode": "overwrite"},
    )
    logger.info(f"Gold | delay_aggregates written | rows={len(agg_df):,}")

    logger.info("Gold | building ml_features...")
    feat_df = _build_ml_features(silver_lazy)
    feat_df.write_delta(
        gold_feat_path,
        mode="overwrite",
        delta_write_options={
            "partition_by": ["year", "month"],
            "schema_mode": "overwrite",
        },
    )
    logger.info(f"Gold | ml_features written | rows={len(feat_df):,}")

    feat_ver = DeltaTable(gold_feat_path).version()
    logger.info(f"Gold | ml_features Delta version: {feat_ver}")