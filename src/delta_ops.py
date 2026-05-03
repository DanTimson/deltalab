"""
Delta Lake housekeeping: compaction, z-order, vacuum, time travel,
schema evolution, and explain() pushdown demo.
"""

from __future__ import annotations

import polars as pl
from deltalake import DeltaTable
from loguru import logger

import config


def compact(path: str) -> None:
    """Merge small Parquet files within each partition."""
    logger.info(f"OPTIMIZE compaction: {path}")
    dt = DeltaTable(path)
    metrics = dt.optimize.compact()
    logger.info(
        f"Compaction | files_removed={metrics.get('numFilesRemoved')} "
        f"files_added={metrics.get('numFilesAdded')}"
    )


def z_order(path: str, columns: list[str] | None = None) -> None:
    """
    Cluster rows within Parquet files by `columns`.

    Apply only to non-partition columns; partition columns are already
    physically separated and cannot be z-ordered.
    """
    if columns is None:
        columns = ["Origin", "IATA_Code_Operating_Airline"]

    logger.info(f"Z-ORDER on {columns}: {path}")
    dt = DeltaTable(path)
    metrics = dt.optimize.z_order(columns)
    logger.info(
        f"Z-ORDER | files_removed={metrics.get('numFilesRemoved')} "
        f"files_added={metrics.get('numFilesAdded')}"
    )


def vacuum(path: str,
           retention_hours: int = config.VACUUM_RETENTION_HOURS,
           dry_run: bool = True) -> list[str]:
    """Delete unreferenced files older than retention_hours."""
    logger.info(f"VACUUM | dry_run={dry_run} | retention={retention_hours}h | {path}")
    dt = DeltaTable(path)
    files = dt.vacuum(retention_hours=retention_hours, dry_run=dry_run)
    logger.info(f"VACUUM | {'would remove' if dry_run else 'removed'} {len(files)} file(s)")
    return files


def read_version(path: str, version: int) -> pl.DataFrame:
    """Read a historical Delta table version."""
    logger.info(f"Time travel | reading version={version} of {path}")
    dt = DeltaTable(path, version=version)
    df = pl.from_arrow(dt.to_pyarrow())
    logger.info(f"Time travel | rows={len(df):,} at version {version}")
    return df


def compare_versions(path: str, version_a: int, version_b: int,
                     col: str = "ArrDelay") -> None:
    """Print mean of `col` at two historical Delta versions."""
    for ver in (version_a, version_b):
        df = read_version(path, ver)
        if col in df.columns:
            logger.info(f"Version {ver} | mean {col} = {df[col].mean():.2f} min")
        else:
            logger.warning(f"Version {ver} | column '{col}' not present")


def demo_schema_evolution(path: str) -> None:
    """
    Append one row with a new column (pipeline_version) using schema_mode=merge.
    Existing rows receive null for the new column.
    """
    dt = DeltaTable(path)
    current_version = dt.version()

    sample = (
        pl.scan_delta(path)
        .limit(1)
        .collect()
        .with_columns(pl.lit(f"v{current_version + 1}").alias("pipeline_version"))
    )

    sample.write_delta(
        path,
        mode="append",
        delta_write_options={"schema_mode": "merge"},
    )
    logger.info(
        f"Schema evolution | version {current_version} -> {DeltaTable(path).version()}"
    )


def explain_pushdowns(silver_path: str) -> None:
    """Print the Polars optimised query plan for a representative silver query."""
    q = (
        pl.scan_delta(silver_path)
        .filter(pl.col("year") == 2023)
        .filter(pl.col("IATA_Code_Operating_Airline") == "AA")
        .select(["FlightDate", "Origin", "Dest", "IATA_Code_Operating_Airline", "ArrDelay", "hour", "season", "route"])
        .group_by(["Origin", "IATA_Code_Operating_Airline"])
        .agg(pl.col("ArrDelay").mean().alias("avg_arr_delay"))
    )

    print(q.explain(optimized=True))


def run_all_ops(silver_path: str) -> None:
    """Run the full housekeeping sequence on the silver table."""
    compact(silver_path)
    z_order(silver_path, columns=["Origin", "IATA_Code_Operating_Airline"])
    vacuum(silver_path, dry_run=True)
    explain_pushdowns(silver_path)
    demo_schema_evolution(silver_path)