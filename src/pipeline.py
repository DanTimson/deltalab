"""
Pipeline orchestrator — run the full lakehouse stack or individual stages.

Usage examples
--------------
# Full pipeline (download -> bronze -> silver -> gold -> delta-ops -> ml)
# Safe to re-run: bronze skips years already present, silver uses MERGE
python src/pipeline.py --all

# Individual stages
python src/pipeline.py --stage clean
python src/pipeline.py --stage download
python src/pipeline.py --stage bronze --years 2018 2019 2020
python src/pipeline.py --stage silver
python src/pipeline.py --stage gold
python src/pipeline.py --stage ml
python src/pipeline.py --stage delta-ops

# Time travel comparison
python src/pipeline.py --stage time-travel --version-a 0 --version-b 2
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import click
from loguru import logger

import config
from bronze    import ingest_all_years
from silver    import bronze_to_silver
from gold      import silver_to_gold
from delta_ops import run_all_ops, compare_versions, vacuum
from ml        import run_ml

KAGGLE_DATASET = "shubhamsingh42/flight-delay-dataset-2018-2024"


@click.command()
@click.option("--all",        "run_all",   is_flag=True,  help="Run full pipeline.")
@click.option("--stage",                   default=None,
              type=click.Choice(
                  ["clean", "download", "bronze", "silver", "gold", "ml", "delta-ops", "time-travel"],
                  case_sensitive=False,
              ),
              help="Run a single stage.")
@click.option("--years",                   multiple=True, type=int,
              help="Years to ingest in bronze stage (default: all found in raw dir).")
@click.option("--raw-dir",                 default=None,
              help=f"Directory with raw CSV files (default: {config.RAW_DATA_DIR}).")
@click.option("--version-a",              default=0,     type=int,
              help="First version for time-travel comparison.")
@click.option("--version-b",              default=1,     type=int,
              help="Second version for time-travel comparison.")
@click.option("--vacuum-dry-run/--vacuum", default=True,
              help="VACUUM: dry run by default; pass --vacuum to actually delete.")
def main(
    run_all: bool,
    stage: str | None,
    years: tuple[int, ...],
    raw_dir: str | None,
    version_a: int,
    version_b: int,
    vacuum_dry_run: bool,
) -> None:
    raw = Path(raw_dir) if raw_dir else config.RAW_DATA_DIR
    year_list = list(years) if years else None

    def do_clean():
        logger.info("STAGE: clean")
        for path_str in [config.BRONZE_PATH, config.SILVER_PATH,
                         config.GOLD_AGG_PATH, config.GOLD_FEAT_PATH]:
            p = Path(path_str)
            if p.exists():
                shutil.rmtree(p)
                logger.info(f"Removed {p}")

    def do_download():
        logger.info("STAGE: download")
        raw.mkdir(parents=True, exist_ok=True)
        existing = list(raw.rglob("*.csv"))
        if existing:
            logger.info(f"Download | {len(existing)} CSV file(s) already in {raw}, skipping")
            return
        import kagglehub
        src = Path(kagglehub.dataset_download(KAGGLE_DATASET))
        copied = 0
        for f in src.rglob("*.csv"):
            shutil.copy2(f, raw / f.name)
            copied += 1
        logger.info(f"Download | {copied} CSV file(s) copied to {raw}")

    def do_bronze():
        logger.info("STAGE: bronze")
        ingest_all_years(str(raw), config.BRONZE_PATH, years=year_list)

    def do_silver():
        logger.info("STAGE: silver")
        bronze_to_silver(config.BRONZE_PATH, config.SILVER_PATH)

    def do_gold():
        logger.info("STAGE: gold")
        silver_to_gold(config.SILVER_PATH, config.GOLD_AGG_PATH, config.GOLD_FEAT_PATH)

    def do_ml():
        logger.info("STAGE: ml")
        run_ml(config.GOLD_FEAT_PATH)

    def do_delta_ops():
        logger.info("STAGE: delta-ops")
        run_all_ops(config.SILVER_PATH)
        if not vacuum_dry_run:
            vacuum(config.SILVER_PATH, dry_run=False)

    def do_time_travel():
        logger.info("STAGE: time-travel")
        compare_versions(config.SILVER_PATH, version_a, version_b)

    if run_all:
        do_download()
        do_bronze()
        do_silver()
        do_gold()
        do_delta_ops()
        do_ml()
    elif stage == "clean":
        do_clean()
    elif stage == "download":
        do_download()
    elif stage == "bronze":
        do_bronze()
    elif stage == "silver":
        do_silver()
    elif stage == "gold":
        do_gold()
    elif stage == "ml":
        do_ml()
    elif stage == "delta-ops":
        do_delta_ops()
    elif stage == "time-travel":
        do_time_travel()
    else:
        click.echo("Specify --all or --stage <name>.  Use --help for options.")
        sys.exit(1)


if __name__ == "__main__":
    main()