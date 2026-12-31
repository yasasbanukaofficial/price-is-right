"""CLI orchestrator for reproducible EDA data ingestion, analysis, and publishing."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from price_prediction.config import (
    ARTIFACT_VERSION,
    DATASET_CONFIG,
    DATASET_NAME,
    DATASET_SPLIT,
    PROCESSING_VERSION,
    REPORTS_DIR,
)
from price_prediction.data.analysis import analyze_records
from price_prediction.data.artifacts import build_metadata, write_artifacts_atomically
from price_prediction.data.ingestion import iter_raw_records, resolve_dataset_revision
from price_prediction.data.publish import publish_artifacts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def run_pipeline(
    *,
    out_dir: Path = REPORTS_DIR,
    streaming: bool = True,
    max_records: int | None = None,
    publish: bool = False,
) -> None:
    """Ingest real HF data, compute EDA stats, validate, write atomically, and optionally publish."""
    revision = resolve_dataset_revision(DATASET_NAME)
    records = iter_raw_records(
        DATASET_NAME,
        DATASET_CONFIG,
        DATASET_SPLIT,
        streaming=streaming,
        max_records=max_records,
    )
    summary, chart_data = analyze_records(records)
    metadata = build_metadata(
        summary,
        dataset_source=DATASET_NAME,
        dataset_config=DATASET_CONFIG,
        dataset_revision=revision,
        processing_version=PROCESSING_VERSION,
        artifact_version=ARTIFACT_VERSION,
    )
    write_artifacts_atomically(out_dir, summary, chart_data, metadata)
    logger.info(
        "Wrote validated artifacts to %s (source=%d valid=%d rejected=%d rev=%s)",
        out_dir,
        metadata["source_record_count"],
        metadata["valid_record_count"],
        metadata["rejected_record_count"],
        revision[:12],
    )
    if publish:
        publish_artifacts(out_dir, version_tag=f"v{ARTIFACT_VERSION}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible Electronics EDA pipeline.")
    parser.add_argument("--out-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--no-streaming", action="store_true", help="Use cached Arrow dataset.")
    parser.add_argument("--max-records", type=int, default=None, help="Optional record cap for smoke tests.")
    parser.add_argument("--publish", action="store_true", help="Publish validated artifacts to HF Hub.")
    args = parser.parse_args()
    run_pipeline(
        out_dir=args.out_dir,
        streaming=not args.no_streaming,
        max_records=args.max_records,
        publish=args.publish,
    )


if __name__ == "__main__":
    main()
