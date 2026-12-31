"""Artifact provenance builder, atomic writer, and CLI validator."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from price_prediction.config import (
    ARTIFACT_VERSION,
    DATASET_CONFIG,
    DATASET_NAME,
    PROCESSING_VERSION,
)
from price_prediction.data.validation import validate_all_artifacts


def build_metadata(
    summary: Mapping[str, Any],
    *,
    dataset_source: str = DATASET_NAME,
    dataset_config: str = DATASET_CONFIG,
    dataset_revision: str = "unknown",
    processing_version: str = PROCESSING_VERSION,
    artifact_version: str = ARTIFACT_VERSION,
    processing_timestamp: str | None = None,
) -> dict[str, Any]:
    """Construct provenance metadata matching the processed summary counts."""
    total = int(summary["total_rows"])
    valid = int(summary["valid_price_rows"])
    return {
        "dataset_source": dataset_source,
        "dataset_config": dataset_config,
        "dataset_revision": dataset_revision,
        "processing_timestamp": processing_timestamp
        or datetime.now(UTC).isoformat(timespec="seconds"),
        "source_record_count": total,
        "valid_record_count": valid,
        "rejected_record_count": total - valid,
        "processing_version": processing_version,
        "artifact_version": artifact_version,
    }


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def write_artifacts_atomically(
    out_dir: Path,
    summary: Mapping[str, Any],
    chart_data: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> None:
    """Validate all three artifacts first, then atomically replace files on disk."""
    validate_all_artifacts(summary, chart_data, metadata)
    _atomic_write_json(out_dir / "summary.json", summary)
    _atomic_write_json(out_dir / "eda_chart_data.json", chart_data)
    _atomic_write_json(out_dir / "metadata.json", metadata)


def validate_artifact_dir(artifacts_dir: Path) -> None:
    """Load and validate ``summary.json``, ``eda_chart_data.json``, and ``metadata.json``."""
    summary = json.loads((artifacts_dir / "summary.json").read_text(encoding="utf-8"))
    chart_data = json.loads((artifacts_dir / "eda_chart_data.json").read_text(encoding="utf-8"))
    metadata = json.loads((artifacts_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_all_artifacts(summary, chart_data, metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate dashboard JSON artifacts.")
    parser.add_argument("--dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    validate_artifact_dir(args.dir)
    print(f"Validated artifacts in {args.dir}")


if __name__ == "__main__":
    main()
