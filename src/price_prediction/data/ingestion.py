"""Hugging Face dataset ingestion with streaming support and revision tracking."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from datasets import load_dataset
from huggingface_hub import HfApi

from price_prediction.config import DATASET_CONFIG, DATASET_NAME, DATASET_SPLIT

logger = logging.getLogger(__name__)


def resolve_dataset_revision(dataset_name: str = DATASET_NAME) -> str:
    """Resolve the current commit SHA for a Hugging Face dataset repo."""
    try:
        info = HfApi().dataset_info(dataset_name)
        return str(info.sha or "unknown")
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning("Could not resolve dataset revision for %s: %s", dataset_name, exc)
        return "unknown"


def iter_raw_records(
    dataset_name: str = DATASET_NAME,
    dataset_config: str = DATASET_CONFIG,
    split: str = DATASET_SPLIT,
    *,
    streaming: bool = True,
    max_records: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield raw product metadata records without forcing full in-memory copies."""
    logger.info(
        "Loading dataset=%s config=%s split=%s streaming=%s max_records=%s",
        dataset_name,
        dataset_config,
        split,
        streaming,
        max_records,
    )
    ds = load_dataset(
        dataset_name,
        dataset_config,
        split=split,
        streaming=streaming,
        trust_remote_code=True,
    )
    for idx, record in enumerate(ds):
        if max_records is not None and idx >= max_records:
            break
        yield dict(record)
