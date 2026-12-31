"""Versioned Hugging Face Hub artifact publisher."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from huggingface_hub import HfApi

from price_prediction.config import DEFAULT_ARTIFACT_REPO
from price_prediction.data.artifacts import validate_artifact_dir

logger = logging.getLogger(__name__)
ARTIFACT_FILES = ("summary.json", "eda_chart_data.json", "metadata.json")


def publish_artifacts(
    artifacts_dir: Path,
    *,
    repo_id: str | None = None,
    token: str | None = None,
    version_tag: str | None = None,
) -> str:
    """Validate and upload dashboard artifacts to a dedicated HF Hub dataset repo."""
    validate_artifact_dir(artifacts_dir)

    target_repo = repo_id or os.getenv("HF_ARTIFACT_REPO") or DEFAULT_ARTIFACT_REPO
    hf_token = token or os.getenv("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN environment variable is required to publish artifacts.")

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=target_repo, repo_type="dataset", exist_ok=True)
    commit_msg = f"chore(artifacts): publish validated EDA artifacts ({version_tag or 'latest'})"

    for name in ARTIFACT_FILES:
        file_path = artifacts_dir / name
        api.upload_file(
            path_or_fileobj=str(file_path),
            path_in_repo=name,
            repo_id=target_repo,
            repo_type="dataset",
            commit_message=commit_msg,
        )
    if version_tag:
        api.create_tag(repo_id=target_repo, repo_type="dataset", tag=version_tag, exist_ok=True)

    logger.info("Published %d validated artifacts to %s", len(ARTIFACT_FILES), target_repo)
    return target_repo
