# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Download the FinQA files at a fixed commit, check their SHA-256, and load the embedding model at a fixed revision."""

import hashlib
import urllib.request
from pathlib import Path
from typing import Any

from tachunk import settings

RAW = "https://raw.githubusercontent.com/czyssrs/FinQA/{commit}/{path}"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_file(path_in_repo: str, sha256: str, cache: Path) -> Path:
    """Return the local copy of one FinQA file; download it first if it is missing. Stop on a wrong checksum."""
    target = cache / "finqa" / Path(path_in_repo).name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        url = RAW.format(commit=settings.FINQA_COMMIT, path=path_in_repo)
        request = urllib.request.Request(url, headers={"User-Agent": "tachunk-benchmark"})
        partial = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(request, timeout=300) as response, open(partial, "wb") as handle:
            while block := response.read(1 << 20):
                handle.write(block)
        partial.replace(target)
    actual = file_sha256(target)
    if actual != sha256:
        raise ValueError(f"{target} has SHA-256 {actual}, expected {sha256} (FinQA commit {settings.FINQA_COMMIT})")
    return target


def fetch_split(split: str, cache: Path) -> Path:
    path_in_repo, sha256 = settings.FINQA_FILES[split]
    return fetch_file(path_in_repo, sha256, cache)


def load_model(key: str) -> Any:
    """The embedding model at its pinned revision: from the local Hugging Face cache if it is there, else downloaded."""
    from sentence_transformers import SentenceTransformer

    model_settings = settings.embedder(key)
    try:
        model = SentenceTransformer(
            model_settings.repo, revision=model_settings.revision, device="cpu", local_files_only=True
        )
    except (OSError, ValueError):
        model = SentenceTransformer(model_settings.repo, revision=model_settings.revision, device="cpu")
    model.max_seq_length = model_settings.max_seq_length
    return model


def load_tokenizer(key: str) -> Any:
    """Only the tokenizer of the embedding model (for chunking without encoding)."""
    from transformers import AutoTokenizer

    model_settings = settings.embedder(key)
    try:
        return AutoTokenizer.from_pretrained(
            model_settings.repo, revision=model_settings.revision, local_files_only=True
        )
    except (OSError, ValueError):
        return AutoTokenizer.from_pretrained(model_settings.repo, revision=model_settings.revision)
