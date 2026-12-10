"""Fingerprint-aware cached initialization for the Streamlit RAG pipeline."""

import hashlib
from pathlib import Path

import streamlit as st

from rag_pipeline import (
    build_vector_index,
    create_embeddings,
    load_dataset,
    load_dataset_from_csv_bytes,
    prepare_documents,
)


def dataset_fingerprint(dataset_path: Path) -> str:
    """Return a content hash so same-size or timestamp-preserving edits are detected."""
    return hashlib.sha256(dataset_path.read_bytes()).hexdigest()


def content_fingerprint(content: bytes) -> str:
    """Return a content hash for an in-memory CSV upload."""
    return hashlib.sha256(content).hexdigest()


def _build_pipeline(dataset):
    documents = prepare_documents(dataset)
    embeddings = create_embeddings(documents)
    index = build_vector_index(embeddings)
    return documents, index


@st.cache_resource(
    show_spinner="Loading the FAQ dataset and search index...",
    max_entries=1,
)
def initialize_pipeline(dataset_path: str, expected_fingerprint: str):
    path = Path(dataset_path)
    if dataset_fingerprint(path) != expected_fingerprint:
        raise RuntimeError("The FAQ dataset changed during initialization. Retry.")

    return _build_pipeline(load_dataset(path))


@st.cache_resource(
    show_spinner="Loading the uploaded FAQ dataset and search index...",
    max_entries=4,
)
def initialize_uploaded_pipeline(csv_content: bytes, expected_fingerprint: str):
    if content_fingerprint(csv_content) != expected_fingerprint:
        raise RuntimeError("The uploaded dataset changed during initialization. Retry.")

    return _build_pipeline(load_dataset_from_csv_bytes(csv_content))
