"""Standalone dense-embedding retriever server for the LoTTE technology corpus."""

from .retriever import EmbeddingRetriever
from .server import create_app

__all__ = ["EmbeddingRetriever", "create_app"]
