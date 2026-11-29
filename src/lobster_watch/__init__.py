"""Lobster Watch: Convert TV episodes and movies into graphic-novel packages for LLM agents and humans."""

from typing import Any, Mapping

__version__ = "0.1.0"

# Increment whenever pipeline logic changes in a way that warrants re-processing older packages.
PROCESSING_VERSION = 2


def get_manifest_processing_version(manifest: Mapping[str, Any]) -> int:
    raw = manifest.get("processing_version")
    if raw is None:
        return 1
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 1
