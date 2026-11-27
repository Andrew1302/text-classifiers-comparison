"""Versions of the libraries that produced the results."""

import platform
from importlib.metadata import version

import pandas as pd

LIBRARIES = ("torch", "transformers", "tokenizers", "scikit-learn", "numpy", "pandas", "scipy", "matplotlib", "joblib")


def library_versions() -> pd.DataFrame:
    """Return the Python and library versions of the running environment."""
    versions = {"python": platform.python_version(), **{name: version(name) for name in LIBRARIES}}
    return pd.DataFrame.from_dict(versions, orient="index", columns=["version"]).rename_axis("library")
