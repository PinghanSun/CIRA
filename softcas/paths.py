"""Locate bundled configuration templates."""

from pathlib import Path


def configuration_root():
    package = Path(__file__).resolve().parent
    for path in (package / "_configs", package.parent / "configs"):
        if (path / "detector_development.json").is_file():
            return path
    raise FileNotFoundError("Configuration templates are unavailable")
