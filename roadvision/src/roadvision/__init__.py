"""RoadVision: road damage detection and infrastructure inspection platform."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("roadvision")
except PackageNotFoundError:  # running from a source checkout without installation
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
