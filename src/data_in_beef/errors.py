"""Exception hierarchy of the package (07 section 7).

Every error raised on purpose by this package derives from :class:`DataInBeefError`. Each
message states what was expected, what was found, and how to fix it.
"""

__all__ = [
    "CacheIntegrityError",
    "ConfigError",
    "DataInBeefError",
    "DatasetLayoutError",
    "LeakageError",
]


class DataInBeefError(Exception):
    """Base class of all errors raised on purpose by this package."""


class DatasetLayoutError(DataInBeefError):
    """The dataset files do not match the documented layout (documentation/02-dataset.md)."""


class CacheIntegrityError(DataInBeefError):
    """A cache file is missing, stale or tampered with; rebuild it with ``cache --force``."""


class ConfigError(DataInBeefError):
    """A configuration file has unknown keys, missing keys or values of the wrong type."""


class LeakageError(DataInBeefError):
    """Patties are shared between training, validation and test sets of a fold."""
