from __future__ import annotations

import pytest

from data_in_beef import errors


def test_base_is_an_exception() -> None:
    assert issubclass(errors.DataInBeefError, Exception)


@pytest.mark.parametrize(
    "error_type",
    [
        errors.DatasetLayoutError,
        errors.CacheIntegrityError,
        errors.ConfigError,
        errors.LeakageError,
    ],
)
def test_every_error_derives_from_the_package_base(error_type: type[Exception]) -> None:
    assert issubclass(error_type, errors.DataInBeefError)
    with pytest.raises(errors.DataInBeefError, match="detail"):
        raise error_type("detail")


def test_public_names_are_exported() -> None:
    exported = set(errors.__all__)
    defined = {
        name
        for name, value in vars(errors).items()
        if isinstance(value, type) and issubclass(value, errors.DataInBeefError)
    }
    assert exported == defined
