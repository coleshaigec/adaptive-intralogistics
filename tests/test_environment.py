from importlib import import_module, metadata

import pytest


@pytest.mark.parametrize("name", ["autonomy_at_scale", "numpy", "scipy", "pyarrow", "hypothesis"])
def test_installed_dependency_imports(name: str) -> None:
    assert metadata.version(name)
    assert import_module(name).__name__ == name
