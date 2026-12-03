"""lessmore CPU suite support. The registry is process-global, so a test registering a type takes
``isolated_registry`` (same contract as tests/cpu/environments/conftest.py)."""

import pytest

from halo.environments.registry import _environment_registry


@pytest.fixture
def isolated_registry():
    """Undo whatever env types the test registers, keeping other entries as the test left them."""
    before = dict(_environment_registry)
    yield
    for name in set(_environment_registry) - set(before):
        del _environment_registry[name]
    _environment_registry.update({k: v for k, v in before.items() if _environment_registry.get(k) is not v})
