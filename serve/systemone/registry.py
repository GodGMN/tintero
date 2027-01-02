"""Model-id -> adapter factory registry for System One.

Adding another model family (for example ``lfm3-d1``) is a one-line change in
``MODEL_ADAPTERS`` below plus the adapter module itself; the API layer never
hard-codes model names.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable, Mapping
from typing import Any

from .adapter import DecisionAdapter
from .limits import normalize_limits
from .types import Limits

AdapterFactory = Callable[[], DecisionAdapter]

# model id -> (adapter module, adapter class).  The factory passes the resolved
# model directory and optional limits as keyword arguments.
MODEL_ADAPTERS: dict[str, tuple[str, str]] = {
    "decider-2b": ("serve.systemone.adapters.decider", "DeciderAdapter"),
    "d1-2b": ("serve.systemone.adapters.d1", "D1Adapter"),
}

# adapter name (what a server config's "decision.adapter" names) -> (module, class).
# This is the registry seam that keeps (for example) Decider knowledge out of the
# generic HTTP/server layers: adding a model family is one entry here.
ADAPTERS: dict[str, tuple[str, str]] = {
    "decider": ("serve.systemone.adapters.decider", "DeciderAdapter"),
    "d1": ("serve.systemone.adapters.d1", "D1Adapter"),
}


class ModelRegistry:
    """Maps model ids to adapter factories and caches created adapters."""

    def __init__(self) -> None:
        self._factories: dict[str, AdapterFactory] = {}
        self._cache: dict[str, DecisionAdapter] = {}

    def register(self, model_id: str, factory: AdapterFactory) -> "ModelRegistry":
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("model_id must be a non-empty string")
        if not callable(factory):
            raise TypeError("adapter factory must be callable")
        self._factories[model_id] = factory
        self._cache.pop(model_id, None)
        return self

    def register_adapter(
        self,
        model_id: str,
        adapter: str,
        model_dir: str | None = None,
        limits: Limits | Mapping[str, Any] | None = None,
    ) -> "ModelRegistry":
        """Register ``model_id`` with the adapter named ``adapter`` in :data:`ADAPTERS`."""
        if not isinstance(adapter, str) or not adapter:
            raise ValueError("adapter must be a non-empty string")
        if adapter not in ADAPTERS:
            known = ", ".join(sorted(ADAPTERS)) or "(none)"
            raise ValueError(f"unknown adapter {adapter!r}; registered adapters: {known}")
        module_name, class_name = ADAPTERS[adapter]
        return self.register(model_id, _make_factory(module_name, class_name, model_dir, limits))

    def create(self, model_id: str) -> DecisionAdapter:
        """Call the factory and return a fresh adapter (no cache)."""
        try:
            factory = self._factories[model_id]
        except KeyError:
            raise KeyError(model_id) from None
        return factory()

    def get(self, model_id: str) -> DecisionAdapter:
        """Return the cached adapter, creating it via the factory on first use."""
        if model_id not in self._cache:
            self._cache[model_id] = self.create(model_id)
        return self._cache[model_id]

    def model_ids(self) -> list[str]:
        return list(self._factories)

    def __contains__(self, model_id: object) -> bool:
        return model_id in self._factories

    def __len__(self) -> int:
        return len(self._factories)


def _make_factory(
    module_name: str,
    class_name: str,
    model_dir: str | None,
    limits: Limits | Mapping[str, Any] | None,
) -> AdapterFactory:
    def factory() -> DecisionAdapter:
        module = importlib.import_module(module_name)
        cls: Any = getattr(module, class_name)
        kwargs: dict[str, Any] = {}
        if limits is not None:
            kwargs["limits"] = normalize_limits(limits)
        return cls(model_dir, **kwargs)

    return factory


def default_registry(
    model_dir: str | None = None,
    limits: Limits | Mapping[str, Any] | None = None,
) -> ModelRegistry:
    """Build a registry with the built-in model ids.

    ``model_dir`` defaults to the generic ``TINTERO_SYSTEMONE_MODEL_DIR`` when
    not given; family-specific fallbacks (such as ``DECIDER_MODEL``) belong to
    the adapter, not this generic registry.  ``limits`` is passed to every
    built-in adapter factory (configurable limits via registry config).
    """
    if model_dir is None:
        model_dir = os.environ.get("TINTERO_SYSTEMONE_MODEL_DIR")
    registry = ModelRegistry()
    for model_id, (module_name, class_name) in MODEL_ADAPTERS.items():
        registry.register(model_id, _make_factory(module_name, class_name, model_dir, limits))
    return registry
