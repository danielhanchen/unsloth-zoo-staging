# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Patches a module right after its first import, so nobody pays for importing it only to patch it."""

__all__ = [
    "when_imported",
]

import sys
from .log import logger

_WAITING = {}


class _Loader:
    def __init__(self, loader):
        self.loader = loader

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        # Hand the module its own loader back first: neither pickle nor copy can take this class.
        module.__spec__.loader = module.__loader__ = self.loader
        self.loader.exec_module(module)
        for name, patch in _WAITING.pop(module.__name__, {}).items():
            try:
                patch()
            except Exception as exception:
                logger.warning(f"Unsloth: {name} failed on {module.__name__} and was skipped. ({type(exception).__name__}: {exception})")


class _Finder:
    def find_spec(self, name, path = None, target = None):
        if name not in _WAITING:
            return None
        # Another thread may be going through sys.meta_path, so it stays as it is.
        others = (finder for finder in tuple(sys.meta_path) if finder is not self and hasattr(finder, "find_spec"))
        specs = (finder.find_spec(name, path, target) for finder in others)
        spec = next((spec for spec in specs if spec is not None), None)
        if spec is not None and hasattr(spec.loader, "exec_module"):
            spec.loader = _Loader(spec.loader)
        return spec


_FINDER = _Finder()


def when_imported(module_name, patch):
    """True: `module_name` is not imported yet and `patch` runs right after it is, before its importer sees it.
    False: it is already there, so the caller goes on. Of repeated requests for one function the last counts."""
    # The finder comes first, so an import that starts meanwhile is either seen here or by it.
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
    name = getattr(patch, "func", patch).__qualname__
    waiting = _WAITING.setdefault(module_name, {})
    waiting[name] = patch
    if module_name not in sys.modules:
        return True
    waiting.pop(name, None)
    if not waiting: _WAITING.pop(module_name, None)
    return False
