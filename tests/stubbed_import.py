"""Import one rankify module in a test without the heavy packages it needs."""

import importlib.util
import sys

import pytest


def import_with_stubs(name, path, stubs):
    """Import the file `path` as module `name`, with `stubs` in place of the modules they name.

    Afterwards the stubs and the rankify modules that may have used them are removed again.
    Everything else stays imported: faiss, tokenizers and others crash or fail when they are
    imported a second time in the same process.
    """
    before = set(sys.modules)
    with pytest.MonkeyPatch.context() as patch:
        for stub_name, stub in stubs.items():
            patch.setitem(sys.modules, stub_name, stub)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        patch.setitem(sys.modules, name, module)
        try:
            spec.loader.exec_module(module)
        finally:
            for imported in set(sys.modules) - before:
                if imported.startswith("rankify."):
                    del sys.modules[imported]
    return module
