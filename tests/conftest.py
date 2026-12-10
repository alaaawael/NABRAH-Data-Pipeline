"""Shared setup for the unit tests.

`src/preprocess.py` imports the MediaPipe Tasks API at module level, but none of
the functions under test build an extractor. When MediaPipe is not installed
(which is how CI runs, to keep it fast and free of model downloads) a small stub
keeps the import working. When it is installed, the real package is used.
"""

import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _stub_mediapipe() -> None:
    """Register a placeholder mediapipe module tree in sys.modules."""
    def make_getattr(module_name):
        def __getattr__(name):
            return type(f"{module_name}_{name}", (), {})
        return __getattr__

    modules = {
        "mediapipe": types.ModuleType("mediapipe"),
        "mediapipe.tasks": types.ModuleType("mediapipe.tasks"),
        "mediapipe.tasks.python": types.ModuleType("mediapipe.tasks.python"),
        "mediapipe.tasks.python.vision": types.ModuleType("mediapipe.tasks.python.vision"),
    }
    for name, module in modules.items():
        module.__getattr__ = make_getattr(name.replace(".", "_"))
        sys.modules[name] = module

    mp = modules["mediapipe"]
    mp.tasks = modules["mediapipe.tasks"]
    modules["mediapipe.tasks"].python = modules["mediapipe.tasks.python"]
    modules["mediapipe.tasks.python"].vision = modules["mediapipe.tasks.python.vision"]


try:
    import mediapipe  # noqa: F401
except ImportError:
    _stub_mediapipe()


@pytest.fixture
def config():
    """Give a test a CONFIG dict it can change without leaking into other tests."""
    import preprocess

    saved = dict(preprocess.CONFIG)
    yield preprocess.CONFIG
    preprocess.CONFIG.clear()
    preprocess.CONFIG.update(saved)


@pytest.fixture
def run_notes():
    """Same for RUN_NOTES, whose lists the pipeline appends to."""
    import preprocess

    saved = {key: list(value) for key, value in preprocess.RUN_NOTES.items()}
    yield preprocess.RUN_NOTES
    for key, value in saved.items():
        preprocess.RUN_NOTES[key][:] = value
