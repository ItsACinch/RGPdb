"""Re-export of the end-to-end runner so tests can import it as a module."""
from __future__ import annotations
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "_ntm_e2e_impl",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "experiment_ntm_end_to_end.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

run_end_to_end = _mod.run_end_to_end
