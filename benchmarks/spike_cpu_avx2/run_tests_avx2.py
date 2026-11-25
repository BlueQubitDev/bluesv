"""Run the bluesv pytest suite with the AVX2 build standing in for
bluesv.cpu._native: the module is loaded by path and registered in sys.modules
under the name engine.py imports, before bluesv.cpu is imported.
Usage (from the repo root): python $S/run_tests_avx2.py [pytest args...]
"""
import importlib.util, os, sys, sysconfig
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd())
EXT = sysconfig.get_config_var("EXT_SUFFIX")
spec = importlib.util.spec_from_file_location("_native_avx2", os.path.join(HERE, "_native_avx2" + EXT))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
# bluesv/cpu/__init__.py imports engine eagerly, so the swap must precede any
# import of bluesv.cpu: engine's `from . import _native` then finds this entry.
sys.modules["bluesv.cpu._native"] = mod
from bluesv.cpu import engine  # noqa: E402
assert engine.NATIVE is mod, "swap failed: engine bound the AVX-512 module"
print("engine.NATIVE =", engine.NATIVE.__doc__)
import pytest  # noqa: E402
sys.exit(pytest.main(sys.argv[1:]))
