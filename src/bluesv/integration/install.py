"""Install the ``cirq-bluesv`` backend into an installed ``cuquantum_benchmarks``.

    python -m bluesv.integration.install            # patch
    python -m bluesv.integration.install --check    # report only
    python -m bluesv.integration.install --uninstall

The benchmark suite has no plugin mechanism (NOTES_benchmarks.md section C), so a
custom backend means editing the installed package.  Ours lives in a git-ignored
``vendor/`` checkout, so this script exists to make that edit reproducible: it is
idempotent, it marks every line it adds, and ``--uninstall`` removes them again.

Three edits, matching NOTES section C:

1. copy ``backend_bluesv.py`` into ``backends/``;
2. register ``'cirq-bluesv'`` in ``backends/__init__.py`` (the dict keys are the
   ``--backend`` argparse choices);
3. add a default config block in ``config.py`` -- **mandatory**, ``run.py:309``
   does a bare ``backend_config[args.backend]`` lookup.

Plus one unrelated repair, ``--fix-aer``: ``backends/backend_qiskit.py`` uses
``qiskit_aer`` in ``find_version`` without importing it, so every ``aer*``
backend dies with a ``NameError`` in 0.3.2 (NOTES section G.1).  Not needed for
the bluesv backend; offered because it is a one-line upstream bug.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

MARK = "  # bluesv"

_REGISTER_IMPORT = f"from .backend_bluesv import BluesvCirq{MARK}"
_REGISTER_ENTRY = f"backends['cirq-bluesv'] = BluesvCirq{MARK}"

_CONFIG_ENTRY = f"""
backends['cirq-bluesv'] = {{{MARK}
    'config': {{{MARK}
        'nshots': 1024,{MARK}
        'nfused': 1,{MARK}
        'ngpus': 1,{MARK}
        'ncputhreads': 1,{MARK}
        'precision': 'single',{MARK}
    }},{MARK}
}}{MARK}
"""

_AER_FIX = f"""try:{MARK}
    import qiskit_aer{MARK}
except ImportError:{MARK}
    qiskit_aer = None{MARK}
"""


def package_root():
    """The installed ``cuquantum_benchmarks`` package directory."""
    import cuquantum_benchmarks
    return os.path.dirname(os.path.abspath(cuquantum_benchmarks.__file__))


def _strip_marked(text):
    return "".join(l for l in text.splitlines(keepends=True) if MARK not in l)


def _append(path, block, sentinel):
    with open(path) as f:
        text = f.read()
    if sentinel in text:
        return False
    with open(path, "a") as f:
        f.write(block if block.startswith("\n") else "\n" + block)
    return True


def install(root, fix_aer=False):
    here = os.path.dirname(os.path.abspath(__file__))
    changed = []

    dst = os.path.join(root, "backends", "backend_bluesv.py")
    shutil.copyfile(os.path.join(here, "backend_bluesv.py"), dst)
    changed.append(dst)

    init = os.path.join(root, "backends", "__init__.py")
    if _append(init, f"{_REGISTER_IMPORT}\n{_REGISTER_ENTRY}\n", _REGISTER_ENTRY):
        changed.append(init)

    cfg = os.path.join(root, "config.py")
    if _append(cfg, _CONFIG_ENTRY, "backends['cirq-bluesv']"):
        changed.append(cfg)

    if fix_aer:
        qk = os.path.join(root, "backends", "backend_qiskit.py")
        with open(qk) as f:
            text = f.read()
        if MARK not in text:
            anchor = "from .backend import Backend\n"
            with open(qk, "w") as f:
                f.write(text.replace(anchor, _AER_FIX + anchor, 1))
            changed.append(qk)

    return changed


def uninstall(root):
    changed = []
    dst = os.path.join(root, "backends", "backend_bluesv.py")
    if os.path.exists(dst):
        os.remove(dst)
        changed.append(dst)
    for rel in ("backends/__init__.py", "config.py", "backends/backend_qiskit.py"):
        path = os.path.join(root, *rel.split("/"))
        with open(path) as f:
            text = f.read()
        stripped = _strip_marked(text)
        if stripped != text:
            with open(path, "w") as f:
                f.write(stripped)
            changed.append(path)
    return changed


def check(root):
    """True if ``cirq-bluesv`` is registered and dispatchable."""
    from cuquantum_benchmarks.backends import backends
    from cuquantum_benchmarks.config import backends as backend_config
    ok = "cirq-bluesv" in backends and "cirq-bluesv" in backend_config
    print(f"package root : {root}")
    print(f"registered   : {'cirq-bluesv' in backends}")
    print(f"config entry : {'cirq-bluesv' in backend_config}")
    return ok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true", help="report status, change nothing")
    p.add_argument("--uninstall", action="store_true", help="undo every bluesv edit")
    p.add_argument("--fix-aer", action="store_true",
                   help="also repair backend_qiskit.py's missing qiskit_aer import")
    args = p.parse_args(argv)

    root = package_root()
    if args.check:
        return 0 if check(root) else 1
    changed = uninstall(root) if args.uninstall else install(root, args.fix_aer)
    verb = "reverted" if args.uninstall else "patched"
    for path in changed:
        print(f"{verb}: {path}")
    if not changed:
        print("nothing to do (already in the requested state)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
