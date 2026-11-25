# bluesv circuit-mode backend for cuquantum-benchmarks 0.3.2 (plan section 6a / C3).
#
# CANONICAL COPY.  This file is installed into the vendored (git-ignored)
# benchmark package as `cuquantum_benchmarks/backends/backend_bluesv.py` by
# `python -m bluesv.integration.install`.  Edit it *here*, then re-install.
#
# The backend is named `cirq-bluesv` so that run.py's hardcoded
# frontend<->backend rule (run.py:311-316: a cirq frontend accepts only
# backends whose name starts with `cirq` or `qsim`, plus `cutn`) accepts it
# without patching run.py.
#
# All the real work lives in `bluesv.cirqsim.CirqRunner`; this class is only
# the Backend-protocol adapter (backends/backend.py:5-17).

import logging
import os
import time

from .backend import Backend


logger_name = "cuquantum-benchmarks"
logger = logging.getLogger(logger_name)


class BluesvCirq(Backend):
    """Runs a Cirq circuit on bluesv, our from-scratch cuStateVec."""

    def __init__(self, ngpus, ncpu_threads, precision, *args, **kwargs):
        import bluesv
        from bluesv.cirqsim import CirqRunner

        if ngpus < 1:
            # ngpus > 1 is validated by the runner (power of two <= the
            # visible devices); 0 means "CPU" to the
            # suite, which bluesv has no answer to.
            raise ValueError("the bluesv backend needs --ngpus N >= 1 "
                             "(a power of two <= the visible GPUs)")
        # the runner pops what it needs and ignores the rest of the runner's
        # kwargs (nfused / nhypersamples / cusvaer_*), cf. backend_qsim.py:18-26
        self.nqubits = kwargs.pop('nqubits')
        self.precision = precision
        # read unconditionally by run_interface.py:284
        self.version = bluesv.__version__
        # gate-fusion cap, overridable without editing the suite (F-C4):
        # BLUESV_FUSION=0 restores the historical one-op-one-call behaviour
        self.fusion = int(os.environ.get('BLUESV_FUSION', 4))
        self.runner = CirqRunner(self.nqubits, precision,
                                 fusion_max_qubits=self.fusion, ngpus=ngpus)
        self._nops = 0

    def preprocess_circuit(self, circuit, *args, **kwargs):
        # lowering Cirq ops to (unitary, targets, controls) and fusing them is the
        # analogue of a transpile pass, so it is reported the same way
        # (backend_qiskit.py:52-61)
        t0 = time.perf_counter()
        ops = self.runner.compile(circuit)
        t1 = time.perf_counter()
        self._nops = len(ops)
        logger.info(f'bluesv: lowered {len(ops)} operations in {t1 - t0} s '
                    f'(fusion cap {self.fusion})')
        return {'transpile': t1 - t0}

    def run(self, circuit, nshots=1024):
        self.runner.apply_all()
        bit_strings = self.runner.sample(nshots)
        return {
            'results': bit_strings,
            'post_results': self.runner.bit_string_matrix(bit_strings),
            'run_data': {'nops': self._nops},
        }
