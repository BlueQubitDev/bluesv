"""A Cirq-protocol simulator backed by :class:`bluesv.cirqsim.CirqRunner`.

This exists so the upstream ``qsimcirq`` test suite can be pointed at bluesv:
``qsimcirq.QSimSimulator`` implements a fair chunk of the Cirq simulator
contract (``simulate``/``simulate_sweep``, ``run``/``sample``,
``simulate_expectation_values``, ``compute_amplitudes``) while
``bluesv.cirqsim`` deliberately exposes only a driver -- compile a circuit,
apply it, read the state vector back.  Everything between those two levels
lives here, in the *test* tree, so no bluesv module has to grow a Cirq
dependency it does not want.

What the adapter is responsible for
-----------------------------------

* **Qubit order.**  ``CirqRunner`` maps ``LineQubit(i)`` to state-vector bit
  ``i`` and has no ``qubit_order`` knob, so the adapter relabels the circuit
  onto ``LineQubit(k)`` where ``k`` is the qubit's position in the requested
  Cirq order.  With that relabelling ``state_vector_to_cirq`` lands exactly on
  Cirq's big-endian layout.
* **Sampling.**  ``CirqRunner.sample`` only remembers the *last* measurement
  gate and has a hard-wired seed, so the adapter samples from the final state
  vector itself with NumPy.  bluesv cannot collapse a state, so measurements
  must be terminal; one joint sample per repetition is drawn over the union of
  measured qubits and every measurement gate reads its own bits out of it,
  which keeps repeated measurements of the same qubit correlated the way a real
  run would.
* **Lowering gaps.**  ``CirqRunner`` requires every operation to answer
  ``cirq.unitary`` directly and cannot take a zero-qubit operation, so the
  adapter decomposes what it must and folds global-phase operations into a
  scalar applied to the final vector.
* **Noise.**  bluesv has no trajectory path at all; non-unitary operations are
  rejected with a clear error rather than silently dropped.
"""

from __future__ import annotations

import numbers
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

import cirq

from bluesv.cirqsim import DTYPES, CirqRunner, state_vector_to_cirq

__all__ = ["BluesvSimulator", "BluesvUnsupported", "MAX_TARGETS"]

#: ``bluesv.gpu``'s cap on the number of target qubits of one applied matrix.
MAX_TARGETS = 10


class BluesvUnsupported(NotImplementedError):
    """Raised for circuits bluesv's driver cannot express."""


def _is_measurement(op: "cirq.Operation") -> bool:
    return isinstance(op.gate, cirq.MeasurementGate)


class BluesvSimulator(
    cirq.SimulatesSamples,
    cirq.SimulatesAmplitudes,
    cirq.SimulatesFinalState,
    cirq.SimulatesExpectationValues,
):
    """Cirq simulator front end for the bluesv GPU driver.

    Args:
        precision: ``"single"`` (complex64, the default, matching qsim) or
            ``"double"`` (complex128).
        fusion_max_qubits: forwarded to :class:`~bluesv.cirqsim.CirqRunner`;
            ``0`` disables gate fusion, ``"auto"`` takes bluesv's default cap.
        ngpus: forwarded to ``CirqRunner``.
        seed: seed for the measurement sampler.  ``None`` is nondeterministic.
    """

    def __init__(
        self,
        precision: str = "single",
        fusion_max_qubits: Union[int, str] = "auto",
        ngpus: int = 1,
        seed: Optional[int] = None,
    ) -> None:
        if precision not in DTYPES:
            raise ValueError(f"unknown precision {precision!r}")
        self.precision = precision
        self.dtype = DTYPES[precision][0]
        self.fusion_max_qubits = fusion_max_qubits
        self.ngpus = ngpus
        self._prng = np.random.default_rng(seed)

    # --------------------------------------------------------------- lowering

    @staticmethod
    def _check_qubits(qubits: Sequence["cirq.Qid"]) -> None:
        bad = [q for q in qubits if q.dimension != 2]
        if bad:
            raise ValueError(
                "bluesv simulates qubits only; cannot translate qudits "
                f"{bad!r} (dimension != 2)"
            )

    @staticmethod
    def _check_measurements(circuit: "cirq.AbstractCircuit") -> None:
        """Reject measurement features bluesv's sampler cannot honour."""
        for op in circuit.all_operations():
            gate = op.gate
            if isinstance(gate, cirq.MeasurementGate) and gate.confusion_map:
                raise ValueError(
                    "Confusion Matrices are not currently supported by the "
                    "bluesv simulator."
                )
            if isinstance(op, cirq.ClassicallyControlledOperation):
                raise BluesvUnsupported(
                    "bluesv cannot simulate classically controlled operations"
                )

    @classmethod
    def _lower_op(cls, op: "cirq.Operation", out: List["cirq.Operation"],
                  phase: List[complex]) -> None:
        """Rewrite ``op`` into operations ``CirqRunner.compile`` accepts.

        ``CirqRunner`` needs ``cirq.unitary(op)`` (or, for a controlled
        operation, ``cirq.unitary(op.sub_operation)``) to answer directly, and
        it cannot take an operation with no qubits.  Anything else is
        decomposed one level and retried; a zero-qubit operation becomes a
        scalar in ``phase``.
        """
        if _is_measurement(op):
            raise AssertionError("measurements must be stripped before lowering")

        if not op.qubits:
            u = cirq.unitary(op, None)
            if u is None or u.shape != (1, 1):
                raise BluesvUnsupported(
                    f"bluesv cannot simulate the zero-qubit operation {op!r}")
            phase[0] *= complex(u[0, 0])
            return

        # A controlled operation whose *sub*-operation is unitary is handed to
        # bluesv intact, so its control peeling is exercised rather than
        # bypassed.  A controlled global phase is not: its sub-operation has no
        # qubits, which the driver would lower to a zero-target apply.
        if isinstance(op, cirq.ControlledOperation):
            if op.sub_operation.qubits and cirq.has_unitary(op.sub_operation):
                cls._check_width(op)
                out.append(op)
                return

        u = cirq.unitary(op, None)
        if u is not None:
            cls._check_width(op)
            if isinstance(op, cirq.ControlledOperation):
                out.append(cirq.MatrixGate(u).on(*op.qubits))
            else:
                out.append(op)
            return

        decomposed = cirq.decompose_once(op, default=None)
        if decomposed is None:
            raise BluesvUnsupported(
                f"bluesv has no trajectory path and cannot simulate {op!r}: it "
                "has no unitary and no decomposition (noise channels, mixtures "
                "and other non-unitary operations are unsupported)"
            )
        for sub in cirq.flatten_to_ops(decomposed):
            cls._lower_op(sub, out, phase)

    @staticmethod
    def _check_width(op: "cirq.Operation") -> None:
        if isinstance(op, cirq.ControlledOperation):
            targets = len(op.sub_operation.qubits)
        else:
            targets = len(op.qubits)
        if targets > MAX_TARGETS:
            raise BluesvUnsupported(
                f"bluesv supports at most {MAX_TARGETS} target qubits, got "
                f"{targets}")

    # ------------------------------------------------------------- simulation

    def _final_state(
        self,
        circuit: "cirq.AbstractCircuit",
        cirq_order: Sequence["cirq.Qid"],
        initial_state: Optional[Union[int, np.ndarray]] = None,
    ) -> np.ndarray:
        """The final state vector of ``circuit`` in Cirq's qubit layout.

        ``circuit`` must be measurement free; ``cirq_order[0]`` is the most
        significant bit of the returned vector, as everywhere in Cirq.
        """
        self._check_qubits(cirq_order)
        n = len(cirq_order)
        init = self._initial_state_vector(initial_state, n)

        phase: List[complex] = [1.0 + 0.0j]
        lowered: List["cirq.Operation"] = []
        for op in circuit.all_operations():
            self._lower_op(op, lowered, phase)

        if n == 0:
            return np.asarray([phase[0]], dtype=self.dtype)

        # CirqRunner numbers LineQubit(i) as state-vector bit i, and
        # state_vector_to_cirq makes bit 0 the most significant Cirq bit, so
        # relabelling qubit `cirq_order[k]` to LineQubit(k) lines the two up.
        index = {q: k for k, q in enumerate(cirq_order)}
        relabelled = cirq.Circuit(
            op.transform_qubits(lambda q: cirq.LineQubit(index[q]))
            for op in lowered
        )

        runner = CirqRunner(n, self.precision,
                            fusion_max_qubits=self.fusion_max_qubits,
                            ngpus=self.ngpus)
        try:
            runner.compile(relabelled)
            runner.apply_all(initial_state=init)
            sv = state_vector_to_cirq(runner.state_vector(), n)
        finally:
            runner.close()

        sv = np.ascontiguousarray(sv, dtype=self.dtype)
        if phase[0] != 1.0:
            sv = sv * self.dtype.type(phase[0])
        return sv

    def _initial_state_vector(
        self, initial_state: Optional[Union[int, np.ndarray]], n: int
    ) -> Optional[np.ndarray]:
        """``initial_state`` as a dense vector in *bluesv* qubit order.

        ``None`` (or the integer 0) is returned as ``None`` so the driver takes
        its own fast |0...0> path.
        """
        if initial_state is None:
            return None
        if isinstance(initial_state, (int, np.integer)):
            if initial_state == 0:
                return None
            if not 0 <= int(initial_state) < 2 ** n:
                raise ValueError(
                    f"initial_state {initial_state} out of range for {n} qubits")
            vec = np.zeros(2 ** n, dtype=self.dtype)
            vec[int(initial_state)] = 1.0
            return state_vector_to_cirq(vec, n)
        if isinstance(initial_state, np.ndarray):
            if not np.issubdtype(initial_state.dtype, np.complexfloating):
                raise TypeError(
                    "initial_state vector must have a complex dtype "
                    f"(complex64 or complex128); got {initial_state.dtype}")
            if initial_state.size != 2 ** n:
                raise ValueError(
                    "initial_state vector size must match number of qubits. "
                    f"Expected: {2 ** n} Received: {initial_state.size}")
            vec = np.asarray(initial_state, dtype=self.dtype).reshape(-1)
            return state_vector_to_cirq(vec, n)
        raise TypeError("initial_state must be an int or state vector.")

    @staticmethod
    def _resolvers(params: "cirq.Sweepable") -> List["cirq.ParamResolver"]:
        """``cirq.to_resolvers`` plus qsim's "Parameters must be numeric" gate.

        A sympy expression is a legitimate value (it just resolves to another
        symbol); a string or anything else is not, and is rejected up front
        rather than as a confusing gate-construction error later.
        """
        import sympy

        resolvers = list(cirq.to_resolvers(params))
        for resolver in resolvers:
            for value in resolver.param_dict.values():
                if isinstance(value, (numbers.Number, np.number, sympy.Basic)):
                    continue
                raise ValueError("Parameters must be numeric.")
        return resolvers

    @staticmethod
    def _resolve(circuit: "cirq.AbstractCircuit",
                 resolver: "cirq.ParamResolver") -> "cirq.Circuit":
        solved = cirq.resolve_parameters(circuit, resolver)
        if cirq.is_parameterized(solved):
            raise ValueError(
                "bluesv cannot simulate a parameterized circuit; unresolved "
                f"symbols: {sorted(map(str, cirq.parameter_names(solved)))}")
        return cirq.Circuit(solved)

    # ------------------------------------------------- SimulatesFinalState API

    def simulate_into_1d_array(
        self,
        program: "cirq.AbstractCircuit",
        param_resolver: "cirq.ParamResolverOrSimilarType" = None,
        qubit_order: "cirq.QubitOrderOrList" = cirq.QubitOrder.DEFAULT,
        initial_state: Any = None,
    ) -> Tuple["cirq.ParamResolver", np.ndarray, Sequence["cirq.Qid"]]:
        """``simulate`` without the ``StateVectorTrialResult`` wrapper."""
        params = cirq.ParamResolver(param_resolver)
        return next(self._simulate_impl(program, params, qubit_order,
                                        initial_state))

    def _simulate_impl(
        self,
        program: "cirq.AbstractCircuit",
        params: "cirq.Sweepable",
        qubit_order: "cirq.QubitOrderOrList" = cirq.QubitOrder.DEFAULT,
        initial_state: Any = None,
    ) -> Iterator[Tuple["cirq.ParamResolver", np.ndarray, Sequence["cirq.Qid"]]]:
        if initial_state is not None and not isinstance(
                initial_state, (int, np.integer, np.ndarray)):
            raise TypeError("initial_state must be an int or state vector.")
        self._check_measurements(program)
        cirq_order = cirq.QubitOrder.as_qubit_order(qubit_order).order_for(
            program.all_qubits())
        # validate the vector once, against the real qubit count
        self._initial_state_vector(initial_state, len(cirq_order))
        for resolver in self._resolvers(params):
            solved = self._resolve(program, resolver)
            # measurements do not act on the state vector for bluesv
            unitary_part = cirq.Circuit(
                op for op in solved.all_operations() if not _is_measurement(op))
            sv = self._final_state(unitary_part, cirq_order, initial_state)
            yield resolver, sv, cirq_order

    def simulate_sweep_iter(
        self,
        program: "cirq.AbstractCircuit",
        params: "cirq.Sweepable",
        qubit_order: "cirq.QubitOrderOrList" = cirq.QubitOrder.DEFAULT,
        initial_state: Any = None,
    ) -> Iterator["cirq.StateVectorTrialResult"]:
        for resolver, sv, cirq_order in self._simulate_impl(
                program, params, qubit_order, initial_state):
            final_state = cirq.StateVectorSimulationState(
                initial_state=sv, qubits=cirq_order)
            yield cirq.StateVectorTrialResult(
                params=resolver, measurements={}, final_simulator_state=final_state)

    # ------------------------------------------------- SimulatesAmplitudes API

    def compute_amplitudes_sweep_iter(
        self,
        program: "cirq.AbstractCircuit",
        bitstrings: Sequence[int],
        params: "cirq.Sweepable",
        qubit_order: "cirq.QubitOrderOrList" = cirq.QubitOrder.DEFAULT,
    ) -> Iterator[Sequence[complex]]:
        """Amplitudes of ``bitstrings`` (big-endian in ``qubit_order``)."""
        indices = np.asarray(list(bitstrings), dtype=np.int64)
        for _, sv, _ in self._simulate_impl(program, params, qubit_order, None):
            yield list(sv[indices]) if indices.size else []

    # ------------------------------------------ SimulatesExpectationValues API

    def simulate_expectation_values_sweep_iter(
        self,
        program: "cirq.AbstractCircuit",
        observables: Union["cirq.PauliSumLike", List["cirq.PauliSumLike"]],
        params: "cirq.Sweepable",
        qubit_order: "cirq.QubitOrderOrList" = cirq.QubitOrder.DEFAULT,
        initial_state: Any = None,
        permit_terminal_measurements: bool = False,
    ) -> Iterator[List[complex]]:
        if not permit_terminal_measurements and program.are_any_measurements_terminal():
            raise ValueError(
                "Provided circuit has terminal measurements, which may skew "
                "expectation values. If this is intentional, set "
                "permit_terminal_measurements=True.")
        if not isinstance(observables, List):
            observables = [observables]
        psums = [cirq.PauliSum.wrap(o) for o in observables]

        cirq_order = cirq.QubitOrder.as_qubit_order(qubit_order).order_for(
            program.all_qubits())
        qubit_map = {q: i for i, q in enumerate(cirq_order)}
        for _, sv, _ in self._simulate_impl(program, params, cirq_order,
                                            initial_state):
            # cirq's expectation helper validates normalisation at 1e-7, which
            # a complex64 state vector cannot always meet; widen and relax.
            state = np.asarray(sv, dtype=np.complex128)
            yield [
                complex(psum.expectation_from_state_vector(
                    state, qubit_map, atol=1e-4))
                for psum in psums
            ]

    def simulate_moment_expectation_values(
        self,
        program: "cirq.AbstractCircuit",
        indexed_observables: Any,
        param_resolver: "cirq.ParamResolverOrSimilarType" = None,
        qubit_order: "cirq.QubitOrderOrList" = cirq.QubitOrder.DEFAULT,
        initial_state: Any = None,
    ) -> List[List[complex]]:
        """Expectation values after each requested moment.

        ``indexed_observables`` is either a single observable / list of them
        (evaluated after *every* moment) or a ``{moment index: observables}``
        map.  bluesv has no incremental-state API, so each requested prefix is
        simulated from scratch -- correct, and cheap at test sizes.
        """
        if not isinstance(indexed_observables, Dict):
            indexed_observables = {
                i: list(indexed_observables)
                if isinstance(indexed_observables, List)
                else [indexed_observables]
                for i in range(len(program))
            }
        else:
            indexed_observables = {
                i: obs if isinstance(obs, List) else [obs]
                for i, obs in indexed_observables.items()
            }
        cirq_order = cirq.QubitOrder.as_qubit_order(qubit_order).order_for(
            program.all_qubits())
        results = []
        for index in sorted(indexed_observables):
            prefix = cirq.Circuit(program[: index + 1])
            evs = next(iter(self.simulate_expectation_values_sweep_iter(
                prefix, indexed_observables[index], param_resolver,
                qubit_order=cirq_order, initial_state=initial_state,
                permit_terminal_measurements=True)))
            results.append(evs)
        return results

    # ---------------------------------------------------- SimulatesSamples API

    def _run(
        self,
        circuit: "cirq.AbstractCircuit",
        param_resolver: "cirq.ParamResolver",
        repetitions: int,
    ) -> Dict[str, np.ndarray]:
        solved = self._resolve(circuit, param_resolver or cirq.ParamResolver({}))
        return self._sample_measure_results(solved, repetitions)

    def _sample_measure_results(
        self, program: "cirq.Circuit", repetitions: int = 1
    ) -> Dict[str, np.ndarray]:
        self._check_measurements(program)
        cirq_order = cirq.QubitOrder.DEFAULT.order_for(program.all_qubits())
        self._check_qubits(cirq_order)
        n = len(cirq_order)
        qubit_index = {q: i for i, q in enumerate(cirq_order)}

        # --- collect measurement gates, in circuit order -------------------
        measurement_ops = [op for _, op, _ in
                           program.findall_operations_with_gate_type(
                               cirq.MeasurementGate)]
        num_qubits_by_key: Dict[str, int] = {}
        meas_ops: Dict[str, List["cirq.Operation"]] = {}
        for op in measurement_ops:
            key = cirq.measurement_key_name(op.gate)
            meas_ops.setdefault(key, []).append(op)
            width = len(op.qubits)
            if key in num_qubits_by_key:
                if width != num_qubits_by_key[key]:
                    raise ValueError(
                        f"repeated key {key!r} with different numbers of "
                        f"qubits: {num_qubits_by_key[key]} != {width}")
            else:
                num_qubits_by_key[key] = width

        # --- bluesv cannot collapse, so measurement must be terminal -------
        # "Terminal" per qubit, not per moment: a gate acting on a qubit that
        # has already been measured would need the collapsed state, but a gate
        # on some *other* qubit is harmless -- a unitary on unmeasured qubits
        # cannot change the joint distribution of the measured ones.  Repeated
        # measurement of the same qubit is fine and stays correlated because
        # every gate reads the same joint sample below.
        measured_qubits: set = set()
        for moment in program:
            for op in moment.operations:
                if _is_measurement(op):
                    continue
                clash = measured_qubits.intersection(op.qubits)
                if clash:
                    raise BluesvUnsupported(
                        "bluesv does not simulate measurement (there is no "
                        "state collapse), so all measurements must be "
                        f"terminal; {op!r} acts on already-measured "
                        f"{sorted(clash)}")
            for op in moment.operations:
                if _is_measurement(op):
                    measured_qubits.update(op.qubits)

        unitary_part = cirq.Circuit(
            op for op in program.all_operations() if not _is_measurement(op))
        sv = self._final_state(unitary_part, cirq_order, None)

        # --- one joint sample per repetition, shared by every gate ---------
        results = {
            key: np.empty((repetitions, len(meas_ops[key]), width), dtype=int)
            for key, width in num_qubits_by_key.items()
        }
        if repetitions and n:
            probs = np.abs(np.asarray(sv, dtype=np.complex128)) ** 2
            total = probs.sum()
            if total <= 0:
                raise ValueError("state vector has zero norm; cannot sample")
            probs = probs / total
            draws = self._prng.choice(probs.size, size=repetitions, p=probs)
            # bit k of the Cirq-order index is qubit cirq_order[k]
            shifts = np.arange(n - 1, -1, -1, dtype=np.int64)
            bits = (draws[:, None] >> shifts[None, :]) & 1
        else:
            bits = np.zeros((repetitions, max(n, 1)), dtype=int)

        for key, ops in meas_ops.items():
            for i, op in enumerate(ops):
                cols = [qubit_index[q] for q in op.qubits]
                results[key][:, i, :] = bits[:, cols] ^ op.gate.full_invert_mask()
        return results
