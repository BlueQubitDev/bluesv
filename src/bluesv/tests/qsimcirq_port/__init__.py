"""The qsimcirq test suite, ported onto the bluesv backend.

``bluesv_simulator`` adapts :class:`bluesv.cirqsim.CirqRunner` to the handful of
Cirq simulator protocols the qsim suite exercises; ``test_qsimcirq_port`` is the
upstream ``qsimcirq_tests/qsimcirq_test.py`` with the simulator swapped and the
qsim-internal / bluesv-unsupported cases explicitly skipped.
"""
