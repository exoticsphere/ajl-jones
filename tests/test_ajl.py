"""Small deterministic checks. The absolute tolerance covers accumulated roundoff."""

import numpy as np
import pytest
from qiskit.quantum_info import Operator

from ajl_jones import core as ajl


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("k", [3, 5, 6, 7])
@pytest.mark.parametrize(
    "word,n,closure",
    [
        ([1], 2, "markov"),
        ([1, 1, 1], 2, "markov"),
        ([1, -2, 1, -2], 3, "markov"),
        ([2, 2, 2], 4, "plat"),
        ([1, -2, 3, 2, -1, 2], 4, "plat"),
        ([], 4, "plat"),
    ],
)
def test_against_state_sum(word, n, closure, k):
    exact = ajl.ajl_plat_exact if closure == "plat" else ajl.ajl_markov_exact
    close(exact(word, n, k), ajl.jones_exact_value(word, n, closure, ajl.A_k(k)))


def test_known_values():
    t = np.exp(2j * np.pi / 5)
    close(ajl.ajl_markov_exact([1], 2, 5), 1)
    close(ajl.ajl_markov_exact([1, 1, 1], 2, 5), t**-1 + t**-3 - t**-4)
    close(ajl.ajl_plat_exact([], 4, 5), 2 * np.cos(np.pi / 5))


@pytest.mark.parametrize("k", [5, 6])
def test_gate_order_and_phase(k):
    word = [1, -2]
    idx = [ajl.little_endian_index(p, k) for p in ajl.paths(3, k)]
    actual = Operator(ajl.braid_circuit_ajl(word, 3, k)).data
    close(actual[np.ix_(idx, idx)], ajl.rho_braid(word, 3, k))
    close(actual[np.ix_(np.delete(np.arange(len(actual)), idx), idx)], 0)


def test_hadamard_both_components():
    path = (1, 2, 1, 2, 1)
    word = [2] * 3
    j = ajl.paths(4, 5).index(path)
    amp = ajl.rho_braid(word, 4, 5)[j, j]
    close(ajl.hadamard_exact(word, 4, 5, path), amp.real)
    close(ajl.hadamard_exact(word, 4, 5, path, True), amp.imag)
    # The single ancilla is read out. No other workspace needs resetting.
    qc = ajl.ajl_hadamard_circuit(word, 4, 5, path)
    assert (qc.num_qubits, qc.num_clbits) == (6, 1)
    assert qc.find_bit(qc.data[-1].qubits[0]).index == 0


def test_inverse_and_braid_relation():
    close(ajl.rho_braid([1, -1], 3, 5), np.eye(len(ajl.paths(3, 5))))
    close(ajl.rho_braid([1, 2, 1], 3, 5), ajl.rho_braid([2, 1, 2], 3, 5))


def test_seeded_estimates():
    # Each ±1 component has standard error <= d/sqrt(N) here.
    shots = 4096
    bound = 6 * 2 * np.cos(np.pi / 5) / np.sqrt(shots)
    plat, exact = ajl.ajl_plat([2] * 3, 4, 5, shots)
    markov = ajl.ajl_markov([1] * 3, 2, 5, shots, np.random.default_rng(42))
    for value in (plat, markov):
        assert abs((value - exact).real) < bound
        assert abs((value - exact).imag) < bound
