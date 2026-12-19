"""AJL and independent state-sum reference for small valid signed braid words.

Use 1 <= abs(g) < n, even n for plats, k >= 3 and positive shots per component.
Path indices start at zero. Generator indices start at one.
"""

import itertools
import math  # standard library: products of bit choices, logs/ceil
from collections import Counter  # counting how often each sampled path occurs
from collections.abc import Sequence
from typing import Any

import numpy as np  # linear algebra for the path-model matrices
import sympy as sp  # exact polynomials for the classical referee
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap

SEED = 2026  # seed -> the notebook gives the same numbers every run
rng = np.random.default_rng(SEED)  # used for classical random choices (path sampling, shot draws)
# Exact simulator that returns *sampled* measurement counts. It is seeded with a NumPy Generator, not an
# integer: with an integer seed Qiskit restarts the same random stream for EVERY circuit, so different
# circuits get correlated shot noise (and identical circuits get identical counts).
sampler = StatevectorSampler(seed=np.random.default_rng(SEED + 1))
PHI = (1 + 5**0.5) / 2  # golden ratio = 2cos(π/5), the loop value d when k = 5


def run_counts(circuits: Sequence[QuantumCircuit], shots: int) -> list[dict[str, int]]:
    """Run a list of circuits on the shared StatevectorSampler.

    Parameters
    ----------
    circuits : list[QuantumCircuit]  -- each must contain measurements into a classical register named 'c'
    shots    : int                   -- number of shots for every circuit
    Returns
    -------
    list[dict] -- one dictionary {bitstring: count} per circuit, e.g. {'0': 2034, '1': 1966}
    """
    res = sampler.run(circuits, shots=shots).result()
    return [
        r.data.c.get_counts() for r in res
    ]  # 'c' = default name of QuantumCircuit(n, m)'s register


def run_counts_varshots(
    circuits: Sequence[QuantumCircuit], shots_list: Sequence[int]
) -> list[dict[str, int]]:
    """Like run_counts, but circuit number t gets shots_list[t] shots.

    Qiskit's primitives accept a "PUB" = (circuit, parameter_values, shots); we have no parameters, hence None.
    """
    res = sampler.run([(qc, None, int(m)) for qc, m in zip(circuits, shots_list)]).result()
    return [r.data.c.get_counts() for r in res]


def z_from_counts(counts: dict[str, int]) -> float:
    """Estimate <Z> = P(0) - P(1) of ONE measured qubit from its counts dictionary.

    This is the average of the random variable (-1)^outcome, which is exactly what the Hadamard test needs.
    """
    return (counts.get("0", 0) - counts.get("1", 0)) / sum(counts.values())


def controlled_unitary(M: np.ndarray, label: str | None = None) -> UnitaryGate:
    """Return a UnitaryGate implementing |0><0|⊗1 + |1><1|⊗M.

    Parameters
    ----------
    M : (2^q x 2^q) unitary matrix acting on the target qubits (in Qiskit's little-endian order)
    Returns
    -------
    UnitaryGate on q+1 qubits.  When appending it, list the CONTROL QUBIT FIRST, then the targets.
    """
    d = M.shape[0]
    P0, P1 = np.diag([1, 0]), np.diag([0, 1])  # projectors onto control |0> and |1>
    return UnitaryGate(np.kron(np.eye(d), P0) + np.kron(M, P1), label=label)


class DisjointSets:
    """Union–find over the integers 0..size-1 (path halving keeps `find` fast)."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))  # initially every node is its own component

    def find(self, x: int) -> int:
        while self.parent[x] != x:  # walk up to the representative...
            self.parent[x] = self.parent[self.parent[x]]  # ...halving the path as we go
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)  # merge the two components


def count_loops(
    word: Sequence[int], n: int, smoothing: Sequence[str], closure: str = "markov"
) -> int:
    """Number of loops after smoothing every crossing of a braid and closing it.

    Parameters
    ----------
    word      : list[int]  -- braid word, e.g. [1, 1, 1]
    n         : int        -- number of strands
    smoothing : list[str]  -- one entry per crossing: 'id' (vertical) or 'E' (cup–cap)
    closure   : 'markov' (top position p joined to bottom position p) or 'plat' (caps on pairs (0,1),(2,3),...)
    Returns
    -------
    int -- number of connected components (loops) of the resulting crossing-free diagram
    """
    c = len(word)

    def node(level: int, pos: int) -> int:
        return level * n + pos  # integer id of the node at (level, position)

    ds = DisjointSets((c + 1) * n)
    for level, (g, sm) in enumerate(zip(word, smoothing)):
        i = abs(g) - 1  # the crossing sits between positions i and i+1 (0-based)
        for p in range(n):  # strands not involved just go straight up
            if p not in (i, i + 1):
                ds.union(node(level, p), node(level + 1, p))
        if sm == "id":  # vertical smoothing: both strands go straight up
            ds.union(node(level, i), node(level + 1, i))
            ds.union(node(level, i + 1), node(level + 1, i + 1))
        else:  # cup–cap: cap at the bottom level, cup at the top level
            ds.union(node(level, i), node(level, i + 1))
            ds.union(node(level + 1, i), node(level + 1, i + 1))
    if closure == "markov":
        for p in range(n):
            ds.union(node(0, p), node(c, p))  # each position closes on itself around the side
    else:
        for p in range(0, n, 2):  # plat: cap neighbouring pairs at the bottom and the top
            ds.union(node(0, p), node(0, p + 1))
            ds.union(node(c, p), node(c, p + 1))
    return len({ds.find(x) for x in range((c + 1) * n)})


A_sym, t_sym = sp.symbols("A t")  # symbolic variables for exact polynomials


def kauffman_bracket(word: Sequence[int], n: int, closure: str = "markov") -> sp.Expr:
    """Exact Kauffman bracket <L> (normalised so that <unknot> = 1) as a sympy expression in A.

    For every one of the 2^c states we record, crossing by crossing:
      * which smoothing was chosen ('E' or 'id'), to count loops later;
      * the weight: positive crossing -> A for 'E', A^{-1} for 'id'; negative crossing -> the reverse.
    """
    d = -(A_sym**2) - A_sym**-2  # value of one extra loop
    total = 0
    for choice in itertools.product((0, 1), repeat=len(word)):  # all 2^c states
        weight, smoothing = 1, []
        for g, ch in zip(word, choice):
            if ch == 0:
                smoothing.append("E")
                weight *= A_sym ** (1 if g > 0 else -1)
            else:
                smoothing.append("id")
                weight *= A_sym ** (-1 if g > 0 else 1)
        total += weight * d ** (count_loops(word, n, smoothing, closure) - 1)
    return sp.expand(total)


def _writhe_plat(word: Sequence[int], n: int) -> int:
    """Writhe of the plat closure: orient every component by walking along it, then sum the crossing signs.

    The closed diagram is stored as a graph whose vertices are grid nodes (level, position) and whose
    edges are tagged:  ('v', level, p) straight segment,  ('x', level, 0/1) the two strands of crossing `level`,
    ('cap', p) / ('cup', p) the closure arcs.  Walking each edge once, we note for each crossing strand
    whether we traversed it upward (+1) or downward (-1).  Sign of crossing = ε · d1 · d2.
    """
    c = len(word)
    adj = {}

    def add(a, b, tag):
        adj.setdefault(a, []).append((b, tag))
        adj.setdefault(b, []).append((a, tag))

    for level, g in enumerate(word):
        i = abs(g) - 1
        for p in range(n):
            if p not in (i, i + 1):
                add((level, p), (level + 1, p), ("v", level, p))
        add((level, i), (level + 1, i + 1), ("x", level, 0))  # strand going from left to right
        add((level, i + 1), (level + 1, i), ("x", level, 1))  # strand going from right to left
    for p in range(0, n, 2):
        add((0, p), (0, p + 1), ("cap", p))
        add((c, p), (c, p + 1), ("cup", p))
    used, directions = set(), {}
    for start in list(adj):  # every vertex has degree 2 -> cycles
        cur = start
        while True:
            unused = [(b, tag) for (b, tag) in adj[cur] if tag not in used]
            if not unused:
                break
            b, tag = unused[0]
            used.add(tag)
            if tag[0] == "x":  # record up (+1) / down (-1) on crossing strands
                directions.setdefault(tag[1], []).append(+1 if b[0] > cur[0] else -1)
            cur = b
    return sum(
        int(np.sign(g)) * directions[level_idx][0] * directions[level_idx][1]
        for level_idx, g in enumerate(word)
    )


def writhe(word: Sequence[int], n: int, closure: str = "markov") -> int:
    """Writhe w(L): exponent sum for Markov closures; orientation-aware count for plat closures."""
    return int(sum(np.sign(word))) if closure == "markov" else _writhe_plat(word, n)


def A_k(k: int) -> complex:
    """A for t = e^{2πi/k}:  A = -i e^{-iπ/(2k)}  gives A^{-4} = t and d = -A² - A^{-2} = 2cos(π/k) > 0."""
    return -1j * np.exp(-1j * np.pi / (2 * k))


def jones_polynomial(word: Sequence[int], n: int, closure: str = "markov") -> sp.Expr:
    """Symbolic Jones polynomial V_L(t) = (-A)^{3w} <L>  with  A = t^{-1/4}."""
    f = sp.expand((-A_sym) ** (3 * writhe(word, n, closure)) * kauffman_bracket(word, n, closure))
    return sp.simplify(sp.expand(f.subs(A_sym, t_sym ** sp.Rational(-1, 4))))


def jones_exact_value(
    word: Sequence[int], n: int, closure: str = "markov", A: complex | None = None
) -> complex:
    """The complex number V_L(t) at t = A^{-4}  (default A = A_k(5), i.e. t = e^{2πi/5})."""
    A = A_k(5) if A is None else A
    f = (-A_sym) ** (3 * writhe(word, n, closure)) * kauffman_bracket(word, n, closure)
    return complex(f.subs(A_sym, A).evalf())


def lam(level_idx: int, k: int) -> float:
    """Path-model weight λ_l = sin(πl/k).  λ_0 = λ_k = 0 is what confines paths to vertices 1..k-1."""
    return np.sin(np.pi * level_idx / k)


def paths(n: int, k: int) -> list[tuple[int, ...]]:
    """All length-n paths z_0=1, z_1, ..., z_n on vertices 1..k-1 with steps ±1 (tuples of n+1 vertices)."""
    out = []

    def extend(p):  # depth-first search: extend p by one step in both directions
        if len(p) == n + 1:
            out.append(tuple(p))
            return
        for z in (p[-1] - 1, p[-1] + 1):
            if 1 <= z <= k - 1:
                extend(p + [z])

    extend([1])
    return out


def E_matrix(i: int, n: int, k: int) -> np.ndarray:
    """Matrix of the Temperley–Lieb generator E_i (1 <= i <= n-1) in the path basis paths(n, k).

    Entry (q, p) is the amplitude of path q in E_i|p>.  Only the middle vertex z_i can change, and only when
    the neighbours agree, z_{i-1} = z_{i+1} = z:
        diagonal   (z_i unchanged):   λ_{z_i} / λ_z
        off-diag.  (z_i -> other):    sqrt(λ_{z-1} λ_{z+1}) / λ_z
    """
    P = paths(n, k)
    index = {p: j for j, p in enumerate(P)}  # path -> row/column number
    E = np.zeros((len(P), len(P)))
    for p in P:
        z_left, z_mid, z_right = p[i - 1], p[i], p[i + 1]
        if z_left != z_right:  # path goes straight through: E_i |p> = 0
            continue
        z = z_left
        for new_mid in (z - 1, z + 1):  # the two possible middle vertices
            if not 1 <= new_mid <= k - 1:
                continue
            q = p[:i] + (new_mid,) + p[i + 1 :]
            if new_mid == z_mid:  # diagonal entry
                E[index[q], index[p]] = lam(new_mid, k) / lam(z, k)
            else:  # off-diagonal entry
                E[index[q], index[p]] = np.sqrt(lam(new_mid, k) * lam(z_mid, k)) / lam(z, k)
    return E


def rho_generator(g: int, n: int, k: int) -> np.ndarray:
    """Path-model matrix of a single braid letter g (g = +i -> σ_i, g = -i -> σ_i^{-1})."""
    E = E_matrix(abs(g), n, k)
    identity = np.eye(len(E))
    A = A_k(k)
    return A * E + identity / A if g > 0 else A * identity + E / A


def rho_braid(word: Sequence[int], n: int, k: int) -> np.ndarray:
    """ρ(B) = ρ(g_last) ··· ρ(g_first):  the first letter of the word acts first (rightmost in the product)."""
    U = np.eye(len(paths(n, k)), dtype=complex)
    for g in word:
        U = rho_generator(g, n, k) @ U
    return U


def ajl_markov_exact(word: Sequence[int], n: int, k: int) -> complex:
    """V_{M(B)}(e^{2πi/k}) = (-A)^{3w} d^{n-1} Σ_p π(p) <p|ρ(B)|p>,   π(p) = λ_{z_n} / (d^n λ_1)."""
    P, U, d = paths(n, k), rho_braid(word, n, k), 2 * np.cos(np.pi / k)
    weighted_trace = sum(lam(p[-1], k) * U[j, j] for j, p in enumerate(P)) / (d**n * lam(1, k))
    return (-A_k(k)) ** (3 * writhe(word, n)) * d ** (n - 1) * weighted_trace


def ajl_plat_exact(word: Sequence[int], n: int, k: int) -> complex:
    """V_{P(B)}(e^{2πi/k}) = (-A)^{3w} d^{n/2-1} <α|ρ(B)|α>,   α = (1,2,1,2,...,1)."""
    P, U, d = paths(n, k), rho_braid(word, n, k), 2 * np.cos(np.pi / k)
    j = P.index(tuple([1, 2] * (n // 2) + [1]))  # position of α in the path basis
    return (-A_k(k)) ** (3 * writhe(word, n, "plat")) * d ** (n / 2 - 1) * U[j, j]


def parity_classes(k: int) -> tuple[list[int], list[int]]:
    """Ordered vertex lists: index 0 -> vertices allowed at even positions, index 1 -> at odd positions."""
    even_positions = [
        v for v in range(1, k) if v % 2 == 1
    ]  # z_0 = 1, z_2, z_4, ... are odd vertices
    odd_positions = [v for v in range(1, k) if v % 2 == 0][
        ::-1
    ]  # z_1, z_3, ... are even vertices (descending)
    return even_positions, odd_positions


def qubits_per_position(k: int) -> int:
    """Number of qubits q needed to store one path position."""
    return max(1, math.ceil(math.log2(max(len(c) for c in parity_classes(k)))))


def vertex_of(j: int, code: int, k: int) -> int | None:
    """Vertex stored by integer `code` at position j (None if the code is unused)."""
    cls = parity_classes(k)[j % 2]
    return cls[code] if code < len(cls) else None


def code_of(j: int, z: int, k: int) -> int:
    """Integer code of vertex z at position j."""
    return parity_classes(k)[j % 2].index(z)


def path_to_bits(p: Sequence[int], k: int) -> list[int]:
    """Bit string of a whole path: position 0 first, each code written with its most significant bit first."""
    q = qubits_per_position(k)
    return [int(b) for j, z in enumerate(p) for b in format(code_of(j, z, k), f"0{q}b")]


def local_gate_matrix(i: int, sign: int, k: int) -> np.ndarray:
    """Unitary of σ_i^{sign} on the codes (c_{i-1}, c_i, c_{i+1}), big-endian index c_{i-1}·D² + c_i·D + c_{i+1}.

    Valid triples (z_{i-1}, z_i, z_{i+1}) with unit steps get  A·E + A^{-1}·1  (σ)  or  A^{-1}·E + A·1  (σ^{-1});
    all other code triples are left unchanged (identity).
    """
    q = qubits_per_position(k)
    D = 2**q
    A = A_k(k)
    M = np.eye(D**3, dtype=complex)  # start from the identity on every code triple
    triple_index = {}  # valid vertex triple -> matrix index
    for c0, c1, c2 in itertools.product(range(D), repeat=3):
        z0, z1, z2 = vertex_of(i - 1, c0, k), vertex_of(i, c1, k), vertex_of(i + 1, c2, k)
        if None in (z0, z1, z2) or abs(z0 - z1) != 1 or abs(z1 - z2) != 1:
            continue  # not a piece of a valid path
        triple_index[(z0, z1, z2)] = c0 * D * D + c1 * D + c2
    coef_E = A if sign > 0 else A**-1  # coefficient of E
    coef_I = A**-1 if sign > 0 else A  # coefficient of the identity
    for (z0, z1, z2), col in triple_index.items():
        M[:, col] = 0  # overwrite this column with  coef_I·1 + coef_E·E
        M[col, col] = coef_I
        if z0 == z2:  # a "turn": E mixes z1 = z0-1 and z1 = z0+1
            for zz in (z0 - 1, z0 + 1):
                if (z0, zz, z2) not in triple_index:
                    continue
                row = triple_index[(z0, zz, z2)]
                e = (
                    lam(zz, k) / lam(z0, k)
                    if zz == z1
                    else np.sqrt(lam(zz, k) * lam(z1, k)) / lam(z0, k)
                )
                M[row, col] += coef_E * e
    return M


def position_qubits(j: int, k: int, offset: int = 0) -> list[int]:
    """Circuit qubits that store path position j (most significant bit first)."""
    q = qubits_per_position(k)
    return [offset + j * q + b for b in range(q)]


def apply_local(
    qc: QuantumCircuit, g: int, k: int, offset: int = 0, control: int | None = None
) -> None:
    """Append the gate of braid letter g (σ_|g|^{±1}) to circuit qc.

    offset  : index of the qubit that holds bit 0 of position 0 (use 1 when qubit 0 is an ancilla)
    control : None -> plain gate;  an integer -> controlled gate with that qubit as control
    """
    i = abs(g)
    M = local_gate_matrix(i, np.sign(g), k)
    qargs = (
        position_qubits(i - 1, k, offset)
        + position_qubits(i, k, offset)
        + position_qubits(i + 1, k, offset)
    )[::-1]  # reversed: Qiskit is little-endian
    label = f"σ{i}" + ("" if g > 0 else "⁻¹")
    if control is None:
        qc.append(UnitaryGate(M, label=label), qargs)
    else:
        qc.append(controlled_unitary(M, label="c" + label), [control] + qargs)


def braid_circuit_ajl(word: Sequence[int], n: int, k: int) -> QuantumCircuit:
    """Qiskit circuit U_B: one local gate per letter, in word order, on (n+1)·q qubits."""
    qc = QuantumCircuit((n + 1) * qubits_per_position(k), name="U_B")
    for g in word:
        apply_local(qc, g, k)
    return qc


def little_endian_index(p: Sequence[int], k: int) -> int:
    """Row/column of path p in a Qiskit matrix (Qiskit reads qubit 0 as the least significant bit)."""
    return int("".join(map(str, path_to_bits(p, k)))[::-1], 2)


def toy_hadamard_test(theta: float, shots: int = 4000) -> complex:
    """Estimate <1|P(θ)|1> = e^{iθ} with two Hadamard tests (b = 0 for Re, b = 1 for Im)."""
    P_theta = np.diag([1, np.exp(1j * theta)])
    estimates = []
    for imag in (False, True):
        qc = QuantumCircuit(2, 1)  # qubit 0 = ancilla, qubit 1 = system
        qc.x(1)  # prepare |ψ> = |1>
        qc.h(0)
        qc.append(controlled_unitary(P_theta), [0, 1])
        if imag:
            qc.sdg(0)  # S† on the ancilla switches Re -> Im
        qc.h(0)
        qc.measure(0, 0)
        estimates.append(z_from_counts(run_counts([qc], shots)[0]))
    return estimates[0] + 1j * estimates[1]


def ajl_hadamard_circuit(
    word: Sequence[int],
    n: int,
    k: int,
    path: Sequence[int],
    imag: bool = False,
    measure: bool = True,
) -> QuantumCircuit:
    """Hadamard-test circuit for <path|U_B|path>.  Qubit 0 = ancilla, qubits 1.. = path registers."""
    n_path_qubits = (n + 1) * qubits_per_position(k)
    qc = QuantumCircuit(n_path_qubits + 1, 1)
    for j, bit in enumerate(path_to_bits(path, k)):  # step 1: prepare |path> with X gates
        if bit:
            qc.x(1 + j)
    qc.h(0)  # ancilla into |+>
    for g in word:  # step 2: controlled-U_B, one controlled gate per crossing
        apply_local(qc, g, k, offset=1, control=0)
    if imag:
        qc.sdg(0)
    qc.h(0)
    if measure:
        qc.measure(0, 0)
    return qc


def hadamard_exact(
    word: Sequence[int], n: int, k: int, path: Sequence[int], imag: bool = False
) -> float:
    """Exact <Z> of the ancilla (no shot noise) = Re (or Im) of <path|U_B|path>."""
    pr = Statevector(ajl_hadamard_circuit(word, n, k, path, imag, measure=False)).probabilities([0])
    return pr[0] - pr[1]


def ajl_plat(word: Sequence[int], n: int, k: int, shots: int = 4000) -> tuple[complex, complex]:
    """AJL plat-closure estimate of V_{P(B)}(e^{2πi/k}).  Returns (shot estimate, noiseless value)."""
    alpha = tuple([1, 2] * (n // 2) + [1])  # the zig-zag path
    counts_re, counts_im = run_counts(
        [
            ajl_hadamard_circuit(word, n, k, alpha, False),
            ajl_hadamard_circuit(word, n, k, alpha, True),
        ],
        shots,
    )
    prefactor = (-A_k(k)) ** (3 * writhe(word, n, "plat")) * (2 * np.cos(np.pi / k)) ** (n / 2 - 1)
    estimate = prefactor * (z_from_counts(counts_re) + 1j * z_from_counts(counts_im))
    noiseless = prefactor * (
        hadamard_exact(word, n, k, alpha) + 1j * hadamard_exact(word, n, k, alpha, True)
    )
    return estimate, noiseless


def sample_path(n: int, k: int, rng: np.random.Generator = rng) -> tuple[int, ...]:
    """Draw p ~ π(p) = λ_{z_n} / (d^n λ_1) by a random walk with P(z -> z±1) = λ_{z±1} / (d λ_z)."""
    d = 2 * np.cos(np.pi / k)
    z, p = 1, [1]
    for _ in range(n):
        p_up = lam(z + 1, k) / (
            d * lam(z, k)
        )  # probability of stepping up (0 at the top vertex k-1)
        z = z + 1 if rng.random() < p_up else z - 1
        p.append(z)
    return tuple(p)


def ajl_markov(
    word: Sequence[int], n: int, k: int, shots: int = 4000, rng: np.random.Generator = rng
) -> complex:
    """AJL trace-closure estimate of V_{M(B)}(e^{2πi/k}) with `shots` shots for Re and as many for Im."""
    parts = []
    for imag in (False, True):
        draws = Counter(sample_path(n, k, rng) for _ in range(shots))  # step 1: one path per shot
        circuits = [
            ajl_hadamard_circuit(word, n, k, p, imag) for p in draws
        ]  # step 2: one circuit per path
        counts = run_counts_varshots(circuits, list(draws.values()))
        parts.append(
            sum(z_from_counts(c) * m for c, m in zip(counts, draws.values())) / shots
        )  # step 3
    d = 2 * np.cos(np.pi / k)
    return (-A_k(k)) ** (3 * writhe(word, n)) * d ** (n - 1) * (parts[0] + 1j * parts[1])  # step 4


def markov_single_shot_means(word: Sequence[int], n: int, k: int) -> list[float]:
    """Exact mean of one ±1 shot of the trace algorithm:  Σ_p π(p) · <Z>_exact(p),  for Re and Im."""
    P = paths(n, k)
    d = 2 * np.cos(np.pi / k)
    pi = [lam(p[-1], k) / (d**n * lam(1, k)) for p in P]
    return [
        sum(w_ * hadamard_exact(word, n, k, p, im) for w_, p in zip(pi, P)) for im in (False, True)
    ]


def error_curve(
    means: Sequence[float],
    prefactor: complex,
    exact: complex,
    Ns: np.ndarray,
    reps: int = 300,
    rng: np.random.Generator = rng,
) -> np.ndarray:
    """For each N: simulate `reps` experiments of N ±1 shots (Re and Im) and return the mean |V_est − V|."""
    out = []
    for N in Ns:
        z_re = (
            2 * rng.binomial(N, (1 + means[0]) / 2, size=reps) / N - 1
        )  # N shots -> average of ±1
        z_im = 2 * rng.binomial(N, (1 + means[1]) / 2, size=reps) / N - 1
        out.append(np.mean(np.abs(prefactor * (z_re + 1j * z_im) - exact)))
    return np.array(out)


def gate_cost(qc: QuantumCircuit, coupling_map: CouplingMap | None = None) -> dict[str, Any]:
    """Compile a circuit to elementary gates {cx, u} and count them.

    Parameters
    ----------
    qc           : QuantumCircuit (may contain UnitaryGates, controlled unitaries, measurements)
    coupling_map : None -> every pair of qubits may interact ("all-to-all");
                   a qiskit CouplingMap -> only the listed pairs may interact, so SWAPs are inserted
    Returns
    -------
    dict with
      'qubits'   : number of qubits of the input circuit
      'cx'       : number of CX (CNOT) gates                 <- the main cost
      '1q'       : number of single-qubit 'u' gates
      'cx_depth' : number of sequential layers of CX gates   <- a proxy for run time
      'compiled' : the transpiled circuit (for drawing)
    """
    tq = transpile(
        qc,
        basis_gates=["cx", "u"],
        coupling_map=coupling_map,
        optimization_level=2,
        seed_transpiler=SEED,
    )
    ops = tq.count_ops()
    return {
        "qubits": qc.num_qubits,
        "cx": ops.get("cx", 0),
        "1q": ops.get("u", 0),
        "cx_depth": tq.depth(
            lambda inst: inst.operation.num_qubits == 2
        ),  # count only 2-qubit layers
        "compiled": tq,
    }


def crossing_gate_circuits(i: int, sign: int, k: int) -> tuple[QuantumCircuit, QuantumCircuit]:
    """The gate of ONE crossing σ_i^{sign}: alone (3q qubits) and controlled by qubit 0 (3q+1 qubits)."""
    q = qubits_per_position(k)
    M = local_gate_matrix(i, sign, k)
    plain = QuantumCircuit(3 * q)
    plain.append(UnitaryGate(M), list(range(3 * q))[::-1])  # reversed: little-endian
    ctrl = QuantumCircuit(3 * q + 1)
    ctrl.append(controlled_unitary(M), [0] + list(range(1, 3 * q + 1))[::-1])  # control first
    return plain, ctrl


def active_columns(M: np.ndarray) -> int:
    """Number of basis states the gate changes (columns of M that differ from the identity matrix)."""
    identity = np.eye(len(M))
    return int(sum(not np.allclose(M[:, c], identity[:, c]) for c in range(len(M))))


def example_costs(
    k: int, examples: dict[str, tuple[list[int], int, str]], eps_2q: float
) -> list[dict[str, Any]]:
    """One row of gate counts per example at root of unity t = e^{2πi/k}."""
    rows = []
    for name, (w, n, closure) in examples.items():
        path = tuple([1, 2] * (n // 2) + [1]) if closure == "plat" else paths(n, k)[0]
        ub = braid_circuit_ajl(w, n, k)  # U_B alone
        ht = ajl_hadamard_circuit(w, n, k, path)  # what is actually run
        c_ub, c_ht = gate_cost(ub), gate_cost(ht)
        c_line = gate_cost(ht, CouplingMap.from_line(ht.num_qubits))  # nearest-neighbour hardware
        rows.append(
            {
                "name": name,
                "closure": closure,
                "n": n,
                "c": len(w),
                "qubits": ht.num_qubits,
                "cx_ub": c_ub["cx"],
                "cx_ht": c_ht["cx"],
                "one_q": c_ht["1q"],
                "depth": c_ht["cx_depth"],
                "cx_line": c_line["cx"],
                "p_ok": (1 - eps_2q) ** c_ht["cx"],
            }
        )
    return rows


def random_braid(n: int, c: int, rng: np.random.Generator) -> list[int]:
    """A random braid word with c letters on n strands (uniform generator 1..n-1, random sign)."""
    return [int(rng.choice([-1, 1]) * rng.integers(1, n)) for _ in range(c)]
