# Approximating the Jones polynomial with Qiskit

This project estimates the values of the Jones polynomial at roots of unity for plat and trace closures of small braids. Start with [the executed notebook](notebooks/AJL_Jones.ipynb). The implementation is in [core.py](src/ajl_jones/core.py) and the automated checks are in [tests](tests/test_ajl.py).

## Setup and checks

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open a terminal in the directory containing pyproject.toml. Python 3.12 and 3.13 are declared. The saved run used 3.12 and Qiskit 2.3.0. No hardware account or Aer installation is needed.

```shell
uv sync --locked
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run jupyter lab
```

Open notebooks/AJL_Jones.ipynb with the project Python kernel, restart the kernel, run all cells and save with outputs. The sampling streams advance on repeated cell execution. For a noninteractive refresh, run the following from the project root.

```shell
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/AJL_Jones.ipynb
```

## Example

```python
from ajl_jones.core import ajl_markov, ajl_plat, jones_exact_value

print(jones_exact_value([1, 1, 1], 2))
print(ajl_markov([1, 1, 1], 2, 5, shots=4000))
estimate, noiseless = ajl_plat([2, 2, 2], 4, 5, shots=4000)
print(estimate, noiseless)
```

Both trefoil presentations target approximately −0.80902 − 1.31433i in the notebook convention. Shots are per real or imaginary component. Use signed, one-based generators with 1 ≤ |g| < n, first letter first, n ≥ 2, even n for plats, integer k ≥ 3 and positive integer shots. Callers must supply valid inputs. The examples focus on k = 5–8. For links the choice of orientation and fourth root matters. Use A_k(k) for numerical comparisons.

## What the tests and experiments establish

The reference sums over all smoothings and shares the writhe convention with the path model. Known values independently check normalization. Direct complex comparisons detect phase errors. Absolute tolerance 1e-10, with no relative allowance, accommodates floating-point operations on these small matrices. The seeded sampling test allows six worst-case standard errors per component for the trefoil. It is a regression check, not a proof of accuracy for arbitrary inputs.

Section 8 varies per-component shots and strand count for the same knot. Section 9 compares compiled CX counts under all-to-all and line connectivity with the same basis and optimization settings. Qubit 0 is the measured control. The remaining positions use most-significant bit first inside each code, with Qiskit qubit 0 least significant in a matrix index. No work ancillas remain. The ideal simulator omits device noise. The CX error model is illustrative. Compilation counts and elapsed times can vary across platforms.

The state sum is exponential in crossings. Full path matrices and statevectors also limit size. The extra noiseless result in ajl_plat is a simulation check. The experiments do not establish a quantum speedup.

## Source and implementation

Aharonov, Jones and Landau, [A Polynomial Quantum Algorithm for Approximating the Jones Polynomial](https://arxiv.org/abs/quant-ph/0511096v2), v2, April 10, 2006, §§2.2, 2.5–2.13 and 3.1–3.3. The project uses parity-based vertex codes and dense local gates, and groups repeated paths. NumPy handles arrays and random sampling, SymPy handles the symbolic baseline, Qiskit handles gates, simulation and transpilation, and Matplotlib draws the plots. The AJL implementation was extracted from the original AJL_Jones notebook. ChatGPT assisted with packaging, tests, reproducibility and editing.
