# simple_nn_utseus

An installable educational NumPy neural-network package, adapted from the
Session 6 course templates. Student: Liu Zimeng (26723805).

## Install and verify

Python 3.10 or later is required; the coursework is verified with Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]" -c constraints.txt
.\.venv\Scripts\python.exe verify_installation.py
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe examples/train_mnist_example.py
```

In Git Bash, use `./.venv/Scripts/python.exe`; on Linux use `.venv/bin/python`.

```python
from simple_nn_utseus import Dense, ReLU, predict, train
network = [Dense(784, 128), ReLU(), Dense(128, 64), ReLU(), Dense(64, 10)]
```

## Organization

- `data/`: labeled MNIST CSV loading, normalization and validation splitting.
- `layers/`: base layer, Dense, ReLU and Sigmoid.
- `losses/`: stable softmax and cross-entropy with gradients.
- `training/`: forward propagation, prediction and full-batch gradient descent.
- `utils/`: random seed and architecture display.

Each subpackage has an `__init__.py` with deliberate public imports. `__all__`
controls wildcard imports; it does not enforce access restrictions. Underscored
modules are internal by convention and remain technically importable.

`pip install -e .` installs an editable development version. A wheel installs a
separate copy of the package. The build name may use normalized hyphens while the
Python import name remains `simple_nn_utseus`.

## Build

```powershell
.\.venv\Scripts\python.exe -m build
.\.venv\Scripts\python.exe -m twine check dist/*
```

This produces a wheel and a source archive in `dist/`. No PyPI upload is needed
for this practice. The license notice attributes the original instructional code.

## MNIST example

The included course CSVs contain 6,000 training and 1,000 test examples. Ten percent
of training rows are held out for validation, giving 5,400 / 600 / 1,000 examples.
The example runs 50 full-batch epochs with architecture 784-128-64-10 and learning
rate 0.1. It saves the actual epoch history and final held-out test accuracy in
`reports/mnist_metrics.json`. No test samples participate in gradient updates.

Changes from the template include headerless CSV support without losing the first
sample, an isolated RNG for the validation split, stable Sigmoid and log-sum-exp
loss calculation, and recorded example results. Core layer/training APIs follow
the instructor's package design.

Recorded local run: 20 tests passed; 50 full-batch epochs produced 86.44% training,
84.33% validation and 82.20% held-out test accuracy. These are results on the
provided course subsets, not the complete standard MNIST benchmark. Raw logs and
metrics are in `reports/`.

Source: [course packaging exercise](https://gitee.com/lundechen/data_engineering_master_2026_fall/blob/master/session-6/practice-1-python-packaging.md), revision `45a305b`.
