# DRIC / PHI-FLAME Closure

## Attribution

This project builds on the Mean-FLAME framework developed by
Laurent Hébert-Dufresne and Nicholas Landry, which is licensed
under the BSD 3-Clause License.

Portions of this repository include code derived from the original
Mean-FLAME implementation:
Copyright (c) 2024, Laurent Hébert-Dufresne and Nicholas Landry  
Licensed under the BSD 3-Clause License.
------------------------------------------------------------------

This repository also contains independent modifications and new
extensions including DRIC and PHI-FLAME closures:
Copyright (c) 2025–2026, Derek Devine

All modifications and extensions are provided under the same
BSD 3-Clause License.

This repository is an independent extension of Mean-FLAME and does not imply
endorsement or involvement by the original authors.

This repository provides a research reference implementation for
moment-closure methods extending Mean-FLAME, intended for transparency,
reproducibility, and further experimentation.


## Overview
This code implements variance-aware and golden-ratio (ϕ) moment-closure
extensions to the Mean-FLAME framework for stochastic birth–death processes.
It is designed to accurately model collapse regimes, rare events, and
near-extinction dynamics at a fraction of the cost of full master-equation
solutions.

## Methods Implemented
- Mean-FLAME (mean-only baseline) 
- MoM-FLAME (variance-aware closure)
- SOM-FLAME (seed-optimizing MoM closure)
- PHI-FLAME (α = 1/ϕ fixed-point closure)

## Intended Use
This repository is a **research snapshot**, not a production library.
It is provided for transparency, reproducibility, and extension by other researchers.

## Installation
```bash
pip install -r requirements.txt
```


**DRIC Closure** is a Python library for automatically selecting and running moment-closure methods in single-species birth–death processes. It implements:

1. Method 0 (pure‐Poisson / Mean-FLAME)  
2. Method 1 (MoM‐FLAME with post‐hoc corrections)  
3. Method 2 (SOM-FLAME, learns α + seeds)  
4. Method 3 (Golden‐ratio φ‐closure, α=1/φ)  

Depending on your parameter regime (m = μ/ν, λ), the library will automatically choose the closure known to minimize RMSE, or allow you to override and compare metrics (front vs tail vs total RMSE).

## Installation

```bash
# Install from PyPI (once published):
pip install dric_divine_closure
```

# Or install locally from source:
```bash
git clone https://github.com/DDevine-source/dric_divine_closure.git
cd dric_divine_closure
pip install -e .
```

Quickstart
```bash
from dric_divine_closure.selectors import ClosureSelector
```

# Example 1: Uncoupled, moderate-m (μ=1, ν=0.025, λ=0)
```bash
cs = ClosureSelector(mu=1.0, nu=0.025, lam=0.0)
method_key, metrics, params = cs.select_and_run(criterion='auto')
print("Chosen method:", method_key)
print("RMSE total:", metrics['rmse_total'])
print("Best params:", params)
```

# Example 2: Slight coupling, mid-m (μ=1, ν=0.1, λ=0.02)
```bash
cs2 = ClosureSelector(mu=1.0, nu=0.1, lam=0.02)
method_key, metrics, params = cs2.select_and_run(criterion='auto')
print("Chosen method2:", method_key)
```

# Example 3: Force Method 1
```bash
method_key, metrics, params = cs2.select_and_run(override='method1')
print("Forced method1, RMSE total:", metrics['rmse_total'])
```

GUI
After installation, launch:
```bash
dric_gui
```

A small window will open with sliders for μ, ν, λ, and a dropdown to override or pick a metric. Press Run & Plot to see side-by-side plots of the Master Eq. vs the chosen closure.

Examples
See the examples/ folder:

simple_script.py shows command-line usage.

notebook_example.ipynb demonstrates interactive use in Jupyter.

Citation:
If you use DRIC Closure, please cite it using the metadata in CITATION.cff.

Code available at: https://github.com/DDevine-source/dric_divine_closure


