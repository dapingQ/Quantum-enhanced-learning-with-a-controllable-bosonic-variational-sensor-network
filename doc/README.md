# Documentation

This folder documents the code for the published project:

Pengcheng Liao, Bingzhi Zhang, and Quntao Zhuang, "Quantum-enhanced learning with a controllable bosonic variational sensor network," Quantum Science and Technology 9, 045040 (2024).

The paper's core idea is generalized SLAEN: physical-layer data are bosonic displacement channels, and a controllable bosonic variational circuit learns both the probe state and the measurement. In this repository, those learned circuits are implemented with echoed conditional displacement (ECD) layers over a qubit plus one or more truncated bosonic modes.

Start here:

- [Function usage reference](function_reference.md): how to use the functions in `main.py`, organized by the paper's protocol.
- [Simulation file guide](simulation_files.md): purpose of each top-level simulation script and how it maps to the paper's figures/sections.
- [Adding noise](adding_noise.md): where to edit for additive displacement noise, Gaussian baseline noise, readout noise, or physical channel noise.
- [Paper to code map](paper_to_code.md): quick mapping from paper concepts and figures to files/functions.

## How The Code Maps To The Paper

The repository has one shared module, `main.py`, and several executable experiment scripts. The scripts do not define new quantum primitives; they import `from main import *`, choose a dataset, initialize variational ECD circuit parameters, optimize an error probability with Adam, and optionally save the best training trace to `Data/` or `Data_Save/`.

The main workflow is:

1. Build labelled physical-layer data: `[alpha, label]` for real one-mode displacement or `[q, p, label]` for complex/two-quadrature displacement.
2. Start from vacuum plus a control qubit in a finite Fock cutoff `Nt`.
3. Apply the learned preparation circuit `U_p` using ECD layers.
4. Apply the sensed channel, usually a displacement `D(alpha)`.
5. Apply the learned measurement circuit `V_m`.
6. Read out the qubit probabilities and compute classification error.
7. Add a photon-number regularizer such as `(n_input - n_constraint) ** 2` to enforce the probe energy `N_S`.

Most ECD simulations optimize parameter vectors named `x`. For one-mode displacement tasks the vector is split into:

- `alphas_t0_p`: `2 * depth` real values for preparation displacements.
- `alphas_t0_m`: `2 * depth` real values for measurement displacements.
- `betas_t0_p`: `2 * depth` angles for preparation qubit rotations.
- `betas_t0_m`: `2 * depth` angles for measurement qubit rotations.

That is why most one-mode scripts initialize `4 * depth` alpha-like values and `4 * depth` beta-like values, then concatenate them into an `8 * depth` parameter vector.

## Important Vocabulary

- `Nt`: Fock-space truncation dimension.
- `depth`: number of ECD layers in both `U_p` and `V_m`.
- `n_constraint`: target mean photon number, corresponding to the paper's probe-energy constraint `N_S`.
- `epsilon`: displacement amplitude or class separation.
- `delta` / `sigma`: deterministic spread or random noise around displacement hypotheses.
- `UEMR`: the main branch used by the scripts; it prepares a qubit-mode state, resolves qubit branches, sends each branch through the displacement channel, applies a measurement VQC, and recombines branch errors.
- `EA-VQC`: entanglement-assisted VQC in the paper. Multi-mode/ancilla variants in `main.py` are the code analogue.
- `GAU`: Gaussian baseline functions, usually squeezed input plus homodyne-like thresholding.

## Dependencies

The code imports `numpy`, `torch`, `scipy`, `qutip`, and `matplotlib`. The current `pyproject.toml` does not list these dependencies, so a fresh environment will need them installed before running the simulations.
