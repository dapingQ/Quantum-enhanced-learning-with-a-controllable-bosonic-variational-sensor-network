# Paper To Code Map

This repository is a simulation workspace for the controllable bosonic variational sensor network proposed by Liao, Zhang, and Zhuang.

## Protocol

Paper concept -> Code location:

- Physical-layer data as displacement channels -> data generators in `main.py`, especially `data_one_dimensional_linear`, `data_binary_pqaussian_noise`, `data_circle`, `data_circlevsring`, and `data_lissajous_curve`.
- Probe-preparation VQC `U_p` -> first ECD loop inside `total_error_*` functions.
- Sensing channel `D(x)` -> calls to `complex_displacement_operator(...)` inside `total_error_*` and `error_probability_*` functions.
- Measurement VQC `V_m` -> second ECD loop inside `total_error_*` functions.
- Qubit computational readout -> `p0_out` and `p1_out` blocks.
- Probe energy constraint `N_S` -> `energy_n_*` functions plus script-level penalties using `n_constraint`.
- Gaussian SLAEN baseline -> `error_probability_onemode_Gau`, `error_probability_twomode_Gau`, and `main_two_dimensional_GAU.py`.
- Helstrom benchmarks -> `helstrom_limit*`, `displacement_discrimination_HL`, `hl_1d_complex_displacement`, and `total_hl_displacement_onemode_mulstate`.

## Figures And Experiment Families

- Binary displacement threshold behavior: `binary_displacement_ECD.py` and the one-dimensional linear scripts.
- Noisy linearly separable displacement: use `data_one_dimensional_linear_gaussian_noise` or `data_binary_pqaussian_noise`.
- Circle/ring and identity-vs-circle style complex displacement: `complex_one_dimensional_circlevsring_ECD.py`, `complex_one_dimensional_concentric_circle_ECD.py`, and `data_circle*` helpers.
- RF-style two-dimensional displacement: two-mode objectives in `main.py` and Gaussian helpers in `main_two_dimensional_GAU.py`.
- Number-state and analytical comparisons: `number_state`, `ON_projection_error*`, `inner_product_ON_D`, and related Helstrom utilities.

## Practical Reading Order

1. Read `binary_displacement_ECD.py` to see the smallest complete training loop.
2. Read `total_error_displacement_onemode_mulstate` in `main.py` to understand the core `U_p -> D(x) -> V_m -> readout` pipeline.
3. Read `data_*` generators in `main.py` to understand the experiment geometry.
4. Read `total_error_complex_displacement_onemode_mulstate` for circle/ring complex displacement.
5. Read `main_two_dimensional_GAU.py` only after the ECD path is clear; it is a Gaussian baseline, not the primary universal-control simulation.

