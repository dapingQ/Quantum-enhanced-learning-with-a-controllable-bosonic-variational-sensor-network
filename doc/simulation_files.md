# Simulation File Guide

Each executable script imports `main.py`, defines global hyperparameters, implements a local `target`, and then runs a training loop. The scripts are meant to be launched directly, for example:

```powershell
python one_dimensional_linear2_ECD.py
```

Long production settings such as `N = 10000` or `N = 20000` can take a long time. For a smoke test, reduce `N`, `Nr`, `depth`, and possibly `Nt`.

The scripts are not exact figure-reproduction notebooks; they are experiment drivers for the same families of tasks in the paper. The naming is informal, so use the data construction inside each `minimize_target` as the source of truth.

## Shared training pattern

Most scripts do the following:

1. Generate labelled data.
2. Randomly initialize ECD parameters:
   - `alphas = np.random.randn(4 * depth) * std_dev`
   - `betas = np.random.uniform(-np.pi, np.pi, 4 * depth)`
   - `x = torch.tensor(np.concatenate((alphas, betas)), requires_grad=True)`
3. Minimize `classification_error + photon_number_penalty` with `torch.optim.Adam`.
4. Record `errorlist`, `inputenergylist`/`photonnumberlist`, `inputstatelist`, and `xlist`.
5. Save `.npy` files if `save = True`.

The most important knobs are:

- `datatype`: string used in output file names.
- `entangle`: selects the internal readout/entanglement branch in `main.py`.
- `n_constraint`: target mean photon number.
- `Nt`: Fock-space cutoff.
- `depth`: number of ECD layers in preparation and measurement.
- `N`: optimizer iterations.
- `Nr`: number of random initializations.
- `epsilonlist`, `deltalist`, `Dlist`, `randomizationlist`: parameter sweep values.
- `save`, `save_frequency`, `disp`, `disp_frequency`: output behavior.

Paper mapping:

- Linear separable real displacement and threshold behavior: `binary_displacement_ECD.py`, `one_dimensional_linear2_ECD.py`, `one_dimensional_linear3_ECD.py`.
- Noisy displacement classification, related to the paper's robustness/noise discussion: use `data_one_dimensional_linear_gaussian_noise` or `data_binary_pqaussian_noise` in the linear scripts.
- Nonlinear complex displacement / circle hypotheses, related to dark-matter-style excess-noise modeling: `complex_one_dimensional_circlevsring_ECD.py`, `complex_one_dimensional_concentric_circle_ECD.py`.
- RF-style two-quadrature or two-mode baselines: `main_two_dimensional_GAU.py` plus the two-mode functions in `main.py`.

## `binary_displacement_ECD.py`

Purpose: binary real displacement discrimination with two points, `+epsilon` labelled `0` and `-epsilon` labelled `1`.

Data:

```python
data = torch.tensor([[epsilon, 0],
                     [-epsilon, 1]])
```

Objective: `total_error_displacement_onemode_mulstate(..., entangle=entangle)` plus `(n - n_constraint) ** 2`.

Output: training traces under `Data/Training/` and best randomization under `Data/Final/` when `save = True`.

Paper connection: this is the simplest code analogue of the binary displacement discrimination examples used to show the error-probability threshold.

Edit here when changing the simplest binary benchmark.

## `one_dimensional_linear1_ECD.py`

Purpose: one-dimensional multiple-point real displacement discrimination with manually specified support at `epsilon`, `D`, `(epsilon + D) / 2` and the corresponding negative points.

Data:

```python
data = torch.tensor([[epsilon, 0], [D, 0], [(epsilon + D) / 2, 0],
                     [-epsilon, 1], [-D, 1], [-(epsilon + D) / 2, 1]])
```

This script currently has short test-like settings (`N = 50`, `save = False`) compared with the production scripts.

## `one_dimensional_linear2_ECD.py`

Purpose: one-dimensional linear displacement benchmark using the reusable generator `data_one_dimensional_linear`.

Data:

```python
data = data_one_dimensional_linear(epsilon, delta, n_data=10)
```

It sweeps `epsilonlist`, `deltalist`, and multiple random initializations. It saves all randomization training traces to `Data_Save/one_dimensional_linear2/Training/` and the best randomization to `Data_Save/one_dimensional_linear2/Final/`.

Paper connection: linearly separable real displacement classification under an energy constraint. This is the cleanest script to modify if you want noisy one-dimensional training data while preserving the existing experiment structure.

## `one_dimensional_linear3_ECD.py`

Purpose: higher-cutoff/deeper one-dimensional linear benchmark.

Differences from `one_dimensional_linear2_ECD.py`:

- `Nt = 10`
- `depth = 40`
- `n_data = 1`
- lower Adam learning rate
- output path under `Data_Save/One_dimensional_linear/v04/delta=0.0/`

This script runs randomizations in parallel but does not aggregate a final best file in the same way as `one_dimensional_linear2_ECD.py`. Use it when exploring whether larger `Nt` and deeper VQCs improve threshold convergence.

## `one_dimensional_nonlinear_ECD.py`

Purpose: nonlinear one-dimensional displacement classification where labels alternate across four locations.

Data:

```python
data = data_one_dimensional_nonlinear(epsilon, delta, 1)
```

Class `0` appears near `-2epsilon` and `+epsilon`; class `1` appears near `-epsilon` and `+2epsilon`.

Paper connection: a toy nonlinear 1D displacement classification problem. It is not the circle-vs-identity dark matter example, but it exercises the same "non-Gaussian VQC handles nonlinear labels" theme.

This script defaults to sequential execution in `__main__`, even though a parallel randomization helper exists.

## `complex_one_dimensional_circlevsring_ECD.py`

Purpose: complex displacement classification between a center/radius band and a ring.

Data:

```python
data = data_circlevsring(delta=delta, epsilon=epsilon, n_data=20)
```

Note: the source function `data_circlevsring` is defined as `data_circlevsring(epsilon, delta, n_data0, n_data1)`, so the call in this script uses a keyword `n_data` that does not match the current function signature. If you run this script as-is, fix the call to pass `n_data0` and `n_data1`, for example:

```python
data = data_circlevsring(epsilon=epsilon, delta=delta, n_data0=20, n_data1=20)
```

Objective: `total_error_complex_displacement_onemode_mulstate`. Data has columns `[alpha_real, alpha_imag, label]`.

Paper connection: this is closest to the one-mode complex displacement family used for the circular dark-matter-style hypothesis tests. The paper's idealized example is identity/zero displacement versus a uniformly random phase at fixed amplitude; this script uses a center/radius band versus a ring.

## `complex_one_dimensional_concentric_circle_ECD.py`

Purpose: complex displacement classification on Lissajous/concentric-curve-like data.

Data:

```python
data = data_lissajous_curve(delta0, delta1, A0=0, A1=epsilon, ndata0=1, ndata1=50)
```

It uses a stronger photon-number penalty via:

```python
penalty(n_input, n_constraint, n_coefficient)
```

Paper connection: this is another curved complex-displacement task in the same spirit as the paper's circle and RF trajectory examples. It is a good starting point for curved complex-valued sensing tasks.

## `main_two_dimensional_GAU.py`

Purpose: Gaussian-state baseline for two-dimensional displacement classification.

Functions:

- `beam_splitter_mean_cov_q1q2`: propagates Gaussian means/covariances through beam splitters, displacement, and another beam splitter.
- `Gaussian_2D_pdf`: evaluates the 2D Gaussian density.
- `MLE_estimator`: compares class likelihoods and returns the maximum-likelihood class.
- `two_dimensional_GAU_error`: integrates classification error with Monte Carlo integration.

Paper connection: Gaussian baseline comparison, not the universal ECD VQC. This file is not an optimizer script by itself; it provides Gaussian baseline functions.

## `main.py`

Purpose: shared library for all quantum primitives, ECD circuits, error objectives, data generation, Gaussian baselines, Wigner/state utilities, and Helstrom calculations.

Do not usually run `main.py` directly. Import functions from it or use the simulation scripts.
