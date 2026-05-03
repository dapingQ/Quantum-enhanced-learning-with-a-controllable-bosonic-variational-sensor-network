# Quantum Sensing Project Documentation

This folder documents the simulation code for:

Pengcheng Liao, Bingzhi Zhang, and Quntao Zhuang, "Quantum-enhanced learning with a controllable bosonic variational sensor network," Quantum Science and Technology 9, 045040 (2024), DOI: `10.1088/2058-9565/ad752d`.

The paper proposes a generalized SLAEN workflow for physical-layer data classification. Classical data labels are represented by quantum sensing channels, mainly bosonic displacement channels. A controllable bosonic variational sensor network learns both the probe state and the measurement. In this repository, the learned circuits are implemented with echoed conditional displacement (ECD) layers acting on a control qubit and one or more truncated bosonic modes.

## Quick Start

Most executable scripts follow the same pattern:

1. Generate labelled displacement data.
2. Initialize ECD circuit parameters.
3. Call a `total_error_*` objective from `main.py`.
4. Add the photon-number penalty `(n_input - n_constraint) ** 2`.
5. Optimize with `torch.optim.Adam`.
6. Save traces when `save = True`.

Example command:

```powershell
python one_dimensional_linear2_ECD.py
```

Long settings such as `N = 10000`, `N = 20000`, large `depth`, or large `Nt` can be slow. For debugging, reduce `N`, `Nr`, `depth`, and `Nt` first.

## Most Used Functions

These are the functions you will usually touch first.

| Function | Where | Purpose |
| --- | --- | --- |
| `data_one_dimensional_linear` | `main.py` | Clean real displacement dataset `[alpha, label]`. |
| `data_one_dimensional_linear_gaussian_noise` | `main.py` | Noisy real displacement dataset. |
| `data_binary_pqaussian_noise` | `main.py` | Noisy two-quadrature displacement dataset `[alpha_x, alpha_y, label]`. |
| `data_circle`, `data_circlevsring`, `data_lissajous_curve` | `main.py` | Complex phase-space datasets. |
| `complex_displacement_operator` | `main.py` | Builds the bosonic displacement operator `D(alpha)`. |
| `ECD_unitary` | `main.py` | One ECD variational layer. |
| `ECD_QM` | `main.py` | Stacks ECD layers for one qubit-mode circuit. |
| `total_error_displacement_onemode_mulstate` | `main.py` | Main one-mode real displacement objective. |
| `total_error_complex_displacement_onemode_mulstate` | `main.py` | Main complex displacement objective. |
| `total_error_displacement_twomode_mulstate` | `main.py` | Main two-mode ECD objective. |
| `energy_n_QM`, `energy_n_M`, `energy_n_QMM` | `main.py` | Mean photon number for energy constraints. |
| `error_probability_onemode_Gau`, `error_probability_twomode_Gau` | `main.py` | Gaussian SLAEN baseline objectives. |
| `helstrom_limit_torch`, `total_hl_displacement_onemode_mulstate` | `main.py` | Optimal-measurement benchmark utilities. |
| `beam_splitter_mean_cov_q1q2`, `two_dimensional_GAU_error` | `main_two_dimensional_GAU.py` | Two-dimensional Gaussian baseline tools. |

## Paper-To-Code Protocol

The paper-level protocol maps to the code as follows.

| Paper concept | Code location |
| --- | --- |
| Physical-layer data as sensing channels | `data_*` generators in `main.py` |
| Probe-preparation VQC `U_p` | First ECD loop inside `total_error_*` functions |
| Sensing channel | `complex_displacement_operator(...)` inside objectives |
| Measurement VQC `V_m` | Second ECD loop inside `total_error_*` functions |
| Qubit computational readout | `p0_out` and `p1_out` blocks |
| Probe energy constraint `N_S` | `energy_n_*` plus script-level penalty |
| Gaussian SLAEN baseline | `error_probability_*_Gau`, `main_two_dimensional_GAU.py` |
| Helstrom benchmark | `helstrom_limit*`, `displacement_discrimination_HL`, `total_hl_displacement_onemode_mulstate` |

Mathematically, each labelled data point defines a sensing channel:

$$
x_i \mapsto \mathcal{E}_{x_i},
\qquad
\mathcal{E}_{x_i}(\rho)=D(\alpha_i)\rho D^\dagger(\alpha_i).
$$

The learned preparation and measurement circuits are:

$$
|\psi_{\mathrm{in}}\rangle
=U_p|0\rangle_{\mathrm{qb}}|0\rangle,
\qquad
|\psi_i\rangle
=V_m\left(I\otimes D(\alpha_i)\right)|\psi_{\mathrm{in}}\rangle.
$$

The code computes the qubit readout probabilities by splitting the final state into qubit branches:

$$
p_{0,i}=\sum_n |\psi_{0,n}^{(i)}|^2,
\qquad
p_{1,i}=\sum_n |\psi_{1,n}^{(i)}|^2.
$$

For labels `y_i in {0, 1}`, the empirical readout error used by the ECD objectives is:

$$
\epsilon_i=p_{0,i}y_i^2+p_{1,i}(y_i-1)^2.
$$

Therefore class `0` is penalized when the output goes to qubit branch `1`, and class `1` is penalized when the output goes to branch `0`.

Most scripts optimize:

$$
\mathcal{L}(\theta)
=\sum_i \epsilon_i+
\left(\langle n\rangle-N_S\right)^2.
$$

This agrees with the paper's energy-constrained sensor-learning setup: the VQC is trained to reduce classification error while respecting a probe-energy budget.

## Core Conventions

`Nt` is the Fock-space truncation dimension. A one-mode qubit-mode state has shape `(2 * Nt, 1)`. A two-mode qubit-mode-mode state has shape `(2 * Nt * Nt, 1)`. A three-mode state has shape `(2 * Nt * Nt * Nt, 1)`.

Real one-dimensional displacement data usually has shape `(n, 2)`:

$$
[\alpha_x, y].
$$

Complex or two-quadrature displacement data usually has shape `(n, 3)`:

$$
[\alpha_x, \alpha_y, y],
\qquad
\alpha=\alpha_x+i\alpha_y.
$$

The phase-space convention is:

$$
D(\alpha)=\exp(\alpha a^\dagger-\alpha^\ast a).
$$

The code uses dimensionless quadratures:

$$
q=\frac{a+a^\dagger}{\sqrt{2}},
\qquad
p=\frac{i(a^\dagger-a)}{\sqrt{2}},
\qquad
[q,p]\approx i.
$$

The approximation sign appears because finite `Nt` truncates the infinite-dimensional oscillator. This is a code-level approximation, not a change to the paper's continuous-variable model.

## Operators In `main.py`

Useful functions:

- `dagger(A)`: conjugate transpose.
- `qt2torch(qt_object)`: convert a QuTiP object to `torch.complex128`.
- `destroy(N)`, `create(N)`: annihilation and creation operators.
- `position(N)`, `momentum(N)`: quadrature operators.
- `q_displacemetn(r, Nt)`: real-q displacement-like operator. The source name contains a typo.
- `complex_displacement_operator(alpha_real, alpha_img, Nt)`: finite-dimensional displacement operator.
- `squeezed_operator(r, theta, Nt)`: single-mode squeezing operator.
- `unitary_beam_splitter(theta, Nt)`: two-mode beam splitter.
- `phase_rotation(theta, Nt)`: phase rotation.
- `kerr(theta, Nt)`: Kerr nonlinearity.
- `SUM_gate(Nt)`: continuous-variable SUM-like gate.

Creation and annihilation operators:

$$
a=\sum_{n=1}^{N_t-1}\sqrt{n}\,|n-1\rangle\langle n|,
\qquad
a^\dagger=\sum_{n=0}^{N_t-2}\sqrt{n+1}\,|n+1\rangle\langle n|.
$$

The displacement operator is implemented with a BCH-style factorization:

$$
D(\alpha)
=e^{i\sqrt{2}\alpha_y q}
e^{-i\sqrt{2}\alpha_x p}
e^{-\alpha_x\alpha_y[q,p]}.
$$

When `[q,p]=i`, the last factor is the usual phase correction:

$$
e^{-\alpha_x\alpha_y[q,p]}=e^{-i\alpha_x\alpha_y}.
$$

The squeezing operator is:

$$
S(\xi)=\exp\left[\frac{\xi^\ast a^2-\xi(a^\dagger)^2}{2}\right],
\qquad
\xi=re^{i\theta}.
$$

The beam splitter uses an anti-Hermitian generator:

$$
U_{\mathrm{BS}}(\theta)
=\exp\left[\theta(-ab^\dagger+a^\dagger b)\right].
$$

Because the generator is already anti-Hermitian, the implementation uses `matrix_exp(H)`, not `matrix_exp(1j * H)`.

## ECD Circuit Primitives

The ECD layer is the basic universal-control block used by the learned bosonic VQC.

- `ECD_unitary(alpha1, alpha2, psi, theta, Nt)`: one ECD layer on one qubit and one mode.
- `ECD_QM(alphas, betas, Nt, depth)`: stack of ECD layers for a qubit-mode system.
- `ECD_unitary_QMM(...)`: applies one ECD layer to a selected mode inside a two-mode state.
- `ECD_unitary_QMMM(...)`: applies one ECD layer to a selected mode inside a three-mode state.
- `ECD_unitary_QM_Mulstate(...)`, `ECD_unitary_QMM_Mulstate(...)`: batched versions used in training objectives.

The one-layer ECD matrix is:

$$
U_{\mathrm{ECD}}=
\begin{pmatrix}
D^\dagger s e^{i(\psi-\pi/2)} & D^\dagger c \\
D c & -D s e^{-i(\psi-\pi/2)}
\end{pmatrix},
\qquad
c=\cos\frac{\theta}{2},\quad s=\sin\frac{\theta}{2}.
$$

Here:

$$
D=D(\alpha_1+i\alpha_2).
$$

A depth-`L` circuit is a product of ECD layers:

$$
U_{\mathrm{VQC}}
=\prod_{\ell=0}^{L-1}
U_{\mathrm{ECD}}(
\alpha_{2\ell},\alpha_{2\ell+1},
\beta_{2\ell},\beta_{2\ell+1}).
$$

In the one-mode ECD objective, `depth` means `L` ECD layers for `U_p` and another `L` ECD layers for `V_m`. The one-mode parameter vector has length `8 * depth`:

```python
alphas_t0_p = parameters[0 * depth:2 * depth]
alphas_t0_m = parameters[2 * depth:4 * depth]
betas_t0_p = parameters[4 * depth:6 * depth]
betas_t0_m = parameters[6 * depth:8 * depth]
```

## Energy Helpers

- `energy_n_M(state, Nt)`: mean photon number for a one-mode bosonic state.
- `energy_n_QM(state, Nt)`: mean photon number for one qubit plus one mode.
- `energy_n_QMM(state, Nt)`: total mean photon number for one qubit plus two modes.
- `energy_n_QMMM(state, Nt)`: total mean photon number for one qubit plus three modes.
- `p1p2_QMM`, `p1p2p3_QMMM`: marginal photon-number distributions.

For one qubit plus one mode:

$$
\langle n\rangle
=\sum_{n=0}^{N_t-1}
n\left(|\psi_{0,n}|^2+|\psi_{1,n}|^2\right).
$$

For a pure one-mode bosonic state:

$$
\langle n\rangle
=\sum_{n=0}^{N_t-1}n|\psi_n|^2.
$$

## Main ECD Objectives

Use these when training the controllable bosonic VQC.

- `error_probability_displacement_onemode(data, parameters, depth, Nt, entangle, r=0)`: one real displacement data point.
- `total_error_displacement_onemode(data, parameters, depth, Nt, entangle, r=0)`: looped real one-dimensional objective.
- `total_error_displacement_onemode_mulstate(data, parameters, depth, Nt, entangle="UEMR", r=0)`: vectorized one-mode real displacement objective. This is the most common training objective.
- `total_error_complex_displacement_onemode_mulstate(data, parameters, depth, Nt, entangle="UEMR", r=0)`: vectorized complex displacement objective for `[alpha_x, alpha_y, label]` data.
- `total_error_displacement_twomode_mulstate(...)`: vectorized two-mode objective.
- `error_probability_displacement_threemode(...)`: three-mode objective.
- `total_error_displacement_onemode_mulstate_fixedinput(...)`: optimize measurement for a fixed input state.
- `total_error_complex_displacement_onemode_mulstate_fixedinput(...)`: fixed-input complex objective.
- `total_hl_displacement_onemode_mulstate(...)`: prepares a probe, then evaluates an optimal-measurement Helstrom benchmark.

Typical use:

```python
from main import data_one_dimensional_linear, total_error_displacement_onemode_mulstate

data = data_one_dimensional_linear(epsilon=0.4, delta=0.0, n_data=10)
loss, n_input, state_in = total_error_displacement_onemode_mulstate(
    data=data,
    parameters=x,
    depth=15,
    Nt=10,
    entangle="UEMR",
)
objective = loss + (n_input - n_constraint) ** 2
```

## Gaussian Baselines

Gaussian baseline functions model squeezed Gaussian probes, Gaussian transformations, and homodyne or likelihood readout. They are the comparison class for the generalized non-Gaussian ECD VQC.

- `error_probability_onemode_Gau(data, r, threshold)`: one-mode Gaussian baseline.
- `total_error_onemode_GAU(data, r, threshold)`: looped one-mode Gaussian baseline.
- `error_probability_twomode_Gau(data, bs_parameters, r)`: two-mode Gaussian baseline.
- `total_error_twomode_GAU(data, bs_parameters, gamma)`: looped two-mode Gaussian baseline.
- `main_two_dimensional_GAU.py`: additional two-dimensional Gaussian maximum-likelihood tools.

For one-mode squeezing:

$$
V=
\begin{pmatrix}
e^{-2r}/2 & 0 \\
0 & e^{2r}/2
\end{pmatrix},
\qquad
\mu_q=\sqrt{2}\alpha_x.
$$

With homodyne threshold `tau`:

$$
P(q>\tau)
=\frac{1}{2}\left[
1+\operatorname{erf}\left(
\frac{\mu_q-\tau}{\sqrt{2}\sigma_q}
\right)
\right].
$$

For the two-mode Gaussian baseline:

$$
V'=S_2S_1V_0S_1^TS_2^T,
\qquad
\mu'=S_2\left(S_1\mu_0+\sqrt{2}[\alpha_x,0,\alpha_y,0]^T\right).
$$

## Helstrom Benchmarks

Use Helstrom functions to compare the learned measurement against the best possible binary quantum measurement for the prepared class states.

- `matrix_one_norm`, `matrix_one_norm_torch`: trace-norm helpers.
- `trace_distance`, `trace_distance_torch`: trace distance.
- `helstrom_limit`, `helstrom_limit_torch`: binary minimum-error Helstrom limit.
- `hl_1d_complex_displacement(data, inputstate, Nt=20)`: complex displacement Helstrom benchmark for a fixed input state.
- `displacement_discrimination_HL(inputrho, data, type)`: NumPy density-matrix Helstrom calculation.

The trace distance and equal-prior Helstrom limit are:

$$
T(\rho_0,\rho_1)=\frac{1}{2}\|\rho_0-\rho_1\|_1,
\qquad
P_{\mathrm{err}}^\ast
=\frac{1-T(\rho_0,\rho_1)}{2}.
$$

Equivalently:

$$
P_{\mathrm{err}}^\ast
=\frac{1}{2}\left(1-\frac{1}{2}\|\rho_0-\rho_1\|_1\right).
$$

For displacement classification, the class density matrices are:

$$
\rho_y
=\frac{1}{|\mathcal{D}_y|}
\sum_{i:y_i=y}
D(\alpha_i)\rho_{\mathrm{in}}D^\dagger(\alpha_i).
$$

## Data Generators

Real one-dimensional data:

- `data_one_dimensional_linear(epsilon, delta, n_data)`: class `0` near `+epsilon`, class `1` near `-epsilon`.
- `data_one_dimensional_linear_gaussian_noise(epsilon, delta, n_data)`: Gaussian jitter around `+epsilon` and `-epsilon`.
- `data_one_dimensional_linear_Gaussian(epsilon, delta, n_data)`: Gaussian samples. Current source writes both labels as `0`, so treat it as suspicious for classification.
- `data_one_dimensional_nonlinear(epsilon, delta, n_data)`: interleaved 1D clusters.

Complex and multidimensional data:

- `data_binary_pqaussian_noise(epsilon, sigma, n_data)`: noisy two-quadrature binary displacement data around `(+epsilon, 0)` and `(-epsilon, 0)`.
- `data_two_dimensional_binaryline(epsilon1, epsilon2, n_data, theta=0)`: two parallel labelled lines, optionally rotated.
- `data_two_dimensional_linear_binaryline_variation(epsilon1, epsilon2, delta, n_data)`: two labelled lines with coordinate variation.
- `data_circle(radius0, radius1, n_data0, n_data1, random=False)`: two labelled circles.
- `data_circlevsring(epsilon, delta, n_data0, n_data1)`: center/radius band versus ring.
- `data_lissajous_curve(delta0, delta1, A0, A1, ndata0, ndata1, wx=np.pi, wy=np.pi)`: Lissajous-style complex trajectories.
- `data_fermat_spiral`, `data_semi_cirle`, `data_xorline`, `data_three_dimensional_linear_parallel_plane`: additional toy geometries.
- `generate_training_data(w1, w2, epsilon, N, alpha)`: random 2D linearly separable data with a margin.
- `polar_to_cartesian(polar_coordinates)`: polar-to-Cartesian utility.

Useful dataset formulas:

$$
\text{linear 1D:}\qquad
\alpha_0\in[\epsilon-\delta,\epsilon+\delta],
\qquad
\alpha_1=-\alpha_0.
$$

$$
\text{noisy 1D:}\qquad
\alpha_0\sim\mathcal{N}(\epsilon,\delta^2),
\qquad
\alpha_1\sim\mathcal{N}(-\epsilon,\delta^2).
$$

$$
\text{circle data:}\qquad
(\alpha_x,\alpha_y)=r(\cos\theta,\sin\theta).
$$

$$
\text{Lissajous data:}\qquad
\alpha_x=A\sin(w_x t),
\qquad
\alpha_y=A\sin(w_y t+\delta).
$$

## Simulation Files

### `binary_displacement_ECD.py`

Purpose: simplest binary real displacement discrimination.

```python
data = torch.tensor([[epsilon, 0],
                     [-epsilon, 1]])
```

Objective: `total_error_displacement_onemode_mulstate(...) + (n - n_constraint) ** 2`.

Use this when testing the smallest threshold-style benchmark.

### `one_dimensional_linear1_ECD.py`

Purpose: one-dimensional multiple-point real displacement discrimination with manually chosen support:

```python
data = torch.tensor([[epsilon, 0], [D, 0], [(epsilon + D) / 2, 0],
                     [-epsilon, 1], [-D, 1], [-(epsilon + D) / 2, 1]])
```

This file is useful for hand-controlled support points.

### `one_dimensional_linear2_ECD.py`

Purpose: clean reusable one-dimensional linear benchmark:

```python
data = data_one_dimensional_linear(epsilon, delta, n_data=10)
```

This is the best first file to edit for one-dimensional noisy training data.

### `one_dimensional_linear3_ECD.py`

Purpose: deeper and higher-cutoff one-dimensional linear benchmark. It usually uses larger `Nt`, larger `depth`, and lower Adam learning rate.

Use this when checking whether a larger Hilbert-space cutoff and deeper VQC improve convergence.

### `one_dimensional_nonlinear_ECD.py`

Purpose: nonlinear one-dimensional displacement classification with interleaved labels:

$$
y=0\text{ near }\{-2\epsilon,+\epsilon\},
\qquad
y=1\text{ near }\{-\epsilon,+2\epsilon\}.
$$

### `complex_one_dimensional_circlevsring_ECD.py`

Purpose: complex displacement classification between a center/radius band and a ring.

The current `data_circlevsring` signature is:

```python
data_circlevsring(epsilon, delta, n_data0, n_data1)
```

So if a script calls `n_data=...`, update it to:

```python
data = data_circlevsring(epsilon=epsilon, delta=delta, n_data0=20, n_data1=20)
```

This is close to the paper's circular complex-displacement examples, but the exact code task is center/radius-band versus ring.

### `complex_one_dimensional_concentric_circle_ECD.py`

Purpose: curved complex-displacement classification with Lissajous-style data:

```python
data = data_lissajous_curve(delta0, delta1, A0=0, A1=epsilon, ndata0=1, ndata1=50)
```

This is useful for nonlinear phase-space trajectories.

### `main_two_dimensional_GAU.py`

Purpose: two-dimensional Gaussian baseline, not the main ECD optimizer.

Important functions:

- `beam_splitter_mean_cov_q1q2`: propagate Gaussian means/covariances.
- `Gaussian_2D_pdf`: evaluate a 2D Gaussian density.
- `MLE_estimator`: choose the class with larger likelihood.
- `two_dimensional_GAU_error`: estimate classification error by Monte Carlo integration.

### `main_function_walkthrough.py`

Purpose: interactive walkthrough with `#%%` cells for VS Code/Jupyter-style exploration. Use this when learning the useful functions step by step.

### `main.py`

Purpose: shared library for quantum primitives, ECD circuits, objectives, data generators, Gaussian baselines, Wigner/state utilities, and Helstrom calculations. Do not usually run it directly.

## Adding Noise

There are two meanings of noise in this codebase:

1. Dataset noise: jitter the displacement samples before the quantum simulation sees them.
2. Quantum/readout noise: alter the state evolution or final probabilities.

The paper's main robustness/noise discussion is closest to additive random displacement noise. The least invasive implementation is dataset noise.

For real displacement noise:

$$
\tilde{\alpha}_x=\alpha_x+\eta,
\qquad
\eta\sim\mathcal{N}(0,\sigma^2).
$$

For two-quadrature displacement noise:

$$
\tilde{\alpha}
=(\alpha_x+\eta_q)+i(\alpha_y+\eta_p),
\qquad
\eta_q,\eta_p\sim\mathcal{N}(0,\sigma^2).
$$

The corresponding noisy displacement is:

$$
D(\tilde{\alpha})=D(\alpha+\eta_q+i\eta_p).
$$

### Add Dataset Noise

In `one_dimensional_linear2_ECD.py`, replace:

```python
data = data_one_dimensional_linear(epsilon, delta, n_data=10)
```

with:

```python
sigma = 0.05
data = data_one_dimensional_linear_gaussian_noise(epsilon, sigma, n_data=10)
```

For the two-quadrature noisy binary setting:

```python
data = data_binary_pqaussian_noise(epsilon, sigma=0.05, n_data=20)
```

This returns `[alpha_x, alpha_y, label]`, so use it with `total_error_complex_displacement_onemode_mulstate`.

For binary two-point displacement in `binary_displacement_ECD.py`:

```python
sigma = 0.05
noise0 = np.random.normal(0, sigma)
noise1 = np.random.normal(0, sigma)
data = torch.tensor([[epsilon + noise0, 0],
                     [-epsilon + noise1, 1]])
```

For any complex dataset:

```python
sigma = 0.05
data = data_circle(radius0=0.0, radius1=epsilon, n_data0=20, n_data1=20)
data[:, 0:2] = data[:, 0:2] + sigma * torch.randn_like(data[:, 0:2])
```

### Make Noise Reproducible

Place this near the top of `minimize_target`, before data generation and parameter initialization:

```python
np.random.seed(int(randomization))
torch.manual_seed(int(randomization))
```

### Add A Reusable Noise Helper

Add this near the data generators in `main.py`:

```python
def add_coordinate_gaussian_noise(data, sigma, coordinate_columns=None):
    noisy = data.clone()
    if coordinate_columns is None:
        coordinate_columns = list(range(data.shape[1] - 1))
    noisy[:, coordinate_columns] = noisy[:, coordinate_columns] + sigma * torch.randn_like(noisy[:, coordinate_columns])
    return noisy
```

Then use:

```python
data = data_one_dimensional_linear(epsilon, delta, n_data=10)
data = add_coordinate_gaussian_noise(data, sigma=0.05)
```

### Add Quantum Channel Noise

Edit inside these functions when the quantum state itself should be noisy:

- `total_error_displacement_onemode_mulstate`
- `error_probability_displacement_onemode`
- `total_error_displacement_onemode_mulstate_fixedinput`
- `total_error_complex_displacement_onemode_mulstate`
- `total_error_displacement_twomode_mulstate`

The clean pure-state channel line usually looks like:

```python
state_mul = torch.concatenate((state_mul, Displacement @ state), 1)
```

A Monte Carlo random displacement-noise branch can be inserted as:

```python
noise_q = torch.tensor(np.random.normal(0, sigma))
noise_p = torch.tensor(np.random.normal(0, sigma))
Noise = torch.kron(
    torch.eye(2, dtype=torch.complex128),
    complex_displacement_operator(noise_q, noise_p, Nt=Nt),
)
state_mul = torch.concatenate((state_mul, Noise @ Displacement @ state), 1)
```

The Monte Carlo channel approximation is:

$$
\mathcal{E}_{\mathrm{noise}}(\rho)
\approx \frac{1}{M}\sum_{m=1}^M
D(\alpha+\eta_m)\rho D^\dagger(\alpha+\eta_m).
$$

A general mixed-state channel would be:

$$
\rho'=\sum_k K_k\rho K_k^\dagger,
\qquad
\sum_k K_k^\dagger K_k=I.
$$

Physical loss, dephasing, damping, or thermal noise requires density matrices. The current main ECD paths mostly propagate state vectors, so those channels require a larger refactor.

### Add Readout Noise

For detector bit-flip noise with probability `p_flip`, replace the clean probabilities:

```python
p0_out = torch.real(dagger(state0out) @ state0out)
p1_out = torch.real(dagger(state1out) @ state1out)
```

with:

```python
p0_clean = torch.real(dagger(state0out) @ state0out)
p1_clean = torch.real(dagger(state1out) @ state1out)
p0_out = (1 - p_flip) * p0_clean + p_flip * p1_clean
p1_out = (1 - p_flip) * p1_clean + p_flip * p0_clean
```

Probability form:

$$
\begin{pmatrix}
\tilde{p}_0 \\
\tilde{p}_1
\end{pmatrix}
=
\begin{pmatrix}
1-p_{\mathrm{flip}} & p_{\mathrm{flip}} \\
p_{\mathrm{flip}} & 1-p_{\mathrm{flip}}
\end{pmatrix}
\begin{pmatrix}
p_0 \\
p_1
\end{pmatrix}.
$$

### Add Gaussian Baseline Noise

For Gaussian baselines, add noise to the covariance matrix:

$$
V_{\mathrm{noisy}}=V+\sigma^2I.
$$

In `error_probability_onemode_Gau`:

```python
sigma2 = 0.05 ** 2
V = V + sigma2 * torch.eye(2)
```

In two-mode Gaussian baselines, add `sigma2 * torch.eye(4)` to the 4x4 covariance matrix.

The noisy one-mode homodyne probability becomes:

$$
P(q>\tau)=\frac{1}{2}\left[1+\operatorname{erf}\left(
\frac{\mu_q-\tau}{\sqrt{2(V_{\mathrm{noisy}})_{qq}}}
\right)\right].
$$

## Wigner, States, And Analytic Utilities

State constructors and diagnostics:

- `number_state`: Fock basis state.
- `squeezing_vacuum_state`: squeezed vacuum expansion.
- `binomial_state`, `reciprocal_binomial_state`, `binomial_code_state`: non-Gaussian code-like states.
- `GKP_state_approx`, `GKP_Wigner`: approximate GKP utilities.
- `cat_state`, `cat_vacuum_superposition_state`, `cat_state_energy`: cat-state utilities.
- `wigner_function_onemode`, `wigner_matrix_onemode`: one-mode Wigner utilities.
- `wigner_characreristic_funciton_two_mode`, `wigner_funciton_two_mode`: two-mode Wigner utilities. Source names contain typos.

Fock state:

$$
|n\rangle=e_n.
$$

Cat state:

$$
|\mathrm{cat}\rangle\propto D(\alpha)|0\rangle+e^{i\theta}D(-\alpha)|0\rangle.
$$

Cat-state energy formula used in `cat_state_energy`:

$$
\langle n\rangle
=|\alpha|^2
\frac{1-\cos\theta\,e^{-2|\alpha|^2}}
{1+\cos\theta\,e^{-2|\alpha|^2}}.
$$

## Math Consistency Notes

I checked the documentation against the current implementation and the paper-level protocol.

- The docs' central pipeline `U_p -> D(alpha) -> V_m -> qubit readout` matches the paper's generalized SLAEN idea and the code's `total_error_*` objectives.
- The displacement formulas match `complex_displacement_operator`. The only caveat is finite Fock cutoff: `[q,p]` is only approximately `i` after truncation.
- The beam-splitter formula matches the code because its generator is anti-Hermitian. Adding another factor of `i` would not match the implementation.
- The energy penalty matches the scripts' use of `(n_input - n_constraint) ** 2`, where `n_constraint` corresponds to the paper's probe-energy constraint `N_S`.
- The Helstrom expression is the standard equal-prior binary limit and agrees with the code's trace-distance helpers.
- The Gaussian baseline equations describe the Gaussian comparison class, while the ECD objectives describe the controllable non-Gaussian VQC. They should not be mixed as the same model.
- Some script names are informal. For exact behavior, trust the data construction inside each script rather than the filename.

## Recommended Edit Locations

- Clean 1D displacement task: `one_dimensional_linear2_ECD.py`.
- Simplest binary benchmark: `binary_displacement_ECD.py`.
- Noisy 1D data: replace the data generator with `data_one_dimensional_linear_gaussian_noise`.
- Noisy two-quadrature data: use `data_binary_pqaussian_noise` with `total_error_complex_displacement_onemode_mulstate`.
- Complex circle/ring data: `complex_one_dimensional_circlevsring_ECD.py` and `data_circlevsring`.
- Curved phase-space data: `complex_one_dimensional_concentric_circle_ECD.py` and `data_lissajous_curve`.
- Readout noise: edit `p0_out`/`p1_out` blocks in the relevant objective function.
- Physical channel noise: refactor pure-state propagation in `main.py` into density-matrix propagation.
- Gaussian baseline noise: add variance directly to the covariance matrix in `error_probability_*_Gau` or `main_two_dimensional_GAU.py`.

## Dependencies

The project uses:

- `matplotlib`
- `numpy`
- `qutip`
- `scipy`
- `torch`

These are listed in `pyproject.toml`.
