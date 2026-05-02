"""Step-by-step walkthrough of useful functions in main.py.

Run this file cell-by-cell in VS Code, Spyder, or Jupyter-compatible editors
that understand "#%%" cell markers.

The goal is to understand the codebase without launching the long production
training scripts. Most examples use small Nt/depth values so they run quickly.
"""

#%%
# 1. Imports and basic setup
#
# main.py contains the shared quantum-sensing utilities. The executable scripts
# such as binary_displacement_ECD.py mostly import these functions, choose data,
# initialize parameters, and optimize.

import matplotlib.pyplot as plt
import numpy as np
import qutip as qt
import torch

from main import (
    ECD_QM,
    ECD_unitary,
    Gaussian_error_onemode,
    cat_state,
    complex_displacement_operator,
    dagger,
    data_binary_pqaussian_noise,
    data_circle,
    data_circlevsring,
    data_lissajous_curve,
    data_one_dimensional_linear,
    data_one_dimensional_linear_gaussian_noise,
    data_one_dimensional_nonlinear,
    data_two_dimensional_binaryline,
    destroy,
    energy_n_M,
    energy_n_QM,
    error_probability_onemode_Gau,
    helstrom_limit_torch,
    momentum,
    number_state,
    position,
    squeezed_operator,
    total_error_complex_displacement_onemode_mulstate,
    total_error_displacement_onemode_mulstate,
)

torch.set_default_dtype(torch.float64)
np.random.seed(0)
torch.manual_seed(0)


#%%
# 2. Bosonic operators
#
# Nt is the Fock-space cutoff. Larger Nt is more accurate but much slower.
# destroy/create/position/momentum build truncated oscillator operators.

Nt = 6

a = destroy(Nt)
q = position(Nt)
p = momentum(Nt)

print("annihilation shape:", a.shape)
print("position shape:", q.shape)
print("momentum shape:", p.shape)
print("q Hermitian check:", torch.allclose(q, dagger(q)))
print("p Hermitian check:", torch.allclose(p, dagger(p)))


#%%
# 3. Simple states and photon number
#
# number_state returns a one-mode Fock state. energy_n_M computes the mean
# photon number for a one-mode state without the control qubit.

vac = number_state(0, Nt)
one = number_state(1, Nt)
two = number_state(2, Nt)

print("vacuum energy:", energy_n_M(vac, Nt).item())
print("|1> energy:", energy_n_M(one, Nt).item())
print("|2> energy:", energy_n_M(two, Nt).item())


#%%
# 4. Displacement and squeezing operators
#
# complex_displacement_operator(alpha_real, alpha_img, Nt) implements D(alpha).
# The sensing data in this project is usually represented as displacement
# coordinates followed by a binary label.

alpha_real = torch.tensor(0.25)
alpha_img = torch.tensor(0.10)

D = complex_displacement_operator(alpha_real, alpha_img, Nt)
S = squeezed_operator(torch.tensor(0.2), torch.tensor(0.0), Nt)

displaced_vac = D @ vac.to(torch.complex128)
squeezed_vac = S @ vac.to(torch.complex128)

print("D shape:", D.shape)
print("displaced vacuum energy:", energy_n_M(displaced_vac, Nt).item())
print("squeezed vacuum energy:", energy_n_M(squeezed_vac, Nt).item())

photon_numbers = np.arange(Nt)
vac_prob = torch.abs(vac.reshape(-1)) ** 2
displaced_prob = torch.abs(displaced_vac.reshape(-1)) ** 2
squeezed_prob = torch.abs(squeezed_vac.reshape(-1)) ** 2

width = 0.25
plt.figure(figsize=(7, 4))
plt.bar(photon_numbers - width, vac_prob.detach().numpy(), width=width, label="vacuum")
plt.bar(photon_numbers, displaced_prob.detach().numpy(), width=width, label="D(alpha)|0>")
plt.bar(photon_numbers + width, squeezed_prob.detach().numpy(), width=width, label="S(r)|0>")
plt.xlabel("photon number n")
plt.ylabel("probability")
plt.title("Photon-number distribution")
plt.xticks(photon_numbers)
plt.legend()
plt.tight_layout()
plt.show()

q_grid = np.linspace(-4, 4, 120)
p_grid = np.linspace(-4, 4, 120)

qt_vac = qt.Qobj(vac.detach().numpy())
qt_displaced_vac = qt.Qobj(displaced_vac.detach().numpy())
qt_squeezed_vac = qt.Qobj(squeezed_vac.detach().numpy())

wigner_vac = qt.wigner(qt_vac, q_grid, p_grid)
wigner_displaced = qt.wigner(qt_displaced_vac, q_grid, p_grid)
wigner_squeezed = qt.wigner(qt_squeezed_vac, q_grid, p_grid)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
for ax, W, title in [
    (axes[0], wigner_vac, "vacuum"),
    (axes[1], wigner_displaced, "D(alpha)|0>"),
    (axes[2], wigner_squeezed, "S(r)|0>"),
]:
    im = ax.contourf(q_grid, p_grid, W, levels=60, cmap="RdBu_r")
    ax.set_title(title)
    ax.set_xlabel("q")
    ax.set_ylabel("p")
    ax.set_aspect("equal")

fig.colorbar(im, ax=axes, shrink=0.85, label="W(q, p)")
plt.show()


#%%
# 5. Data generators: clean 1D linear data
#
# Shape convention:
#   1D real displacement: [alpha_x, label]
#   2D/complex displacement: [alpha_x, alpha_y, label]

epsilon = 0.4
delta = 0.0
n_data_per_class = 3

data_1d = data_one_dimensional_linear(epsilon, delta, n_data_per_class)

print("1D linear data:")
print(data_1d)
print("shape:", data_1d.shape)

plt.figure(figsize=(6, 2.4))
plt.scatter(data_1d[:, 0], torch.zeros(data_1d.shape[0]), c=data_1d[:, 1], cmap="coolwarm", s=70)
plt.axvline(0, color="black", linewidth=1, alpha=0.4)
plt.yticks([])
plt.xlabel("displacement alpha_x")
plt.title("Clean 1D linear displacement data")
plt.tight_layout()
plt.show()


#%%
# 6. Data generators: noisy 1D data
#
# This is the easiest place to add noise to a simulation: replace the clean
# generator in a script with a noisy generator.

sigma = 0.05
data_1d_noisy = data_one_dimensional_linear_gaussian_noise(epsilon, sigma, n_data_per_class)

print("noisy 1D data:")
print(data_1d_noisy)

plt.figure(figsize=(6, 2.4))
plt.scatter(
    data_1d_noisy[:, 0],
    torch.zeros(data_1d_noisy.shape[0]),
    c=data_1d_noisy[:, 1],
    cmap="coolwarm",
    s=70,
)
plt.axvline(0, color="black", linewidth=1, alpha=0.4)
plt.yticks([])
plt.xlabel("displacement alpha_x")
plt.title("Noisy 1D displacement data")
plt.tight_layout()
plt.show()


#%%
# 7. Data generators: nonlinear and two-dimensional data
#
# These are used to build harder classification tasks.

data_nonlinear = data_one_dimensional_nonlinear(epsilon=0.25, delta=0.0, n_data=2)
data_2d_line = data_two_dimensional_binaryline(epsilon1=0.4, epsilon2=0.2, n_data=4, theta=0.2)
data_2d_noise = data_binary_pqaussian_noise(epsilon=0.4, sigma=0.03, n_data=4)

print("nonlinear 1D data shape:", data_nonlinear.shape)
print(data_nonlinear)
print("2D binary line data shape:", data_2d_line.shape)
print("2D Gaussian noisy data shape:", data_2d_noise.shape)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), constrained_layout=True)

axes[0].scatter(data_nonlinear[:, 0], torch.zeros(data_nonlinear.shape[0]), c=data_nonlinear[:, 1], cmap="coolwarm", s=65)
axes[0].axvline(0, color="black", linewidth=1, alpha=0.4)
axes[0].set_yticks([])
axes[0].set_xlabel("alpha_x")
axes[0].set_title("Nonlinear 1D")

axes[1].scatter(data_2d_line[:, 0], data_2d_line[:, 1], c=data_2d_line[:, 2], cmap="coolwarm", s=65)
axes[1].set_xlabel("alpha_x")
axes[1].set_ylabel("alpha_y")
axes[1].set_title("2D binary line")
axes[1].set_aspect("equal", adjustable="box")

axes[2].scatter(data_2d_noise[:, 0], data_2d_noise[:, 1], c=data_2d_noise[:, 2], cmap="coolwarm", s=65)
axes[2].set_xlabel("alpha_x")
axes[2].set_ylabel("alpha_y")
axes[2].set_title("2D Gaussian noise")
# axes[2].set_aspect("equal", adjustable="box")

plt.show()


#%%
# 8. Circle/ring and Lissajous-style data
#
# These are complex-displacement datasets: alpha_x and alpha_y are the two
# quadratures. They connect to the project examples with circular/curved data.

data_circle_example = data_circle(radius0=0.0, radius1=0.5, n_data0=8, n_data1=8)
data_ring_example = data_circlevsring(epsilon=0.5, delta=0.1, n_data0=8, n_data1=8)
data_lissajous_example = data_lissajous_curve(
    delta0=0.0,
    delta1=np.pi / 4,
    A0=0.0,
    A1=0.5,
    ndata0=2,
    ndata1=12,
)

print("circle data shape:", data_circle_example.shape)
print("circle-vs-ring data shape:", data_ring_example.shape)
print("lissajous data shape:", data_lissajous_example.shape)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
datasets = [
    (data_circle_example, "Circle data"),
    (data_ring_example, "Circle vs ring"),
    (data_lissajous_example, "Lissajous-style"),
]

for ax, (dataset, title) in zip(axes, datasets):
    ax.scatter(dataset[:, 0], dataset[:, 1], c=dataset[:, 2], cmap="coolwarm", s=45)
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.25)
    ax.axvline(0, color="black", linewidth=0.8, alpha=0.25)
    ax.set_xlabel("alpha_x")
    ax.set_ylabel("alpha_y")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")

plt.show()


#%%
# 9. ECD unitary for one layer
#
# ECD_unitary is the building block of the variational circuit. Each layer uses
# two displacement controls and two qubit-rotation controls.

alpha1 = torch.tensor(0.05)
alpha2 = torch.tensor(-0.02)
psi = torch.tensor(0.1)
theta = torch.tensor(0.3)

U_ecd = ECD_unitary(alpha1, alpha2, psi, theta, Nt)

print("ECD unitary shape:", U_ecd.shape)
print("Expected shape:", (2 * Nt, 2 * Nt))


#%%
# 10. Stacked ECD circuit
#
# ECD_QM stacks several ECD layers for a qubit plus one bosonic mode.

depth = 2
alphas = torch.tensor([0.05, -0.02, 0.03, 0.04])
betas = torch.tensor([0.1, 0.3, -0.2, 0.4])

U_stack = ECD_QM(alphas, betas, Nt=Nt, depth=depth)

print("stacked ECD shape:", U_stack.shape)


#%%
# 11. Mean photon number for a qubit-mode state
#
# energy_n_QM expects a state of shape (2 * Nt, 1), where the first Nt entries
# are qubit |0> and the next Nt entries are qubit |1>.

state_qm = torch.zeros((2 * Nt, 1), dtype=torch.complex128)
state_qm[0, 0] = 1.0

state_qm_after = U_stack @ state_qm

print("input energy:", energy_n_QM(state_qm, Nt).item())
print("after ECD stack energy:", energy_n_QM(state_qm_after, Nt).item())

prob_before = torch.abs(state_qm.reshape(2, Nt)) ** 2
prob_after = torch.abs(state_qm_after.reshape(2, Nt)) ** 2
qm_photon_numbers = np.arange(Nt)
qm_width = 0.25

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
for ax, probs, title in [
    (axes[0], prob_before, "Before ECD stack"),
    (axes[1], prob_after, "After ECD stack"),
]:
    ax.bar(qm_photon_numbers - qm_width / 2, probs[0].detach().numpy(), width=qm_width, label="qubit |0>")
    ax.bar(qm_photon_numbers + qm_width / 2, probs[1].detach().numpy(), width=qm_width, label="qubit |1>")
    ax.set_xlabel("photon number n")
    ax.set_ylabel("probability")
    ax.set_title(title)
    ax.set_xticks(qm_photon_numbers)
    ax.legend()

plt.show()


#%%
# 12. One-mode displacement objective
#
# This is the central function used by binary_displacement_ECD.py and the
# one_dimensional_linear*_ECD.py scripts.
#
# Parameter layout for total_error_displacement_onemode_mulstate:
#   0:2*depth      alphas for preparation
#   2*depth:4*depth alphas for measurement
#   4*depth:6*depth betas for preparation
#   6*depth:8*depth betas for measurement

Nt_small = 4
depth_small = 1
data_small = data_one_dimensional_linear(epsilon=0.3, delta=0.0, n_data=1)

std_dev = np.sqrt(1.0 / (2 * depth_small))
alphas0 = np.random.randn(4 * depth_small) * std_dev
betas0 = np.random.uniform(-np.pi, np.pi, 4 * depth_small)
x0 = torch.tensor(np.concatenate((alphas0, betas0)), requires_grad=True)

error, input_energy, input_state = total_error_displacement_onemode_mulstate(
    data=data_small,
    parameters=x0,
    depth=depth_small,
    Nt=Nt_small,
    entangle="UEMR",
)

print("data:")
print(data_small)
print("error:", error.detach().item())
print("input energy:", input_energy.detach().item())
print("input state shape:", input_state.shape)

input_probs = torch.abs(input_state.reshape(2, Nt_small)) ** 2
small_photon_numbers = np.arange(Nt_small)
small_width = 0.25

plt.figure(figsize=(6, 3.2))
plt.bar(small_photon_numbers - small_width / 2, input_probs[0].detach().numpy(), width=small_width, label="qubit |0>")
plt.bar(small_photon_numbers + small_width / 2, input_probs[1].detach().numpy(), width=small_width, label="qubit |1>")
plt.xlabel("photon number n")
plt.ylabel("probability")
plt.title("Prepared probe state for 1D objective")
plt.xticks(small_photon_numbers)
plt.legend()
plt.tight_layout()
plt.show()


#%%
# 13. One optimization step
#
# The production scripts repeat this many times with Adam and save the best
# trace. Here we do one tiny step just to show how gradients flow.

n_constraint = 1.0
optimizer = torch.optim.Adam([x0], lr=0.01)

loss, n_input, _ = total_error_displacement_onemode_mulstate(
    data=data_small,
    parameters=x0,
    depth=depth_small,
    Nt=Nt_small,
    entangle="UEMR",
)
cost = loss + (n_input - n_constraint) ** 2
cost.backward()
optimizer.step()
optimizer.zero_grad()

print("one-step cost:", cost.detach().item())
print("updated first parameter:", x0[0].detach().item())

plt.figure(figsize=(4.8, 3.0))
plt.bar(["classification error", "energy penalty", "total cost"], [
    loss.detach().item(),
    ((n_input - n_constraint) ** 2).detach().item(),
    cost.detach().item(),
])
plt.ylabel("value")
plt.title("One training-step objective terms")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()


#%%
# 14. Complex-displacement objective
#
# Use this for data with [alpha_x, alpha_y, label], such as circles/rings.

Nt_small = 4
depth_small = 1
data_complex_small = data_circle(radius0=0.0, radius1=0.3, n_data0=2, n_data1=2)

alphas0 = np.random.randn(4 * depth_small) * np.sqrt(1.0 / (4 * depth_small))
betas0 = np.random.uniform(-np.pi, np.pi, 4 * depth_small)
x_complex = torch.tensor(np.concatenate((alphas0, betas0)), requires_grad=True)

error_c, n_c, state_c = total_error_complex_displacement_onemode_mulstate(
    data=data_complex_small,
    parameters=x_complex,
    depth=depth_small,
    Nt=Nt_small,
    entangle="UEMR",
)

print("complex data shape:", data_complex_small.shape)
print("complex objective error:", error_c.detach().item())
print("complex objective input energy:", n_c.detach().item())
print("complex input state shape:", state_c.shape)

plt.figure(figsize=(4.5, 4))
plt.scatter(data_complex_small[:, 0], data_complex_small[:, 1], c=data_complex_small[:, 2], cmap="coolwarm", s=75)
plt.axhline(0, color="black", linewidth=0.8, alpha=0.25)
plt.axvline(0, color="black", linewidth=0.8, alpha=0.25)
plt.xlabel("alpha_x")
plt.ylabel("alpha_y")
plt.title("Complex-displacement objective data")
plt.gca().set_aspect("equal", adjustable="box")
plt.tight_layout()
plt.show()


#%%
# 15. Gaussian baseline example
#
# Gaussian baselines do not use ECD circuits. They use squeezed Gaussian states
# and simple threshold/likelihood decisions.

data_point = torch.tensor([0.3, 0.0])
r = torch.tensor(0.2)
threshold = torch.tensor(0.0)

gau_error = error_probability_onemode_Gau(data_point, r, threshold)
print("one Gaussian-baseline error:", gau_error.detach().item())


#%%
# 16. A simple Gaussian analytical estimate
#
# Gaussian_error_onemode loops over a dataset and estimates the average error
# for a given energy constraint and threshold.

data_for_gau = data_one_dimensional_linear(epsilon=0.3, delta=0.0, n_data=4)
avg_gau_error = Gaussian_error_onemode(data_for_gau, n_constraint=1.0, thr=0.0)

print("average Gaussian analytical error:", avg_gau_error)

thresholds = np.linspace(-1.0, 1.0, 101)
errors_by_threshold = [Gaussian_error_onemode(data_for_gau, n_constraint=1.0, thr=thr) for thr in thresholds]

plt.figure(figsize=(6, 3.4))
plt.plot(thresholds, errors_by_threshold)
plt.axvline(0, color="black", linewidth=1, alpha=0.35)
plt.xlabel("threshold")
plt.ylabel("average error")
plt.title("Gaussian baseline error vs threshold")
plt.tight_layout()
plt.show()


#%%
# 17. Helstrom limit utilities
#
# helstrom_limit_torch takes two density matrices and returns the binary
# minimum-error limit for equal priors.

rho0 = vac.to(torch.complex128) @ dagger(vac.to(torch.complex128))
rho1 = one.to(torch.complex128) @ dagger(one.to(torch.complex128))

hl_orthogonal = helstrom_limit_torch(rho0, rho1)
print("Helstrom limit for |0> vs |1>:", torch.real(hl_orthogonal).item())

psi_plus = (vac.to(torch.complex128) + one.to(torch.complex128)) / np.sqrt(2)
rho_plus = psi_plus @ dagger(psi_plus)
hl_nonorthogonal = helstrom_limit_torch(rho0, rho_plus)
print("Helstrom limit for |0> vs (|0>+|1>)/sqrt(2):", torch.real(hl_nonorthogonal).item())


#%%
# 18. Cat state utility
#
# cat_state returns a superposition of displaced coherent-like states in the
# truncated Fock basis. The codebase also has GKP, binomial, ON, and other
# state helpers for analytical comparisons.

cat = cat_state(alpha=0.7, theta=np.pi, Nt=10, torch=True)
print("cat state shape:", cat.shape)
print("cat state energy:", energy_n_M(cat, Nt=10).item())

cat_probs = torch.abs(cat.reshape(-1)) ** 2
plt.figure(figsize=(6, 3.2))
plt.bar(np.arange(10), cat_probs.detach().numpy())
plt.xlabel("photon number n")
plt.ylabel("probability")
plt.title("Cat-state photon-number distribution")
plt.tight_layout()
plt.show()

cat_grid = np.linspace(-4, 4, 120)
qt_cat = qt.Qobj(cat.detach().numpy())
wigner_cat = qt.wigner(qt_cat, cat_grid, cat_grid)

plt.figure(figsize=(4.4, 3.8))
plt.contourf(cat_grid, cat_grid, wigner_cat, levels=60, cmap="RdBu_r")
plt.xlabel("q")
plt.ylabel("p")
plt.title("Cat-state Wigner function")
plt.gca().set_aspect("equal", adjustable="box")
plt.colorbar(label="W(q, p)")
plt.tight_layout()
plt.show()


#%%
# 19. Where each top-level script fits
#
# You can now read the simulation files with this mental model:
#
# binary_displacement_ECD.py:
#     minimal +/-epsilon displacement classification
#
# one_dimensional_linear*_ECD.py:
#     one-dimensional linearly separable displacement sweeps
#
# one_dimensional_nonlinear_ECD.py:
#     nonlinear 1D label geometry
#
# complex_one_dimensional_*_ECD.py:
#     complex displacement datasets such as rings, circles, and curves
#
# main_two_dimensional_GAU.py:
#     Gaussian baseline functions for 2D displacement measurement

print("Walkthrough complete. Try changing Nt_small, depth_small, or epsilon next.")
