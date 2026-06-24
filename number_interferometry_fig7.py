"""Figure 7 number-state interferometry protocol.

This script implements the number-interferometry protocol discussed in section
5.1 and Fig. 7 of Liao, Zhang, and Zhuang (2024). The task is binary
hypothesis testing for one-mode complex displacement:

    H0: no displacement, D(0)
    H1: circular displacement, D(alpha), |alpha| = epsilon,
        arg(alpha) uniformly random

The distilled protocol from the paper uses a number-state probe |n> and photon
counting. The decision POVM is

    Pi0 = |n><n|,   Pi1 = I - |n><n|.

For a number state, the circular phase average is simple because the overlap
only depends on |alpha|:

    <n|D(alpha)|n> = exp(-|alpha|^2 / 2) L_n(|alpha|^2),

so the equal-prior error is

    P_E(epsilon, n) = 1/2 * |<n|D(epsilon)|n>|^2.

For n = N_S = 1, L_1(x) = 1 - x, so the error reaches zero at epsilon = 1,
which is the threshold behavior discussed around Figs. 6 and 7.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import eval_laguerre, roots_laguerre

from main import complex_displacement_operator, dagger, number_state


OUTPUT_DIR = Path("Data_Save/Number_Interferometry")


def number_state_overlap(epsilon, n):
    """
    Compute the analytical number-state displacement overlap.

    :formula: <n|D(alpha)|n> = exp(-|alpha|^2/2) L_n(|alpha|^2)
    :param epsilon: displacement radius |alpha|
    :param n: photon number of the probe state |n>
    :return: analytical overlap
    """
    epsilon = np.asarray(epsilon, dtype=float)
    return np.exp(-(epsilon ** 2) / 2) * eval_laguerre(n, epsilon ** 2)


def number_interferometry_error(epsilon, n):
    """
    Equal-prior error probability for the Fig. 7 number-interferometry receiver.

    :formula: P_E = 1/2 |<n|D(epsilon)|n>|^2
    :param epsilon: displacement radius |alpha|
    :param n: photon number of the probe state |n>
    :return: error probability
    """
    overlap = number_state_overlap(epsilon, n)
    return 0.5 * np.abs(overlap) ** 2


def first_zero_threshold(n):
    """
    Return the first zero-error threshold epsilon for the number state |n>.

    :formula: L_n(epsilon^2) = 0, epsilon_th = sqrt(x_1^(n))
    :param n: photon number of the probe state |n>
    :return: smallest positive threshold epsilon, or None for n = 0
    """
    if n <= 0:
        return None
    roots, _ = roots_laguerre(n)
    return float(np.sqrt(np.min(roots)))


def numerical_overlap(epsilon, n, Nt=30, theta=0.0):
    """
    Check the analytical overlap using the finite-cutoff displacement in main.py.

    :formula: overlap = <n|D(epsilon e^{i theta})|n>
    :param epsilon: displacement radius |alpha|
    :param n: photon number of the probe state |n>
    :param Nt: Fock-space truncation dimension
    :param theta: displacement phase angle
    :return: complex finite-cutoff overlap
    """
    if Nt <= n:
        raise ValueError("Nt must be larger than n")
    state = number_state(n, Nt).to(torch.complex128)
    alpha_real = torch.tensor(epsilon * np.cos(theta), dtype=torch.float64)
    alpha_img = torch.tensor(epsilon * np.sin(theta), dtype=torch.float64)
    D = complex_displacement_operator(alpha_real, alpha_img, Nt)
    return (dagger(state) @ D @ state)[0, 0]


def numerical_circular_error(epsilon, n, Nt=30, n_theta=64):
    """
    Numerically average the photon-counting error over displacement phase.

    This is mostly a sanity check. The analytical curve is the source of truth
    for the figure because the exact number-state overlap is phase independent.

    :formula: P_E = 1/(2M) sum_k |<n|D(epsilon e^{i theta_k})|n>|^2
    :param epsilon: displacement radius |alpha|
    :param n: photon number of the probe state |n>
    :param Nt: Fock-space truncation dimension
    :param n_theta: number of phase samples
    :return: numerical finite-cutoff error probability
    """
    total = 0.0
    for theta in np.linspace(0, 2 * np.pi, n_theta, endpoint=False):
        overlap = numerical_overlap(epsilon, n, Nt=Nt, theta=theta)
        total = total + torch.abs(overlap) ** 2
    return (0.5 * total / n_theta).detach().item()


def required_n_bound(epsilon):
    """
    Paper bound for the photon number needed to reach the threshold scale.

    The exact zero locations are roots of L_n(epsilon^2). This helper gives the
    simple bound quoted in the paper, n = ceil(2 / epsilon^2 - 1).

    :formula: n = ceil(2/epsilon^2 - 1)
    :param epsilon: displacement radius |alpha|
    :return: photon-number estimate from the paper bound
    """
    if epsilon <= 0:
        return np.inf
    return int(np.ceil(2 / (epsilon ** 2) - 1))


def make_figure(epsilon_max=2.0, n_values=(1, 2, 4, 8), save=True, show=True):
    """
    Plot the Fig. 7 number-interferometry error curves.

    :param epsilon_max: largest displacement radius on the plot
    :param n_values: photon numbers to compare
    :param save: whether to save PNG and NPY outputs
    :param show: whether to display the figure
    :return: epsilon grid and dictionary of error curves
    """
    epsilons = np.linspace(0.0, epsilon_max, 500)
    curves = {}

    plt.figure(figsize=(7, 4.5))
    for n in n_values:
        errors = number_interferometry_error(epsilons, n)
        curves[n] = errors
        threshold = first_zero_threshold(n)
        label = f"|{n}>"
        if threshold is not None and threshold <= epsilon_max:
            label += f", eps_th={threshold:.3f}"
        plt.plot(epsilons, errors, linewidth=2, label=label)
        if threshold is not None and threshold <= epsilon_max:
            plt.axvline(threshold, color="0.75", linestyle="--", linewidth=0.8)

    plt.axhline(0.5, color="0.8", linestyle=":", linewidth=1)
    plt.xlabel("displacement radius epsilon")
    plt.ylabel("error probability")
    plt.title("Figure 7 number-state interferometry protocol")
    plt.ylim(-0.02, 0.52)
    plt.legend()
    plt.tight_layout()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(OUTPUT_DIR / "figure7_number_interferometry.png", dpi=200)
        np.save(OUTPUT_DIR / "epsilons.npy", epsilons)
        for n, errors in curves.items():
            np.save(OUTPUT_DIR / f"error_n{n}.npy", errors)

    if show:
        plt.show()
    else:
        plt.close()

    return epsilons, curves


def print_threshold_table(n_values=(1, 2, 4, 8, 16)):
    """
    Print the first zero-error threshold for several number states.

    :param n_values: photon numbers to summarize
    :return: None
    """
    print("number-state thresholds from L_n(epsilon^2)=0")
    for n in n_values:
        threshold = first_zero_threshold(n)
        print(f"n={n:2d}  epsilon_th={threshold:.6f}  paper_bound_scale~sqrt(2/(n+1))={np.sqrt(2/(n+1)):.6f}")


def smoke_test_numerics():
    """
    Compare analytical and finite-cutoff numerical errors at the n=1 threshold.

    :return: None
    """
    n = 1
    epsilon = 1.0
    analytic = number_interferometry_error(epsilon, n)
    numerical = numerical_circular_error(epsilon, n, Nt=20, n_theta=16)
    print(f"analytic P_E(n=1, epsilon=1):  {analytic:.6e}")
    print(f"numerical P_E(n=1, epsilon=1): {numerical:.6e}")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    print_threshold_table()
    smoke_test_numerics()
    make_figure(save=True, show=True)
