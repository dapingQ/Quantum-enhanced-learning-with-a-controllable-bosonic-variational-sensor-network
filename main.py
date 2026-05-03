"""Numerical tools for controllable bosonic variational sensor networks.

This module implements the simulation backbone for Liao et al. (2024):
physical-layer data are encoded as bosonic displacement channels, a first
ECD-based VQC prepares a probe state, the channel acts on the probe, and a
second ECD-based VQC maps the quantum measurement result to a binary qubit
classification outcome.

The public experiment scripts import this file directly and optimize the
parameter vector with PyTorch autograd. Most routines therefore keep data and
state objects as torch tensors instead of NumPy arrays.
"""

import colorsys

import matplotlib
import torch
import numpy as np
import scipy
import math
import scipy.linalg as linalg
from scipy.special import assoc_laguerre
from scipy.integrate import dblquad
import qutip as qt
from multiprocessing import Pool
from datetime import datetime
import itertools
import random
import math
from scipy.integrate import quad
from torch.optim.lr_scheduler import StepLR
from scipy.integrate import simpson as simps

# Basic qubit operators. Bosonic operators are created on demand with the
# Fock cutoff Nt because their matrix size depends on the truncation.
paulio = torch.tensor([[1, 0], [0, 1]], dtype=torch.complex128)
paulix = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
pauliy = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
pauliz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)


def dagger(A):
    """
    Return the Hermitian adjoint used throughout the state and density-matrix calculations.

    :formula: A^\dagger = (A^*)^T
    :param A: input matrix
    :return: conjugate transpose of A
    """
    return A.conj().t()


def qt2torch(qt_object):
    return torch.tensor(qt_object.full(), dtype=torch.complex128, requires_grad=False)


def destroy(N):
    """
    Build the truncated bosonic annihilation operator in the Fock basis.

    :formula: a = sum_{n=1}^{N-1} sqrt(n) |n-1><n|
    :param N: Fock-space truncation dimension
    :return: annihilation operator a
    """
    a = qt.destroy(N)
    return qt2torch(a)


def create(N):
    """
    Build the truncated bosonic creation operator in the Fock basis.

    :formula: a^\dagger = sum_{n=0}^{N-2} sqrt(n+1) |n+1><n|
    :param N: Fock-space truncation dimension
    :return: creation operator a^\dagger
    """
    a_dag = qt.create(N)
    return qt2torch(a_dag)


def position(N):
    """
    Build the dimensionless position quadrature used for q-displacements and Wigner coordinates.

    :formula: q = (a + a^\dagger) / sqrt(2)
    :param N: Fock-space truncation dimension
    :return: position quadrature operator q
    """
    a, a_dag = qt.destroy(N), qt.create(N)
    q = (a + a_dag) / np.sqrt(2)
    return qt2torch(q)


def momentum(N):
    """
    Build the dimensionless momentum quadrature used for p-displacements and conjugate shifts.

    :formula: p = i(a^\dagger - a) / sqrt(2)
    :param N: Fock-space truncation dimension
    :return: momentum quadrature operator p
    """
    a, a_dag = qt.destroy(N), qt.create(N)
    p = 1j * (a_dag - a) / np.sqrt(2)
    return qt2torch(p)


def q_displacemetn(r, Nt):
    """
    Apply a real displacement along q by exponentiating the momentum generator.

    :formula: exp(-i r p)
    :param r: displacement amount along q
    :param Nt: Fock-space truncation dimension
    :return: q-displacement unitary
    """
    EM = -1j * r * momentum(Nt)
    eig, T = torch.linalg.eig(EM)  # diagonalizing Exponent matrix
    eig = eig.to(torch.complex128)
    X = T @ torch.diag_embed(torch.exp(eig)) @ dagger(T)

    return X


def complex_displacement_operator(alpha_real, alpha_img, Nt):
    """
    Construct the displacement channel operator that encodes one complex sensing datapoint into the bosonic mode.

    :formula: D(alpha) = exp(alpha a^\dagger - alpha^* a), alpha = alpha_real + i alpha_img
    :formula: D(alpha) = exp(i sqrt(2) alpha_img q) exp(-i sqrt(2) alpha_real p) exp(-alpha_real alpha_img [q,p])
    :param alpha_real: the real part of alpha
    :param alpha_img: the imaginary part of alpha
    :param Nt: the truncation dimension
    :return: the displacement operator D(alpha) representation in the number basis
    """

    x = position(Nt)
    p = momentum(Nt)

    eigx, dx = torch.linalg.eigh(x)  # diagonalizing x
    Dx = torch.mm(torch.mm(dx, torch.diag_embed(torch.exp(1j * np.sqrt(2) * alpha_img * eigx))),
                  dagger(dx))  # displacement in x

    eigp, dp = torch.linalg.eigh(p)  # diagonalizing p
    Dp = torch.mm(torch.mm(dp, torch.diag_embed(torch.exp(-1j * np.sqrt(2) * alpha_real * eigp))),
                  dagger(dp))  # displacement in p

    # D = torch.mm(Dx, Dp) * torch.exp(-1j * alpha_img * alpha_real)
    cmu = torch.diag(torch.mm(x, p) - torch.mm(p, x))
    # print("cmu:", cmu)
    D = torch.mm(Dx, Dp) @ torch.diag_embed(torch.exp(-alpha_real * alpha_img * cmu))
    return D


def squeezed_operator(r, theta, Nt):
    """
    Construct a one-mode squeezing unitary for Gaussian probe-state preparation and baselines.

    :formula: S(xi) = exp((xi^* a^2 - xi (a^\dagger)^2) / 2), xi = r exp(i theta)
    :param r: squeezing strength
    :param theta: squeezing phase
    :param Nt: Fock-space truncation dimension
    :return: squeezing unitary S(xi)
    """
    xi = r * torch.exp(1j * theta)
    EM = (torch.conj(xi) * destroy(Nt) @ destroy(Nt) - xi * create(Nt) @ create(Nt)) / 2
    eig, T = torch.linalg.eig(EM)  # diagonalizing Exponent matrix
    # print(np.around(dagger(T) @ EM @ T, 2))
    eig = eig.to(torch.complex128)
    S = T @ torch.diag_embed(torch.exp(eig)) @ dagger(T)
    return S



def unitary_beam_splitter(theta, Nt):
    """
    Construct a two-mode passive mixing unitary from the anti-Hermitian beam-splitter generator.

    :formula: U_BS(theta) = exp(theta(-a b^\dagger + a^\dagger b))
    :param theta: beam-splitter mixing angle
    :param Nt: cutoff dimension
    :return: two-mode beam-splitter unitary
    """
    a = destroy(Nt)
    adg = create(Nt)
    b = destroy(Nt)
    bdg = create(Nt)

    H = theta * (-torch.kron(a, bdg) + torch.kron(adg, b))  # the Exponent matrix
    """
    eig, T = torch.linalg.eigh(H)  # diagonalizing Exponent matrix
    # print(np.around(dagger(T) @ H @ T, 2))
    eig = eig.to(torch.complex128)
    U = T @ torch.diag_embed(torch.exp(-1j * eig)) @ dagger(T)
    """

    U2 = torch.matrix_exp(1 * H)
    return U2


def phase_rotation(theta, Nt):
    """
    Rotate a single bosonic mode in phase space by applying a photon-number-dependent phase.

    :formula: R(theta) = exp(-i theta a^\dagger a)
    :param theta: phase rotation angle
    :param Nt: Fock-space truncation dimension
    :return: phase rotation unitary
    """
    n = torch.arange(0, Nt)
    R = torch.diag_embed(torch.exp(-1j * theta * n))
    R = R.to(torch.complex128)
    return R


def kerr(theta, Nt):
    """
    Apply a single-mode Kerr nonlinearity as a quadratic photon-number phase.

    :formula: K(theta) = exp(-i theta (a^\dagger a)^2)
    :param theta: Kerr nonlinear phase
    :param Nt: Fock-space truncation dimension
    :return: Kerr unitary
    """
    n = torch.arange(0, Nt)
    H = n * n
    K = torch.diag_embed(torch.exp(-1j * theta * H))
    K = K.to(torch.complex128)
    return K


def SUM_gate(Nt):
    """
    Build the continuous-variable SUM gate used as a two-mode entangling primitive.

    :formula: U_SUM = exp(-i q_1 p_2)
    :param Nt: Fock-space truncation dimension
    :return: two-mode SUM gate
    """
    H = torch.kron(position(Nt), momentum(Nt))
    U = torch.matrix_exp(-1j * H)
    return U


# One ECD layer plus qubit rotation, acting on one qubit and one qumode.
# This is the elementary universal-control block used to build U_p and V_m.
def ECD_unitary(alpha1, alpha2, psi, theta, Nt):
    """
    Build one echoed conditional displacement layer followed by qubit mixing, the basic variational block.

    :formula: U_ECD = [[D^\dagger s e^{i(psi-pi/2)}, D^\dagger c], [D c, -D s e^{-i(psi-pi/2)}]]
    :formula: D = D(alpha1 + i alpha2), c = cos(theta/2), s = sin(theta/2)
    :param alpha1: real displacement control
    :param alpha2: imaginary displacement control
    :param psi: qubit rotation phase
    :param theta: qubit rotation angle
    :param Nt: Fock-space truncation dimension
    :return: one ECD layer acting on a qubit-mode state
    """
    D = complex_displacement_operator(alpha1, alpha2, Nt)
    ul = dagger(D) * torch.sin(theta / 2) * torch.exp(1j * (psi - torch.tensor(np.pi / 2)))
    ur = dagger(D) * torch.cos(theta / 2)
    ll = D * torch.cos(theta / 2)
    lr = - D * torch.sin(theta / 2) * torch.exp(-1j * (psi - torch.tensor(np.pi / 2)))
    ECD = torch.cat([torch.cat([ul, ur], 1), torch.cat([ll, lr], 1)], 0)
    return ECD


# Stack ECD layers for a single qubit-mode VQC.
def ECD_QM(alphas, betas, Nt, depth):
    """
    Stack ECD layers into a full qubit-mode variational circuit for preparation or measurement.

    :formula: U = prod_{l=0}^{depth-1} U_ECD(alpha_{2l}, alpha_{2l+1}, beta_{2l}, beta_{2l+1})
    :param alphas: displacement parameters for all ECD layers
    :param betas: qubit rotation parameters for all ECD layers
    :param Nt: Fock-space truncation dimension
    :param depth: number of ECD layers
    :return: stacked qubit-mode variational circuit
    """
    Uecd = torch.eye(2 * Nt, dtype=torch.complex128)

    for i in range(depth):
        alpha1 = alphas[2 * i]
        alpha2 = alphas[1 + 2 * i]
        psi = betas[2 * i]
        theta = betas[1 + 2 * i]
        Uecd = torch.mm(ECD_unitary(alpha1, alpha2, psi, theta, Nt), Uecd)
    # Uecd = torch.mm(ECD_unitary(torch.tensor(0), torch.tensor(0), betas[-1], betas[-2], Nt), Uecd)
    # Uecd = torch.kron(torch.eye(2), displacement_operator(alphas[-1], alphas[-2], Nt)) @ Uecd
    return Uecd


# Apply one ECD layer to one selected qumode inside a two-qumode state.
def ECD_unitary_QMM(alpha1, alpha2, psi, theta, Nt, target, state):
    ECD_QM = ECD_unitary(alpha1, alpha2, psi, theta, Nt)
    ECD_QM = ECD_QM.reshape(2, Nt, 2, Nt)
    state = state.reshape(2, Nt, Nt, 1)
    if target == 0:
        state_post = torch.einsum("iajb,jbcs->iacs", ECD_QM, state)
    elif target == 1:
        state_post = torch.einsum("iajb,jcbs->icas", ECD_QM, state)
    state_post = state_post.reshape(-1, 1)
    return state_post


# Apply one ECD layer to one selected qumode inside a three-qumode state.
def ECD_unitary_QMMM(alpha1, alpha2, psi, theta, Nt, target, state):
    ECD_QM = ECD_unitary(alpha1, alpha2, psi, theta, Nt)
    ECD_QM = ECD_QM.reshape(2, Nt, 2, Nt)
    state = state.reshape(2, Nt, Nt, Nt)
    if target == 0:
        state_post = torch.einsum("iajb,jbcd->iacd", ECD_QM, state)
    elif target == 1:
        state_post = torch.einsum("iajc,jbcd->ibad", ECD_QM, state)
    else:
        state_post = torch.einsum("iajd,jbcd->ibca", ECD_QM, state)
    state_post = state_post.reshape(-1, 1)
    return state_post


def p1p2_QMM(state, Nt):
    """
    :formula: p_1(n) = sum_m |psi_{n,m}|^2, p_2(m) = sum_n |psi_{n,m}|^2
    :param state: two-mode qubit-mode state
    :param Nt: Fock-space truncation dimension per mode
    :return: marginal photon-number distributions of modes 1 and 2
    """
    state = state.reshape(2, Nt, Nt)
    prob = torch.abs(state) ** 2
    plist = torch.sum(prob, dim=0)
    p1list = torch.sum(plist, dim=1)
    p2list = torch.sum(plist, dim=0)
    return p1list, p2list


def energy_n_QMM(state, Nt):
    """
    :formula: <n_1+n_2> = sum_n n p_1(n) + sum_m m p_2(m)
    :param state: two-mode qubit-mode state
    :param Nt: Fock-space truncation dimension per mode
    :return: total mean photon number
    """
    p1mode, p2mode = p1p2_QMM(state, Nt)
    n1 = torch.sum(torch.arange(0, Nt) * p1mode)
    n2 = torch.sum(torch.arange(0, Nt) * p2mode)
    n = n1 + n2
    return n


def p1p2p3_QMMM(state, Nt):
    """
    :formula: p_k(n) = sum over all other modes and qubit of |psi|^2
    :param state: three-mode qubit-mode state
    :param Nt: Fock-space truncation dimension per mode
    :return: marginal photon-number distributions of modes 1, 2, and 3
    """
    state = state.reshape(2, Nt, Nt, Nt)
    prob = torch.abs(state) ** 2
    plist = torch.sum(prob, dim=0)
    p1list = torch.sum(plist, dim=(1, 2))
    p2list = torch.sum(plist, dim=(0, 2))
    p3list = torch.sum(plist, dim=(0, 1))
    return p1list, p2list, p3list


def energy_n_QMMM(state, Nt):
    """
    :formula: <n_1+n_2+n_3> = sum_k sum_n n p_k(n)
    :param state: three-mode qubit-mode state
    :param Nt: Fock-space truncation dimension per mode
    :return: total mean photon number
    """
    p1in, p2in, p3in = p1p2p3_QMMM(state, Nt)
    n1 = torch.sum(torch.arange(0, Nt) * p1in)
    n2 = torch.sum(torch.arange(0, Nt) * p2in)
    n3 = torch.sum(torch.arange(0, Nt) * p3in)
    n = n1 + n2 + n3
    return n


def error_probability_displacement_twomode(data, parameters, depth, Nt):
    """

    :param data: data = [alpha_x,alpha_y,label]
    :param parameters:
    :param depth:
    :param Nt:
    :return:
    """
    dimension = 2 * Nt * Nt
    state = torch.zeros((dimension, 1), dtype=torch.complex128)
    state[0, 0] = 1  # initial state

    Displacement = torch.kron(torch.kron(
        torch.eye(2, dtype=torch.complex128),
        complex_displacement_operator(data[0], torch.tensor([0]), Nt=Nt)),
        complex_displacement_operator(data[1], torch.tensor([0]), Nt=Nt))

    alphas_t0_p = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in preparation
    alphas_t1_p = parameters[2 * depth:4 * depth]  # alphas for the  2nd mode in preparation
    alphas_t0_m = parameters[4 * depth:6 * depth]  # alphas for the  1st mode in measurement
    alphas_t1_m = parameters[6 * depth:8 * depth]  # alphas for the  2nd mode in measurement

    betas_t0_p = parameters[8 * depth:10 * depth]  # betas for the  1st mode in preparation
    betas_t1_p = parameters[10 * depth:12 * depth]  # betas for the  2nd mode in preparation
    betas_t0_m = parameters[12 * depth:14 * depth]  # betas for the  1st mode in measurement
    betas_t1_m = parameters[14 * depth:16 * depth]  # betas for the  2nd mode in measurement

    # training the input state
    # state = torch.mm(ECD1, state)
    # state = torch.mm(ECD2, state)
    for i in range(depth):
        state = ECD_unitary_QMM(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                                psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1],
                                Nt=Nt, target=0, state=state)
        state = ECD_unitary_QMM(alpha1=alphas_t1_p[2 * i], alpha2=alphas_t1_p[2 * i + 1],
                                psi=betas_t1_p[2 * i], theta=betas_t1_p[2 * i + 1],
                                Nt=Nt, target=1, state=state)

    # the energy of the input state
    state_in = state.clone()
    n_input = energy_n_QMM(state_in, Nt)

    # go through the displacement
    state = torch.mm(Displacement, state)

    # training the measurement
    for i in range(depth):
        state = ECD_unitary_QMM(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1],
                                Nt=Nt, target=0, state=state)
        state = ECD_unitary_QMM(alpha1=alphas_t1_m[2 * i], alpha2=alphas_t1_m[2 * i + 1],
                                psi=betas_t1_m[2 * i], theta=betas_t1_m[2 * i + 1],
                                Nt=Nt, target=1, state=state)
    state_out = state.clone()

    # error probability of the data
    state0 = state[0:int(dimension / 2)]
    state1 = state[int(dimension / 2):dimension]
    p0 = torch.real(dagger(state0) @ state0)
    p1 = torch.real(dagger(state1) @ state1)
    error = p0 * (data[2]) ** 2 + p1 * (data[2] - 1) ** 2
    return torch.real(error), n_input, state_in, state_out


def ECD_unitary_QM_Mulstate(alpha1, alpha2, psi, theta, n_data, Nt, state):
    """
    Apply the same ECD measurement layer to many data-dependent states stored as columns.

    :formula: Psi'_{i,a,s} = sum_{j,b} U_{i,a,j,b} Psi_{j,b,s}
    :param alpha1: real displacement control
    :param alpha2: imaginary displacement control
    :param psi: qubit rotation phase
    :param theta: qubit rotation angle
    :param n_data: number of data states batched in columns
    :param Nt: Fock-space truncation dimension
    :param state: stacked state matrix with shape (2*Nt, n_data)
    :return: ECD-evolved batched state matrix
    """
    dimension = 2 * Nt

    ECD_QM = ECD_unitary(alpha1, alpha2, psi, theta, Nt).reshape(2, Nt, 2, Nt)
    state = state.reshape(2, Nt, n_data)
    state_post = torch.einsum("iajb,jbs->ias", ECD_QM, state)
    state_post = state_post.reshape(dimension, n_data)
    return state_post


def total_error_displacement_onemode_mulstate(data, parameters, depth, Nt, entangle="UEMR", r=0):
    """
    Evaluate the main one-mode real-displacement classification objective for a full dataset.

    :formula: |psi_in> = U_p (I_qb kron S(r)) |0>_qb |0>
    :formula: |psi_i> = V_m (I_qb kron D(alpha_i)) |psi_in>
    :formula: error_i = p0_i y_i^2 + p1_i (y_i - 1)^2
    :formula: total error = sum_i error_i, with qubit-branch averaging for UEMR
    :formula: cost in scripts = total error + (<n> - n_constraint)^2
    :param entangle: EN: entangled; UEMR: unentangled measurement readout; UEMS: unentangled mixed state; UEP: unentangled projection
    :param r: the squeezing parameter
    :param data: data = [alpha_x, label]
    :param parameters: variational ECD parameters
    :param depth: number of ECD layers
    :param Nt: truncation dimension
    :return: error, input energy, input state
    """
    n_data = data.shape[0]
    dimension = 2 * Nt
    state = torch.zeros((dimension, 1), dtype=torch.complex128)
    state[0, 0] = 1
    S = torch.kron(paulio, squeezed_operator(r, torch.tensor(0), Nt))
    state = S @ state  # initial state

    alphas_t0_p = parameters[0 * depth:2 * depth]  # preparation displacement controls
    alphas_t0_m = parameters[2 * depth:4 * depth]  # measurement displacement controls

    betas_t0_p = parameters[4 * depth:6 * depth]  # preparation qubit rotations
    betas_t0_m = parameters[6 * depth:8 * depth]  # measurement qubit rotations

    # U_p: train the input probe state before the sensing channel.
    for i in range(depth):
        state = ECD_unitary(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                            psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1], Nt=Nt) @ state

    if entangle == "UEMR":
        # the energy of the input state
        n_in = energy_n_QM(state, Nt)
        state_in = state.clone()
        state0in = state[0:int(dimension / 2)]
        p0_in = torch.sum(torch.abs(state0in) ** 2)
        state1in = state[int(dimension / 2): dimension]
        p1_in = torch.sum(torch.abs(state1in) ** 2)
        errorlist = []

        for qubit in range(2):
            if qubit == 0:
                if p0_in == 0:
                    state = state0in / np.sqrt(1e-10)
                else:
                    state = state0in / torch.sqrt(p0_in)



            elif qubit == 1:
                if p1_in == 0:
                    state = state1in / np.sqrt(1e-10)
                else:
                    state = state1in / torch.sqrt(p1_in)

            state = torch.concatenate((state, torch.zeros((int(dimension / 2), 1))), dim=0)

            # Sensing channel D(alpha). Add displacement/noise-channel edits here.
            state_mul = torch.tensor([])
            for i in range(n_data):
                Displacement = torch.kron(
                    torch.eye(2, dtype=torch.complex128),
                    complex_displacement_operator(data[i, 0], torch.tensor([0]), Nt=Nt))
                state_mul = torch.concatenate((state_mul, Displacement @ state), 1)

            # V_m: train the measurement circuit before computational readout.
            for i in range(depth):
                state_mul = ECD_unitary_QM_Mulstate(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                                    psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], n_data=n_data,
                                                    Nt=Nt, state=state_mul)

            # Binary readout error for labels 0/1.
            error = 0
            for i in range(n_data):
                stateout = state_mul[:, i].reshape(-1, 1)
                state0out = stateout[0:int(dimension / 2)]
                state1out = stateout[int(dimension / 2):dimension]
                p0_out = torch.real(dagger(state0out) @ state0out)
                p1_out = torch.real(dagger(state1out) @ state1out)
                error = error + p0_out * (data[i, 1]) ** 2 + p1_out * (data[i, 1] - 1) ** 2
            errorlist.append(error)

        error = errorlist[0] * p0_in + errorlist[1] * p1_in
        return torch.abs(error), n_in, state_in


def total_hl_displacement_onemode_mulstate(data, parameters, depth, Nt, entangle="UEMR", r=0):
    """
    Compute the Helstrom lower bound for the prepared probe after class-conditioned displacements.

    :formula: rho_y = mean_{i: label_i=y} D(alpha_i) rho_in D(alpha_i)^\dagger
    :formula: P_Helstrom = (1 - ||rho_0 - rho_1||_1 / 2) / 2
    :param entangle: EN: entangled; UEMR: unentangled measurement readout; UEMS: unentangled mixed state; UEP: unentangled projection
    :param r: the squeezing parameter
    :param data: data = [alpha_x, label]
    :param parameters: variational ECD parameters for input-state preparation
    :param depth: number of ECD layers
    :param Nt: truncation dimension
    :return: Helstrom limit, input energy, input state
    """
    n_data = data.shape[0]
    data0 = data[data[:, 1] == 0]
    data1 = data[data[:, 1] == 1]
    dimension = 2 * Nt
    state = torch.zeros((dimension, 1), dtype=torch.complex128)
    state[0, 0] = 1
    S = torch.kron(paulio, squeezed_operator(r, torch.tensor(0), Nt))
    state = S @ state  # initial state

    alphas_t0_p = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in preparation
    betas_t0_p = parameters[2 * depth:4 * depth]  # betas for the  1st mode in preparation

    # training the input state
    for i in range(depth):
        state = ECD_unitary(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                            psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1], Nt=Nt) @ state

    if entangle == "UEMR":
        # the energy of the input state
        n_in = energy_n_QM(state, Nt)
        state_in = state.clone()

        # go through the displacement
        rho0 = torch.zeros((Nt, Nt), dtype=torch.complex128)
        rho1 = torch.zeros((Nt, Nt), dtype=torch.complex128)
        for i in range(data.shape[0]):
            Displacement = torch.kron(
                torch.eye(2, dtype=torch.complex128),
                complex_displacement_operator(data[i, 0], torch.tensor([0]), Nt=Nt))
            state0 = Displacement @ state
            if data[i, 1] == 0:
                rho0 = rho0 + state0[0:Nt] @ dagger(state0[0:Nt]) + state0[Nt:2 * Nt] @ dagger(state0[Nt:2 * Nt])
            else:
                rho1 = rho1 + state0[0:Nt] @ dagger(state0[0:Nt]) + state0[Nt:2 * Nt] @ dagger(state0[Nt:2 * Nt])
        rho0 = rho0 / data0.shape[0]
        rho1 = rho1 / data1.shape[0]

        hl = helstrom_limit_torch(rho0, rho1)
        return torch.real(hl), n_in, state_in


def total_error_displacement_onemode_mulstate_fixedinput(inputstate, data, parameters, depth, Nt, entangle="UEMR"):
    """
    Evaluate the measurement-stage error when the input probe state is supplied directly.

    :formula: |psi_i> = V_m (I_qb kron D(alpha_i)) |psi_in>
    :formula: error_i = p0_i y_i^2 + p1_i (y_i - 1)^2
    :param entangle:EN: entangled; UNM: untangled mixed; UNP: unentangle projection
    :param r: the squeezing parameter
    :param data: data = [alpha_x,alpha_y,label]
    :param parameters:
    :param depth:
    :param Nt:
    :return:
    """
    if torch.is_tensor(inputstate):
        state = inputstate.to(torch.complex128)
    else:
        state = torch.tensor(inputstate, dtype=torch.complex128)
    n_data = data.shape[0]
    dimension = 2 * Nt

    alphas_t0_m = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in measurement
    betas_t0_m = parameters[2 * depth:4 * depth]  # betas for the  1st mode in measurement

    if entangle == "UEMR":
        # the energy of the input state
        n_in = energy_n_QM(state, Nt)
        state_in = state.clone()
        state0in = state[0:int(dimension / 2)]
        p0_in = torch.sum(torch.abs(state0in) ** 2)
        state1in = state[int(dimension / 2): dimension]
        p1_in = torch.sum(torch.abs(state1in) ** 2)
        errorlist = []

        for qubit in range(2):
            if qubit == 0:
                if p0_in == 0:
                    state = state0in / np.sqrt(1e-10)
                else:
                    state = state0in / torch.sqrt(p0_in)
            elif qubit == 1:
                if p1_in == 0:
                    state = state1in / np.sqrt(1e-10)
                else:
                    state = state1in / torch.sqrt(p1_in)

            state = torch.concatenate((state, torch.zeros((int(dimension / 2), 1))), dim=0)

            # go through the displacement
            state_mul = torch.tensor([])
            for i in range(n_data):
                Displacement = torch.kron(
                    torch.eye(2, dtype=torch.complex128),
                    complex_displacement_operator(data[i, 0], torch.tensor([0]), Nt=Nt))
                state_mul = torch.concatenate((state_mul, Displacement @ state), 1)

            # training the measurement
            for i in range(depth):
                state_mul = ECD_unitary_QM_Mulstate(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                                    psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], n_data=n_data,
                                                    Nt=Nt, state=state_mul)

            # error probability of the data
            error = 0
            for i in range(n_data):
                stateout = state_mul[:, i].reshape(-1, 1)
                state0out = stateout[0:int(dimension / 2)]
                state1out = stateout[int(dimension / 2):dimension]
                p0_out = torch.real(dagger(state0out) @ state0out)
                p1_out = torch.real(dagger(state1out) @ state1out)
                error = error + p0_out * (data[i, 1]) ** 2 + p1_out * (data[i, 1] - 1) ** 2
            errorlist.append(error)

        error = errorlist[0] * p0_in + errorlist[1] * p1_in
        return torch.abs(error), n_in, state_in


def total_error_complex_displacement_onemode_mulstate(data, parameters, depth, Nt, entangle="UEMR", r=0):
    """
    Evaluate the one-mode complex-displacement objective for 2D phase-space datasets.

    :formula: alpha_i = alpha_x_i + i alpha_y_i
    :formula: |psi_i> = V_m (I_qb kron D(alpha_i)) U_p |0>_qb |0>
    :formula: balanced error = (mean_{y=0} p1_i + mean_{y=1} p0_i) / 2
    :param entangle: EN: entangled; UEMR: unentangled measurement readout; UEP: unentangled projection; EN-inverse: entangled inverse measurement
    :param r: the squeezing parameter
    :param data: data = [alpha_x, alpha_y, label]
    :param parameters: variational ECD parameters
    :param depth: number of ECD layers
    :param Nt: truncation dimension
    :return: error, input energy, input state
    """
    data0 = data[data[:, 2] == 0, :]
    data1 = data[data[:, 2] == 1, :]
    n_data = data.shape[0]
    n_data0 = data0.shape[0]
    n_data1 = data1.shape[0]
    dimension = 2 * Nt
    state = torch.zeros((dimension, 1), dtype=torch.complex128)
    state[0, 0] = 1
    S = torch.kron(paulio, squeezed_operator(r, torch.tensor(0), Nt))
    state = S @ state  # initial state

    if entangle == "UEMR":
        alphas_t0_p = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in preparation
        alphas_t0_m = parameters[2 * depth:4 * depth]  # alphas for the  1st mode in measurement
        betas_t0_p = parameters[4 * depth:6 * depth]  # betas for the  1st mode in preparation
        betas_t0_m = parameters[6 * depth:8 * depth]  # betas for the  1st mode in measurement

        # training the input state
        for i in range(depth):
            state = ECD_unitary(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                                psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1], Nt=Nt) @ state

        # the energy of the input state
        n_in = energy_n_QM(state, Nt)
        state_in = state.clone()
        state0in = state[0:int(dimension / 2)]
        p0_in = torch.sum(torch.abs(state0in) ** 2)
        state1in = state[int(dimension / 2): dimension]
        p1_in = torch.sum(torch.abs(state1in) ** 2)
        errorlist = []

        for qubit in range(2):
            if qubit == 0:
                if p0_in == 0:
                    state = state0in / np.sqrt(1e-10)
                else:
                    state = state0in / torch.sqrt(p0_in)



            elif qubit == 1:
                if p1_in == 0:
                    state = state1in / np.sqrt(1e-10)
                else:
                    state = state1in / torch.sqrt(p1_in)

            state = torch.concatenate((state, torch.zeros((int(dimension / 2), 1))), dim=0)

            # Sensing channel D(alpha_real + i alpha_imag).
            state_mul = torch.tensor([])
            for i in range(n_data):
                Displacement = torch.kron(
                    torch.eye(2, dtype=torch.complex128),
                    complex_displacement_operator(data[i, 0], data[i, 1], Nt=Nt))
                state_mul = torch.concatenate((state_mul, Displacement @ state), 1)

            # training the measurement
            for i in range(depth):
                state_mul = ECD_unitary_QM_Mulstate(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                                    psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], n_data=n_data,
                                                    Nt=Nt, state=state_mul)

            # error probability of the data
            error0list = []
            error1list = []
            error = 0
            error0 = 0
            error1 = 0
            for i in range(n_data):
                stateout = state_mul[:, i].reshape(-1, 1)
                # print(i, "stateoutenergy", energy_n_QM(stateout, Nt))
                state0out = stateout[0:int(dimension / 2)]
                state1out = stateout[int(dimension / 2):dimension]
                p0_out = torch.real(dagger(state0out) @ state0out)
                p1_out = torch.real(dagger(state1out) @ state1out)

                if data[i, 2] == 0:
                    error0 = error0 + p1_out
                else:
                    error1 = error1 + p0_out

                error = error + (p0_out * (data[i, 2]) ** 2 + p1_out * (data[i, 2] - 1) ** 2) / data.shape[0]

            # print(error, (error0/n_data0+error1/n_data1)/2,error-(error0/n_data0+error1/n_data1)/2)
            error = (error0 / n_data0 + error1 / n_data1) / 2

            errorlist.append(error)

        error = errorlist[0] * p0_in + errorlist[1] * p1_in
        return torch.abs(error), n_in, state_in
    elif entangle == "UEP":

        alphas_t0_p = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in preparation
        alphas_t0_m = parameters[2 * depth:4 * depth]  # alphas for the  1st mode in measurement
        betas_t0_p = parameters[4 * depth:6 * depth]  # betas for the  1st mode in preparation
        betas_t0_m = parameters[6 * depth:8 * depth]  # betas for the  1st mode in measurement

        # training the input state
        for i in range(depth):
            state = ECD_unitary(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                                psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1], Nt=Nt) @ state
        # the energy of the input state
        state0 = state[0:Nt]
        p0 = torch.sum(torch.abs(state0) ** 2)
        state = state0 / torch.sqrt(p0)
        state = torch.concatenate((state, torch.zeros((Nt, 1))), dim=0)

        # the energy of the input state
        n_in = energy_n_QM(state, Nt)
        state_in = state.clone()

        # go through the displacement
        state_mul = torch.tensor([])
        for i in range(n_data):
            Displacement = torch.kron(
                torch.eye(2, dtype=torch.complex128),
                complex_displacement_operator(data[i, 0], data[i, 1], Nt=Nt))
            state_mul = torch.concatenate((state_mul, Displacement @ state), 1)

        # training the measurement
        for i in range(depth):
            state_mul = ECD_unitary_QM_Mulstate(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                                psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], n_data=n_data,
                                                Nt=Nt, state=state_mul)
        # error probability of the data
        error0 = 0
        error1 = 0
        for i in range(n_data):
            stateout = state_mul[:, i].reshape(-1, 1)
            state0out = stateout[0:int(dimension / 2)]
            state1out = stateout[int(dimension / 2):dimension]
            p0_out = torch.real(dagger(state0out) @ state0out)
            p1_out = torch.real(dagger(state1out) @ state1out)

            if data[i, 2] == 0:
                error0 = error0 + p1_out
            else:
                error1 = error1 + p0_out

        error = (error0 / n_data0 + error1 / n_data1) / 2
        return torch.abs(error), n_in, state_in

    elif entangle == "EN-inverse":
        alphas_t0_p = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in preparation
        betas_t0_p = parameters[2 * depth:4 * depth]  # betas for the  1st mode in preparation

        # training the input state
        for i in range(depth):
            state = ECD_unitary(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                                psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1], Nt=Nt) @ state
        # the energy of the input state
        n_in = energy_n_QM(state, Nt)
        state_in = state.clone()

        # go through the displacement
        state_mul = torch.tensor([])
        for i in range(n_data):
            Displacement = torch.kron(
                torch.eye(2, dtype=torch.complex128),
                complex_displacement_operator(data[i, 0], data[i, 1], Nt=Nt))
            state_mul = torch.concatenate((state_mul, Displacement @ state), 1)

        # training the measurement
        for i in np.arange(depth - 1, -1, -1):
            state_mul = dagger(ECD_unitary(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                                           psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1],
                                           Nt=Nt)) @ state_mul

        error0 = 0
        error1 = 0
        for i in range(n_data):
            stateout = state_mul[:, i].reshape(-1, 1)
            # print(i, "stateoutenergy", energy_n_QM(stateout, Nt))
            state0out = stateout[0:int(dimension / 2)]
            state1out = stateout[int(dimension / 2):dimension]
            p0_out = torch.real(dagger(state0out) @ state0out)
            p1_out = torch.real(dagger(state1out) @ state1out)

            if data[i, 2] == 0:
                error0 = error0 + p1_out
            else:
                error1 = error1 + p0_out

        error = (error0 / n_data0 + error1 / n_data1) / 2
        return torch.abs(error), n_in, state_in

    else:
        raise ValueError("entangle is not defined")


def total_error_complex_displacement_onemode_mulstate_fixedinput(inputstate, data, parameters, depth, Nt):
    """

    :param entangle:EN: entangled; UNM: untangled mixed; UNP: unentangle projection
    :param r: the squeezing parameter
    :param data: data = [alpha_x,alpha_y,label]
    :param parameters:
    :param depth:
    :param Nt:
    :return:
    """
    data0 = data[data[:, 2] == 0, :]
    data1 = data[data[:, 2] == 1, :]
    n_data = data.shape[0]
    n_data0 = data0.shape[0]
    n_data1 = data1.shape[0]
    dimension = 2 * Nt

    alphas_t0_m = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in measurement
    betas_t0_m = parameters[2 * depth:4 * depth]  # betas for the  1st mode in measurement

    inputstate = torch.tensor(inputstate)
    state = torch.concatenate((inputstate, torch.zeros((int(dimension / 2), 1))), dim=0)
    state = state.to(torch.complex128)

    # go through the displacement
    state_mul = torch.tensor([])
    for i in range(n_data):
        Displacement = torch.kron(
            torch.eye(2, dtype=torch.complex128),
            complex_displacement_operator(data[i, 0], data[i, 1], Nt=Nt))
        state_mul = torch.concatenate((state_mul, Displacement @ state), 1)

    # training the measurement
    for i in range(depth):
        state_mul = ECD_unitary_QM_Mulstate(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                            psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], n_data=n_data,
                                            Nt=Nt, state=state_mul)

    # error probability of the data
    error0list = []
    error1list = []
    error = 0
    error0 = 0
    error1 = 0
    for i in range(n_data):
        stateout = state_mul[:, i].reshape(-1, 1)
        # print(i, "stateoutenergy", energy_n_QM(stateout, Nt))
        state0out = stateout[0:int(dimension / 2)]
        state1out = stateout[int(dimension / 2):dimension]
        p0_out = torch.real(dagger(state0out) @ state0out)
        p1_out = torch.real(dagger(state1out) @ state1out)

        if data[i, 2] == 0:
            error0 = error0 + p1_out
        else:
            error1 = error1 + p0_out

        error = error + (p0_out * (data[i, 2]) ** 2 + p1_out * (data[i, 2] - 1) ** 2) / data.shape[0]

    error = (error0 / n_data0 + error1 / n_data1) / 2

    return torch.abs(error), energy_n_M(inputstate, Nt), inputstate


def total_error_probability_displacement_onemode_mulstate_fixedinput(data, parameters, depth, Nt, entangle="UEMR", r=0):
    """

    :param entangle:EN: entangled; UNM: untangled mixed; UNP: unentangle projection
    :param r: the squeezing parameter
    :param data: data = [alpha_x,alpha_y,label]
    :param parameters:
    :param depth:
    :param Nt:
    :return:
    """
    n_data = data.shape[0]
    dimension = 2 * Nt
    state = torch.zeros((dimension, 1), dtype=torch.complex128)
    state[0, 0] = 1
    S = torch.kron(paulio, squeezed_operator(r, torch.tensor(0), Nt))
    state = S @ state  # initial state

    alphas_t0_m = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in measurement
    betas_t0_m = parameters[2 * depth:4 * depth]  # betas for the  1st mode in measurement

    if entangle == "UEMR":
        # the energy of the input state
        n_in = energy_n_QM(state, Nt)
        state_in = state.clone()
        state0in = state[0:int(dimension / 2)]
        p0_in = torch.sum(torch.abs(state0in) ** 2)
        state1in = state[int(dimension / 2): dimension]
        p1_in = torch.sum(torch.abs(state1in) ** 2)
        errorlist = []

        for qubit in range(2):
            if qubit == 0:
                if p0_in == 0:
                    state = state0in / np.sqrt(1e-10)
                else:
                    state = state0in / torch.sqrt(p0_in)



            elif qubit == 1:
                if p1_in == 0:
                    state = state1in / np.sqrt(1e-10)
                else:
                    state = state1in / torch.sqrt(p1_in)

            state = torch.concatenate((state, torch.zeros((int(dimension / 2), 1))), dim=0)

            # go through the displacement
            state_mul = torch.tensor([])
            for i in range(n_data):
                Displacement = torch.kron(
                    torch.eye(2, dtype=torch.complex128),
                    complex_displacement_operator(data[i, 0], torch.tensor([0]), Nt=Nt))
                state_mul = torch.concatenate((state_mul, Displacement @ state), 1)

            # training the measurement
            for i in range(depth):
                state_mul = ECD_unitary_QM_Mulstate(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                                    psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], n_data=n_data,
                                                    Nt=Nt, state=state_mul)

            # error probability of the data
            error = 0
            for i in range(n_data):
                stateout = state_mul[:, i].reshape(-1, 1)
                state0out = stateout[0:int(dimension / 2)]
                state1out = stateout[int(dimension / 2):dimension]
                p0_out = torch.real(dagger(state0out) @ state0out)
                p1_out = torch.real(dagger(state1out) @ state1out)
                error = error + p0_out * (data[i, 1]) ** 2 + p1_out * (data[i, 1] - 1) ** 2
            errorlist.append(error)

        error = errorlist[0] * p0_in + errorlist[1] * p1_in
        return torch.abs(error), n_in, state_in


def ECD_unitary_QMM_Mulstate(alpha1, alpha2, psi, theta, n_data, Nt, target, state):
    dimension = 2 * Nt * Nt

    ECD_QM = ECD_unitary(alpha1, alpha2, psi, theta, Nt).reshape(2, Nt, 2, Nt)
    state = state.reshape(2, Nt, Nt, n_data)
    if target == 0:
        state_post = torch.einsum("iajb,jbcs->iacs", ECD_QM, state)
    elif target == 1:
        state_post = torch.einsum("iajb,jcbs->icas", ECD_QM, state)
    state_post = state_post.reshape(dimension, n_data)
    return state_post


def total_error_displacement_twomode_mulstate(data, parameters, depth, Nt, entangle="UEMR", SECONDFIXEDZERO=False,
                                              BS=False, displace="2dreal"):
    """
    :param entangle: EN: entangled; UEMR: unentangled measurement readout
    :param SECONDFIXEDZERO: if True, fixes the second mode controls to zero
    :param BS: if True, applies beam splitter mixing between the two modes
    :param displace: displacement model, for example "2dreal"
    :param data: data = [alpha_x, alpha_y, label]
    :param parameters: variational ECD parameters
    :param depth: number of ECD layers
    :param Nt: truncation dimension
    :return: error, input energy, input state
    """
    data0 = data[data[:, 2] == 0, :]
    data1 = data[data[:, 2] == 1, :]
    n_data = data.shape[0]
    n_data0 = data0.shape[0]
    n_data1 = data1.shape[0]
    dimension = 2 * Nt * Nt
    state = torch.zeros((dimension, 1), dtype=torch.complex128)
    state[0, 0] = 1


    alphas_t0_p = parameters[0 * depth:2 * depth]  # mode-0 preparation displacement controls
    alphas_t1_p = parameters[2 * depth:4 * depth]  # mode-1 preparation displacement controls
    alphas_t0_m = parameters[4 * depth:6 * depth]  # mode-0 measurement displacement controls
    alphas_t1_m = parameters[6 * depth:8 * depth]  # mode-1 measurement displacement controls

    betas_t0_p = parameters[8 * depth:10 * depth]  # mode-0 preparation qubit rotations
    betas_t1_p = parameters[10 * depth:12 * depth]  # mode-1 preparation qubit rotations
    betas_t0_m = parameters[12 * depth:14 * depth]  # mode-0 measurement qubit rotations
    betas_t1_m = parameters[14 * depth:16 * depth]  # mode-1 measurement qubit rotations

    if SECONDFIXEDZERO:
        alphas_t1_p = torch.zeros(2 * depth)
        alphas_t1_m = torch.zeros(2 * depth)
        betas_t1_p = torch.zeros(2 * depth)
        betas_t1_m = torch.zeros(2 * depth)

    # training the input state
    for i in range(depth):
        state = ECD_unitary_QMM(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                                psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1],
                                Nt=Nt, target=0, state=state)
        state = ECD_unitary_QMM(alpha1=alphas_t1_p[2 * i], alpha2=alphas_t1_p[2 * i + 1],
                                psi=betas_t1_p[2 * i], theta=betas_t1_p[2 * i + 1],
                                Nt=Nt, target=1, state=state)

    # the energy of the input state
    n_in = energy_n_QMM(state, Nt)

    state_in = state.clone()
    state0in = state[0:Nt * Nt]
    state1in = state[Nt * Nt:2 * Nt * Nt]
    p0_in = torch.sum(torch.abs(state0in) ** 2)
    p1_in = torch.sum(torch.abs(state1in) ** 2)
    errorlist = []
    # print("pin", p0_in, p1_in)

    for qubit in range(2):
        if qubit == 0:
            state = state0in / torch.sqrt(p0_in)

        else:
            state = state1in / torch.sqrt(p1_in)
        state = torch.concatenate((state, torch.zeros((Nt * Nt, 1))), dim=0)

        # go through the displacement
        state_mul = torch.tensor([])
        for i in range(n_data):
            # print("data", data[i, :])
            if displace == "2dreal":
                Displacement = torch.kron(torch.kron(
                    torch.eye(2, dtype=torch.complex128),
                    complex_displacement_operator(data[i, 0], torch.tensor([0]), Nt=Nt)),
                    complex_displacement_operator(data[i, 1], torch.tensor([0]), Nt=Nt))
            elif displace == "1dcomplex":
                Displacement = torch.kron(torch.kron(
                    torch.eye(2, dtype=torch.complex128),
                    complex_displacement_operator(data[i, 0], data[i, 1], Nt=Nt)),
                    torch.eye(Nt))
            elif displace == "2dto1d":
                Displacement = torch.kron(torch.kron(
                    torch.eye(2, dtype=torch.complex128),
                    complex_displacement_operator(data[i, 0], data[i, 1], Nt=Nt)),
                    complex_displacement_operator(-data[i, 0], data[i, 1], Nt=Nt))

                """
                R = torch.kron(torch.eye(2), torch.kron(torch.eye(Nt), phase_rotation(np.pi / 2, Nt)))
                SUM = torch.kron(torch.eye(2), SUM_gate(Nt))
                Displacement = dagger(R) @ Displacement @ R
                Displacement = dagger(SUM) @ Displacement @ SUM
                """

            else:
                raise ValueError("displace not defined")

            state_mul = torch.concatenate((state_mul, Displacement @ state), 1)

            # print("displacement", qubit, q1q2_qtwomode(Displacement @ state, Nt))

        # go through he beam splitter
        if BS:
            Unitary_BS = torch.kron(torch.eye(2), unitary_beam_splitter(-np.pi / 4, Nt))
            state_mul = Unitary_BS @ state_mul
            # print("BS", qubit, q1q2_qtwomode(state_mul[:, 0], Nt))

        # training the measurement
        for i in range(depth):
            state_mul = ECD_unitary_QMM_Mulstate(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                                 psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], n_data=n_data,
                                                 Nt=Nt, target=0, state=state_mul)
            state_mul = ECD_unitary_QMM_Mulstate(alpha1=alphas_t1_m[2 * i], alpha2=alphas_t1_m[2 * i + 1],
                                                 psi=betas_t1_m[2 * i], theta=betas_t1_m[2 * i + 1], n_data=n_data,
                                                 Nt=Nt, target=1, state=state_mul)

        # error probability of the data
        error = 0
        error0 = 0
        error1 = 0
        for i in range(n_data):
            stateout = state_mul[:, i].reshape(-1, 1)
            state0out = stateout[0:int(dimension / 2)]
            state1out = stateout[int(dimension / 2):dimension]
            p0_out = torch.real(dagger(state0out) @ state0out)
            p1_out = torch.real(dagger(state1out) @ state1out)
            # error = error + p0_out * (data[i, 2]) ** 2 + p1_out * (data[i, 2] - 1) ** 2
            if data[i, 2] == 0:
                error0 = error0 + p1_out
            else:
                error1 = error1 + p0_out
        error = (error0 / n_data0 + error1 / n_data1) / 2

        errorlist.append(error)

    error = errorlist[0] * p0_in + errorlist[1] * p1_in
    return torch.abs(error), n_in, state_in


def total_error_displacement_twomode_mulstate_reductiontoonemode(data, parameters, depth, Nt, entangle="UEMR",
                                                                 SECONDFIXEDZERO=False,
                                                                 BS=False, displace="2dreal"):
    """

    :param BS:
    :param entangle:EN: entangled; UNM: untangled mixed; UNP: unentangle projection
    :param r: the squeezing parameter
    :param data: data = [alpha_x,alpha_y,label]
    :param parameters:
    :param depth:
    :param Nt:
    :return:
    """
    data0 = data[data[:, 2] == 0, :]
    data1 = data[data[:, 2] == 1, :]
    n_data = data.shape[0]
    n_data0 = data0.shape[0]
    n_data1 = data1.shape[0]
    dimension = 2 * Nt * Nt
    state = torch.zeros((dimension, 1), dtype=torch.complex128)
    state[0, 0] = 1
    state = torch.kron(torch.kron(
        torch.eye(2, dtype=torch.complex128),
        complex_displacement_operator(0.5 / np.sqrt(2), torch.tensor([0]), Nt=Nt)),
        complex_displacement_operator(0.5 / np.sqrt(2), torch.tensor([0]), Nt=Nt)) @ state

    alphas_t0_p = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in preparation
    alphas_t1_p = parameters[2 * depth:4 * depth]  # alphas for the  2nd mode in preparation
    alphas_t0_m = parameters[4 * depth:6 * depth]  # alphas for the  1st mode in measurement
    alphas_t1_m = parameters[6 * depth:8 * depth]  # alphas for the  2nd mode in measurement

    betas_t0_p = parameters[8 * depth:10 * depth]  # betas for the  1st mode in preparation
    betas_t1_p = parameters[10 * depth:12 * depth]  # betas for the  2nd mode in preparation
    betas_t0_m = parameters[12 * depth:14 * depth]  # betas for the  1st mode in measurement
    betas_t1_m = parameters[14 * depth:16 * depth]  # betas for the  2nd mode in measurement

    if SECONDFIXEDZERO:
        alphas_t1_p = torch.zeros(2 * depth)
        alphas_t1_m = torch.zeros(2 * depth)
        betas_t1_p = torch.zeros(2 * depth)
        betas_t1_m = torch.zeros(2 * depth)

    # training the input state
    for i in range(depth):
        state = ECD_unitary_QMM(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                                psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1],
                                Nt=Nt, target=0, state=state)
        state = ECD_unitary_QMM(alpha1=alphas_t1_p[2 * i], alpha2=alphas_t1_p[2 * i + 1],
                                psi=betas_t1_p[2 * i], theta=betas_t1_p[2 * i + 1],
                                Nt=Nt, target=1, state=state)

    if entangle == "UEMR":
        # the energy of the input state
        n_in = energy_n_QMM(state, Nt)
        state_in = state.clone()
        state0in = state[0:Nt * Nt]
        state1in = state[Nt * Nt:2 * Nt * Nt]
        p0_in = torch.sum(torch.abs(state0in) ** 2)
        p1_in = torch.sum(torch.abs(state1in) ** 2)
        errorlist = []
        # print("pin", p0_in, p1_in)

        for qubit in range(2):
            if qubit == 0:
                state = state0in / torch.sqrt(p0_in)

            else:
                state = state1in / torch.sqrt(p1_in)
            state = torch.concatenate((state, torch.zeros((Nt * Nt, 1))), dim=0)

            # go through the displacement
            state_mul = torch.tensor([])
            for i in range(n_data):
                # print("data", data[i, :])
                if displace == "2dreal":
                    Displacement = torch.kron(torch.kron(
                        torch.eye(2, dtype=torch.complex128),
                        complex_displacement_operator(data[i, 0], torch.tensor([0]), Nt=Nt)),
                        complex_displacement_operator(data[i, 1], torch.tensor([0]), Nt=Nt))
                elif displace == "1dcomplex":
                    Displacement = torch.kron(torch.kron(
                        torch.eye(2, dtype=torch.complex128),
                        complex_displacement_operator(data[i, 0], data[i, 1], Nt=Nt)),
                        torch.eye(Nt))
                else:
                    raise ValueError("displace not defined")

                state_mul = torch.concatenate((state_mul, Displacement @ state), 1)

                # print("displacement", qubit, q1q2_qtwomode(Displacement @ state, Nt))

            # go through he beam splitter
            if BS:
                Unitary_BS = torch.kron(torch.eye(2), unitary_beam_splitter(-np.pi / 4, Nt))
                state_mul = Unitary_BS @ state_mul
                # print("BS", qubit, q1q2_qtwomode(state_mul[:, 0], Nt))

            # training the measurement
            for i in range(depth):
                state_mul = ECD_unitary_QMM_Mulstate(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                                     psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], n_data=n_data,
                                                     Nt=Nt, target=0, state=state_mul)
                state_mul = ECD_unitary_QMM_Mulstate(alpha1=alphas_t1_m[2 * i], alpha2=alphas_t1_m[2 * i + 1],
                                                     psi=betas_t1_m[2 * i], theta=betas_t1_m[2 * i + 1], n_data=n_data,
                                                     Nt=Nt, target=1, state=state_mul)

            # error probability of the data
            error = 0
            error0 = 0
            error1 = 0
            for i in range(n_data):
                stateout = state_mul[:, i].reshape(-1, 1)
                state0out = stateout[0:int(dimension / 2)]
                state1out = stateout[int(dimension / 2):dimension]
                p0_out = torch.real(dagger(state0out) @ state0out)
                p1_out = torch.real(dagger(state1out) @ state1out)
                # error = error + p0_out * (data[i, 2]) ** 2 + p1_out * (data[i, 2] - 1) ** 2
                if data[i, 2] == 0:
                    error0 = error0 + p1_out
                else:
                    error1 = error1 + p0_out
            error = (error0 / n_data0 + error1 / n_data1) / 2

            errorlist.append(error)

        error = errorlist[0] * p0_in + errorlist[1] * p1_in
        return torch.abs(error), n_in, state_in


def total_error_displacement_twomode_mulstate_diffdepth(data, parameters, depth1, depth2, Nt, entangle="UEMR",
                                                        SECONDFIXEDZERO=False,
                                                        BS=False, displace="2dreal"):
    """

    :param BS:
    :param entangle:EN: entangled; UNM: untangled mixed; UNP: unentangle projection
    :param r: the squeezing parameter
    :param data: data = [alpha_x,alpha_y,label]
    :param parameters:
    :param depth:
    :param Nt:
    :return:
    """
    data0 = data[data[:, 2] == 0, :]
    data1 = data[data[:, 2] == 1, :]
    n_data = data.shape[0]
    n_data0 = data0.shape[0]
    n_data1 = data1.shape[0]
    dimension = 2 * Nt * Nt
    state = torch.zeros((dimension, 1), dtype=torch.complex128)
    state[0, 0] = 1
    state = torch.kron(torch.kron(
        torch.eye(2, dtype=torch.complex128),
        complex_displacement_operator(0.5 / np.sqrt(2), torch.tensor([0]), Nt=Nt)),
        complex_displacement_operator(0.5 / np.sqrt(2), torch.tensor([0]), Nt=Nt)) @ state

    alphas_t0_p = parameters[0 * depth1:2 * depth1]  # alphas for the  1st mode in preparation
    alphas_t1_p = parameters[2 * depth1:4 * depth1]  # alphas for the  2nd mode in preparation
    alphas_t0_m = parameters[4 * depth1:4 * depth1 + 2 * depth2]  # alphas for the  1st mode in measurement
    alphas_t1_m = parameters[
                  4 * depth1 + 2 * depth2: 4 * depth1 + 4 * depth2]  # alphas for the  2nd mode in measurement

    d = 4 * depth1 + 4 * depth2
    betas_t0_p = parameters[d:d + 2 * depth1]  # betas for the  1st mode in preparation
    betas_t1_p = parameters[d + 2 * depth1:d + 4 * depth1]  # betas for the  2nd mode in preparation
    betas_t0_m = parameters[d + 4 * depth1:d + 4 * depth1 + 2 * depth2]  # betas for the  1st mode in measurement
    betas_t1_m = parameters[
                 d + 4 * depth1 + 2 * depth2:d + 4 * depth1 + 4 * depth2]  # betas for the  2nd mode in measurement

    # training the input state
    for i in range(depth1):
        state = ECD_unitary_QMM(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                                psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1],
                                Nt=Nt, target=0, state=state)
        state = ECD_unitary_QMM(alpha1=alphas_t1_p[2 * i], alpha2=alphas_t1_p[2 * i + 1],
                                psi=betas_t1_p[2 * i], theta=betas_t1_p[2 * i + 1],
                                Nt=Nt, target=1, state=state)

    if entangle == "UEMR":
        # the energy of the input state
        n_in = energy_n_QMM(state, Nt)
        state_in = state.clone()
        state0in = state[0:Nt * Nt]
        state1in = state[Nt * Nt:2 * Nt * Nt]
        p0_in = torch.sum(torch.abs(state0in) ** 2)
        p1_in = torch.sum(torch.abs(state1in) ** 2)
        errorlist = []
        # print("pin", p0_in, p1_in)

        for qubit in range(2):
            if qubit == 0:
                state = state0in / torch.sqrt(p0_in)

            else:
                state = state1in / torch.sqrt(p1_in)
            state = torch.concatenate((state, torch.zeros((Nt * Nt, 1))), dim=0)

            # go through the displacement
            state_mul = torch.tensor([])
            for i in range(n_data):
                # print("data", data[i, :])
                if displace == "2dreal":
                    Displacement = torch.kron(torch.kron(
                        torch.eye(2, dtype=torch.complex128),
                        complex_displacement_operator(data[i, 0], torch.tensor([0]), Nt=Nt)),
                        complex_displacement_operator(data[i, 1], torch.tensor([0]), Nt=Nt))
                elif displace == "1dcomplex":
                    Displacement = torch.kron(torch.kron(
                        torch.eye(2, dtype=torch.complex128),
                        complex_displacement_operator(data[i, 0], data[i, 1], Nt=Nt)),
                        torch.eye(Nt))
                else:
                    raise ValueError("displace not defined")

                state_mul = torch.concatenate((state_mul, Displacement @ state), 1)

                # print("displacement", qubit, q1q2_qtwomode(Displacement @ state, Nt))

            # go through he beam splitter
            if BS:
                Unitary_BS = torch.kron(torch.eye(2), unitary_beam_splitter(-np.pi / 4, Nt))
                state_mul = Unitary_BS @ state_mul
                # print("BS", qubit, q1q2_qtwomode(state_mul[:, 0], Nt))

            # training the measurement
            for i in range(depth2):
                state_mul = ECD_unitary_QMM_Mulstate(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                                     psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], n_data=n_data,
                                                     Nt=Nt, target=0, state=state_mul)
                state_mul = ECD_unitary_QMM_Mulstate(alpha1=alphas_t1_m[2 * i], alpha2=alphas_t1_m[2 * i + 1],
                                                     psi=betas_t1_m[2 * i], theta=betas_t1_m[2 * i + 1], n_data=n_data,
                                                     Nt=Nt, target=1, state=state_mul)

            # error probability of the data
            error = 0
            error0 = 0
            error1 = 0
            for i in range(n_data):
                stateout = state_mul[:, i].reshape(-1, 1)
                state0out = stateout[0:int(dimension / 2)]
                state1out = stateout[int(dimension / 2):dimension]
                p0_out = torch.real(dagger(state0out) @ state0out)
                p1_out = torch.real(dagger(state1out) @ state1out)
                # error = error + p0_out * (data[i, 2]) ** 2 + p1_out * (data[i, 2] - 1) ** 2
                if data[i, 2] == 0:
                    error0 = error0 + p1_out
                else:
                    error1 = error1 + p0_out
            error = (error0 / n_data0 + error1 / n_data1) / 2

            errorlist.append(error)

        error = errorlist[0] * p0_in + errorlist[1] * p1_in
        return torch.abs(error), n_in, state_in


def total_error_displacement_twomode_mulstate_UE(data, parameters, depth, Nt, entangle="UEMR-UE"):
    """

    :param entangle:EN: entangled; UNM: untangled mixed; UNP: unentangle projection
    :param r: the squeezing parameter
    :param data: data = [alpha_x,alpha_y,label]
    :param parameters:
    :param depth:
    :param Nt:
    :return:
    """
    n_data = data.shape[0]
    dimension = 2 * Nt * Nt
    state_qmode1 = torch.zeros((2 * Nt, 1), dtype=torch.complex128)
    state_qmode2 = torch.zeros((2 * Nt, 1), dtype=torch.complex128)
    state_qmode1[0, 0] = 1
    state_qmode2[0, 0] = 1

    alphas_t0_p = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in preparation
    alphas_t1_p = parameters[2 * depth:4 * depth]  # alphas for the  2nd mode in preparation
    alphas_t0_m = parameters[4 * depth:6 * depth]  # alphas for the  1st mode in measurement
    alphas_t1_m = parameters[6 * depth:8 * depth]  # alphas for the  2nd mode in measurement

    betas_t0_p = parameters[8 * depth:10 * depth]  # betas for the  1st mode in preparation
    betas_t1_p = parameters[10 * depth:12 * depth]  # betas for the  2nd mode in preparation
    betas_t0_m = parameters[12 * depth:14 * depth]  # betas for the  1st mode in measurement
    betas_t1_m = parameters[14 * depth:16 * depth]  # betas for the  2nd mode in measurement

    # training the input state
    for i in range(depth):
        state_qmode1 = ECD_unitary(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                                   psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1],
                                   Nt=Nt) @ state_qmode1
        state_qmode2 = ECD_unitary(alpha1=alphas_t1_p[2 * i], alpha2=alphas_t1_p[2 * i + 1],
                                   psi=betas_t1_p[2 * i], theta=betas_t1_p[2 * i + 1],
                                   Nt=Nt) @ state_qmode2

    if entangle == "UEMR-UE":
        # the energy of the input state
        n_in = energy_n_QM(state_qmode1, Nt) + energy_n_QM(state_qmode2, Nt)
        state_in = torch.concatenate((state_qmode1, state_qmode2), dim=0)
        state0_mode1 = state_qmode1[0:Nt]
        state1_mode1 = state_qmode1[Nt:2 * Nt]
        p0_in_mode1 = torch.sum(torch.abs(state0_mode1) ** 2)
        p1_in_mode1 = torch.sum(torch.abs(state1_mode1) ** 2)

        state0_mode2 = state_qmode2[0:Nt]
        state1_mode2 = state_qmode2[Nt:2 * Nt]
        p0_in_mode2 = torch.sum(torch.abs(state0_mode2) ** 2)
        p1_in_mode2 = torch.sum(torch.abs(state1_mode2) ** 2)

        statein_mode1 = [state0_mode1, state1_mode1]
        statein_mode2 = [state0_mode2, state1_mode2]
        p_in_mode1 = [p0_in_mode1, p1_in_mode1]
        p_in_mode2 = [p0_in_mode2, p1_in_mode2]
        pinlist = [p_in_mode1[0] * p_in_mode2[0], p_in_mode1[0] * p_in_mode2[1],
                   p_in_mode1[1] * p_in_mode2[0], p_in_mode1[1] * p_in_mode2[1]]

        errorlist = []

        for qubits in [[0, 0], ]:  # [0, 1], [1, 0], [1, 1]
            state_mode1 = statein_mode1[qubits[0]] / torch.sqrt(p_in_mode1[qubits[0]])
            state_mode2 = statein_mode2[qubits[1]] / torch.sqrt(p_in_mode2[qubits[1]])
            # print("norm1", (dagger(state_mode1) @ state_mode1).detach().item())
            # print("norm2", (dagger(state_mode2) @ state_mode2).detach().item())

            # go through the displacement
            state_mul = torch.tensor([])
            for i in range(n_data):
                D1 = complex_displacement_operator(data[i, 0], torch.tensor([0]), Nt=Nt)
                D2 = complex_displacement_operator(data[i, 1], torch.tensor([0]), Nt=Nt)
                state_mode1_new = D1 @ state_mode1
                state_mode2_new = D2 @ state_mode2
                # print("norm2", (dagger(state_mode2_new) @ state_mode2).detach().item())

                state_mul = torch.concatenate((state_mul,
                                               torch.kron(torch.kron(torch.tensor([[0], [1]]), state_mode1_new),
                                                          state_mode2_new)), 1)

            # training the measurement
            for i in range(depth):
                state_mul = ECD_unitary_QMM_Mulstate(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                                     psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], n_data=n_data,
                                                     Nt=Nt, target=0, state=state_mul)
                state_mul = ECD_unitary_QMM_Mulstate(alpha1=alphas_t1_m[2 * i], alpha2=alphas_t1_m[2 * i + 1],
                                                     psi=betas_t1_m[2 * i], theta=betas_t1_m[2 * i + 1], n_data=n_data,
                                                     Nt=Nt, target=1, state=state_mul)

            # error probability of the data
            error = 0
            for i in range(n_data):
                stateout = state_mul[:, i].reshape(-1, 1)
                state0out = stateout[0:Nt * Nt]
                state1out = stateout[Nt * Nt:2 * Nt * Nt]
                p0_out = torch.real(dagger(state0out) @ state0out)
                p1_out = torch.real(dagger(state1out) @ state1out)
                error = error + p0_out * (data[i, 2]) ** 2 + p1_out * (data[i, 2] - 1) ** 2
            errorlist.append(error)

        error_total = torch.tensor(errorlist).reshape(1, -1)  # * torch.tensor(p_in_mode1).reshape(1, -1)
        error_total = torch.sum(error_total)
        return torch.abs(error_total), n_in, state_in


def total_error_displacement_twomode_mulstate_SE(data, parameters, depth, Nt, entangle="UEMR-SE"):  # simple entangled
    """

    :param entangle:EN: entangled; UNM: untangled mixed; UNP: unentangle projection
    :param r: the squeezing parameter
    :param data: data = [alpha_x,alpha_y,label]
    :param parameters:
    :param depth:
    :param Nt:
    :return:
    """
    n_data = data.shape[0]
    dimension = 2 * Nt * Nt
    state_qubit = torch.zeros((2, 1), dtype=torch.complex128)
    state_mode1 = torch.zeros((Nt, 1), dtype=torch.complex128)
    state_mode2 = torch.zeros((Nt, 1), dtype=torch.complex128)
    state_qubit[0, 0] = 1
    state_mode1[0, 0] = 1
    state_mode2[0, 0] = 1

    alphas_t0_p = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in preparation
    alphas_t0_m = parameters[2 * depth:4 * depth]  # alphas for the  1st mode in measurement
    betas_t0_p = parameters[4 * depth:6 * depth]  # betas for the  1st mode in preparation
    betas_t0_m = parameters[6 * depth:8 * depth]  # betas for the  1st mode in measurement

    theta1 = parameters[8 * depth]  # angle of the  first beam spliter
    theta2 = parameters[8 * depth + 1]  # angle of the  second beam spliter

    state_qmode1 = torch.kron(state_qubit, state_mode1)
    # training the input state
    for i in range(depth):
        state_qmode1 = ECD_unitary(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                                   psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1],
                                   Nt=Nt) @ state_qmode1

    if entangle == "UEMR-SE":
        # the energy of the input state
        n_in = energy_n_QM(state_qmode1, Nt)
        state_in = state_qmode1
        state0_mode1 = state_qmode1[0:Nt]
        p0_in_mode1 = torch.sum(torch.abs(state0_mode1) ** 2)
        state1_mode1 = state_qmode1[Nt:2 * Nt]
        p1_in_mode1 = torch.sum(torch.abs(state1_mode1) ** 2)
        pin_mode1 = [p0_in_mode1, p1_in_mode1]
        statein_mode1 = [state0_mode1, state1_mode1]

        errorlist = []

        for qubit in [0, 1]:
            if pin_mode1[qubit] < 1e-10:
                state_mode1 = statein_mode1[qubit] * 0
            else:
                state_mode1 = statein_mode1[qubit] / torch.sqrt(pin_mode1[qubit])

            # go through the first beam spliter
            state_modes = torch.kron(state_mode1, state_mode2)
            state_modes = unitary_beam_splitter(theta1, Nt) @ state_modes

            # go through the displacement
            state_mul = torch.tensor([])
            for i in range(n_data):
                D1 = complex_displacement_operator(data[i, 0], torch.tensor([0]), Nt=Nt)
                D2 = complex_displacement_operator(data[i, 1], torch.tensor([0]), Nt=Nt)
                state_modes_new = torch.kron(D1, D2) @ state_modes
                state_qmodes = torch.kron(state_qubit, state_modes_new)

                state_mul = torch.concatenate((state_mul, state_qmodes), 1)

            # go through the second beam spliter
            state_mul = torch.kron(paulio, unitary_beam_splitter(theta2, Nt)) @ state_mul

            # training the measurement
            for i in range(depth):
                state_mul = ECD_unitary_QMM_Mulstate(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                                     psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], n_data=n_data,
                                                     Nt=Nt, target=0, state=state_mul)

            # error probability of the data
            error = 0
            for i in range(n_data):
                stateout = state_mul[:, i].reshape(-1, 1)
                state0out = stateout[0:int(dimension / 2)]
                state1out = stateout[int(dimension / 2):dimension]
                p0_out = torch.real(dagger(state0out) @ state0out)
                p1_out = torch.real(dagger(state1out) @ state1out)
                # print(i, p0_out, p1_out)
                error = error + p0_out * (data[i, 2]) ** 2 + p1_out * (data[i, 2] - 1) ** 2
            # print(errors)
            errorlist.append(error)

        error = errorlist[0] * p0_in_mode1 + errorlist[1] * p1_in_mode1
        return torch.abs(error), n_in, state_in


def total_error_displacement_twomode(data, parameters, depth, Nt):
    n_data = data.shape[0]
    outputenergylist = []
    error = 0

    for i in range(n_data):
        result = error_probability_displacement_twomode(data=data[i, :], parameters=parameters, depth=depth, Nt=Nt)
        error = error + result[0]
        outputstate = result[3]
        outputenergylist.append(energy_n_QMM(outputstate, Nt))
    outputenergylist = torch.tensor(outputenergylist)
    return error, result[1], result[2], outputenergylist


def error_probability_displacement_threemode(data, parameters, depth, Nt, entangle, datatype="2Dreal"):
    """

    :param data: data = [alpha_x,alpha_y,label]
    :param parameters:
    :param depth:
    :param Nt:
    :return:
    """

    data0 = data[data[:, 2] == 0, :]
    data1 = data[data[:, 2] == 1, :]
    n_data = data.shape[0]
    n_data0 = data0.shape[0]
    n_data1 = data1.shape[0]
    dimension = 2 * Nt * Nt * Nt
    state = torch.zeros((dimension, 1), dtype=torch.complex128)
    state[0, 0] = 1  # initial state

    alphas_t0_p = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in preparation
    alphas_t1_p = parameters[2 * depth:4 * depth]  # alphas for the  2nd mode in preparation
    alphas_t2_p = parameters[4 * depth:6 * depth]  # alphas for the  3rd mode in preparation
    alphas_t0_m = parameters[6 * depth:8 * depth]  # alphas for the  1st mode in measurement
    alphas_t1_m = parameters[8 * depth:10 * depth]  # alphas for the  2nd mode in measurement
    alphas_t2_m = parameters[10 * depth:12 * depth]  # alphas for the  3rd mode in measurement

    betas_t0_p = parameters[12 * depth:14 * depth]  # betas for the  1st mode in preparation
    betas_t1_p = parameters[14 * depth:16 * depth]  # betas for the  2nd mode in preparation
    betas_t2_p = parameters[16 * depth:18 * depth]  # betas for the  3rd mode in preparation
    betas_t0_m = parameters[18 * depth:20 * depth]  # betas for the  1st mode in measurement
    betas_t1_m = parameters[20 * depth:22 * depth]  # betas for the  2nd mode in measurement
    betas_t2_m = parameters[22 * depth:24 * depth]  # betas for the  3rd mode in measurement

    # training the input state

    for i in range(depth):
        state = ECD_unitary_QMMM(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                                 psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1],
                                 Nt=Nt, target=0, state=state)
        state = ECD_unitary_QMMM(alpha1=alphas_t1_p[2 * i], alpha2=alphas_t1_p[2 * i + 1],
                                 psi=betas_t1_p[2 * i], theta=betas_t1_p[2 * i + 1],
                                 Nt=Nt, target=1, state=state)
        state = ECD_unitary_QMMM(alpha1=alphas_t2_p[2 * i], alpha2=alphas_t2_p[2 * i + 1],
                                 psi=betas_t2_p[2 * i], theta=betas_t2_p[2 * i + 1],
                                 Nt=Nt, target=2, state=state)

    if entangle == "UEMR":
        # the energy of the input state
        state_in = state.clone()
        n_in = energy_n_QMMM(state_in, Nt)
        state0in = state[0:np.power(Nt, 3)]
        state1in = state[np.power(Nt, 3):2 * np.power(Nt, 3)]
        p0_in = torch.sum(torch.abs(state0in) ** 2)
        p1_in = torch.sum(torch.abs(state1in) ** 2)
        errorlist = []
        for qubit in range(2):
            if qubit == 0:
                state = state0in / torch.sqrt(p0_in)

            else:
                state = state1in / torch.sqrt(p1_in)
            state = torch.concatenate((state, torch.zeros((Nt * Nt * Nt, 1))), dim=0)

            # go through the displacement
            state_mul = torch.tensor([])
            for i in range(n_data):
                if datatype == "2Dreal":
                    Displacement = torch.kron(torch.kron(torch.kron(
                        torch.eye(2, dtype=torch.complex128),
                        complex_displacement_operator(data[i, 0], torch.tensor([0]), Nt=Nt)),
                        complex_displacement_operator(data[i, 1], torch.tensor([0]), Nt=Nt)),
                        torch.eye(Nt, dtype=torch.complex128))
                else:
                    raise ValueError("Data type not defined")
                state_mul = torch.concatenate((state_mul, Displacement @ state), 1)

            # training the measurement
            for i in range(depth):
                state_mul = ECD_unitary_QMMM(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                             psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1],
                                             Nt=Nt, target=0, state=state_mul)
                state_mul = ECD_unitary_QMMM(alpha1=alphas_t1_m[2 * i], alpha2=alphas_t1_m[2 * i + 1],
                                             psi=betas_t1_m[2 * i], theta=betas_t1_m[2 * i + 1],
                                             Nt=Nt, target=1, state=state_mul)
                state_mul = ECD_unitary_QMMM(alpha1=alphas_t2_m[2 * i], alpha2=alphas_t2_m[2 * i + 1],
                                             psi=betas_t2_m[2 * i], theta=betas_t2_m[2 * i + 1],
                                             Nt=Nt, target=2, state=state_mul)
            state_out = state.clone()
            error0 = 0
            error1 = 0
            for i in range(n_data):
                stateout = state_mul[:, i].reshape(-1, 1)
                state0out = stateout[0:int(dimension / 2)]
                state1out = stateout[int(dimension / 2):dimension]
                p0_out = torch.real(dagger(state0out) @ state0out)
                p1_out = torch.real(dagger(state1out) @ state1out)
                if data[i, 2] == 0:
                    error0 = error0 + p1_out
                else:
                    error1 = error1 + p0_out
            error = (error0 / n_data0 + error1 / n_data1) / 2

            errorlist.append(error)
        error = errorlist[0] * p0_in + errorlist[1] * p1_in
        return torch.abs(error), n_in, state_in


def beam_splitter_matrix(theta, phi1, phi2, phi3=torch.tensor([0])):
    theta = theta.reshape(1, 1)
    phi1 = phi1.reshape(1, 1)
    phi2 = phi2.reshape(1, 1)
    r1 = torch.cat(
        (torch.cos(theta) * torch.cos(phi1), -torch.cos(theta) * torch.sin(phi1), torch.cos(phi2) * torch.sin(theta),
         -torch.sin(theta) * torch.sin(phi2)), 1)
    r2 = torch.cat(
        (torch.cos(theta) * torch.sin(phi1), torch.cos(theta) * torch.cos(phi1), torch.sin(theta) * torch.sin(phi2),
         torch.cos(phi2) * torch.sin(theta)), 1)
    r3 = torch.cat((-torch.cos(phi1 + phi3) * torch.sin(theta), torch.sin(theta) * torch.sin(phi1 + phi3),
                    torch.cos(theta) * torch.cos(phi2 + phi3), -torch.cos(theta) * torch.sin(phi2 + phi3)), 1)
    r4 = torch.cat((-torch.sin(theta) * torch.sin(phi1 + phi3), -torch.cos(phi1 + phi3) * torch.sin(theta),
                    torch.cos(theta) * torch.sin(phi2 + phi3), torch.cos(theta) * torch.cos(phi2 + phi3)), 1)
    matrix = torch.cat((r1, r2, r3, r4), 0)

    """  
    theta = theta.reshape(1, 1)
    phi1 = phi1.reshape(1, 1)
    phi2 = phi2.reshape(1, 1)
    r1 = torch.cat((torch.cos(theta) * torch.cos(phi1), -torch.cos(theta) * torch.sin(phi1),
                    torch.cos(phi2) * torch.sin(theta), -torch.sin(theta) * torch.sin(phi2)), 1)
    r2 = torch.cat((torch.cos(theta) * torch.sin(phi1), torch.cos(theta) * torch.cos(phi1),
                    torch.sin(theta) * torch.sin(phi2), torch.cos(phi2) * torch.sin(theta)), 1)
    r3 = torch.cat((-torch.cos(phi2) * torch.sin(theta), -torch.sin(theta) * torch.sin(phi2),
                    torch.cos(theta) * torch.cos(phi1), torch.cos(theta) * torch.sin(phi1)), 1)
    r4 = torch.cat((torch.sin(theta) * torch.sin(phi2), -torch.cos(phi2) * torch.sin(theta),
                    -torch.cos(theta) * torch.sin(phi1), torch.cos(theta) * torch.cos(phi1)), 1)
    matrix = torch.cat((r1, r2, r3, r4), 0)
    """

    matrix = matrix.to(torch.float32)

    return matrix


def error_probability_onemode_Gau(data, r, threshold):
    """
    Estimate the Gaussian one-mode baseline error using a squeezed state and homodyne threshold.

    :formula: V = diag(exp(-2r)/2, exp(2r)/2)
    :formula: mu_q = sqrt(2) alpha_x
    :formula: P(q > threshold) = (1 + erf((mu_q - threshold)/(sqrt(2) sigma_q))) / 2
    :formula: error = P(q>thr) y + P(q<=thr) (1-y)
    :param data: data = [alpha_x, label]
    :param r: squeezing parameter
    :param threshold: homodyne threshold
    :return: error probability
    """

    mean_vec = torch.tensor([0.0, 0.0], dtype=torch.float32).reshape(-1, 1)
    V = torch.tensor([[torch.exp(-2 * r) / 2, 0],
                      [0, torch.exp(2 * r) / 2]], dtype=torch.float32)

    # displacement
    mean_vec = mean_vec + torch.sqrt(torch.tensor([2])) * torch.tensor([data[0], 0],
                                                                       dtype=torch.float32).reshape(-1, 1)

    mean = torch.real(mean_vec[0, 0])
    std = torch.sqrt(V[0, 0]).real

    p0 = (1 + torch.erf(
        torch.real((mean - threshold) / (np.sqrt(2) * std)))) / 2  # probability of homodyne greater than # thr

    p1 = 1 - p0

    error = p0 * (data[1]) + p1 * (1 - data[1])
    return error


def total_error_onemode_GAU(data, r, threshold):
    """
    Sum the one-mode Gaussian baseline errors over all datapoints.

    :formula: total error = sum_i error_probability_onemode_Gau(data_i, r, threshold)
    :param data: data = [alpha_x, label]
    :param r: squeezing parameter
    :param threshold: homodyne threshold
    :return: total error and threshold
    """
    n_data = data.shape[0]
    error_total = 0
    for i in range(n_data):
        error_total = error_total + error_probability_onemode_Gau(data=data[i, :], r=r, threshold=threshold)
    return error_total, threshold


def error_probability_twomode_Gau(data, bs_parameters, r):
    """
    Estimate the two-mode Gaussian baseline after beam-splitter mixing and homodyne readout.

    :formula: V0 = diag(exp(-2r)/2, exp(2r)/2, 1/2, 1/2)
    :formula: V' = S2 S1 V0 S1^T S2^T
    :formula: mu' = S2 (S1 mu0 + sqrt(2)[alpha_x,0,alpha_y,0]^T)
    :formula: error = P(q_1>thr) y + P(q_1<=thr) (1-y)
    :param data: data = [alpha_x, alpha_y, label]
    :param bs_parameters: beam splitter parameters and threshold
    :param r: squeezing parameter
    :return: error probability
    """

    mean_vec = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32).reshape(-1, 1)
    V = torch.tensor([[torch.exp(-2 * r) / 2, 0, 0, 0],
                      [0, torch.exp(2 * r) / 2, 0, 0],
                      [0, 0, 1 / 2, 0],
                      [0, 0, 0, 1 / 2]], dtype=torch.float32)
    # first beam splitter
    S1 = beam_splitter_matrix(bs_parameters[0], bs_parameters[1], bs_parameters[2])
    mean_vec = S1 @ mean_vec
    V = torch.mm(S1, torch.mm(V, S1.t()))

    # displacement
    mean_vec = mean_vec + torch.sqrt(torch.tensor([2])) * torch.tensor([data[0], 0, data[1], 0],
                                                                       dtype=torch.float32).reshape(-1, 1)

    # last beam splitter
    S2 = beam_splitter_matrix(bs_parameters[3], bs_parameters[4], bs_parameters[5])
    mean_vec = S2 @ mean_vec
    V = torch.mm(S2, torch.mm(V, S2.t()))
    # print("mean_final:",mean_vec)
    # print("V_final:",V)

    mean = torch.real(mean_vec[0, 0])
    std = torch.sqrt(V[0, 0]).real
    thr = bs_parameters[-1]

    p0 = (1 + torch.erf(
        torch.real((mean - thr) / (np.sqrt(2) * std)))) / 2  # probability of homodyne greater than # thr

    p1 = 1 - p0

    error = p0 * (data[2]) + p1 * (1 - data[2])
    return error


def total_error_twomode_GAU(data, bs_parameters, gamma):
    """
    :formula: total error = sum_i error_probability_twomode_Gau(data_i, bs_parameters, gamma)
    :param data: data = [alpha_x, alpha_y, label]
    :param bs_parameters: beam splitter parameters and threshold
    :param gamma: squeezing parameter
    :return: total error and beam-splitter parameters
    """
    n_data = data.shape[0]
    et = 0
    for i in range(n_data):
        et = et + error_probability_twomode_Gau(data=data[i, :], bs_parameters=bs_parameters, r=gamma)
    return et, bs_parameters


def generate_training_data(w1, w2, epsilon, N, alpha):
    data = []
    i = 0
    while True:
        x = np.random.uniform(low=-alpha, high=alpha, size=2)
        d = np.abs(x[0] * w1 + x[1] * w2) / np.sqrt(w1 ** 2 + w2 ** 2)
        if d > epsilon:
            sign = np.sign(x[0] * w1 + x[1] * w2)
            data = np.hstack((data, np.append(x, (sign + 1) / 2)))
            i = i + 1
        if i >= N:
            break
    data = data.reshape(-1, 3).astype("float32")
    return data


def wigner_characreristic_funciton_two_mode(rho, eta, Nt):
    """
    :param rho: the density matrix of a two mode states
    :param eta: the displacement vector [q1,p1,q2,p2]
    :param Nt: Truncation dimension of the mode
    :return:
    """
    complex_displacement = eta / np.sqrt(2)
    D1 = complex_displacement_operator(complex_displacement[0], complex_displacement[1], Nt)
    D2 = complex_displacement_operator(complex_displacement[2], complex_displacement[3], Nt)
    D = torch.kron(D1, D2)
    return np.trace(D.dot(rho))


def wigner_funciton_two_mode(rho, x, Nt):
    x = x.reshape(1, -1)
    trunc_length = 3.0
    Omega = np.array([[0, 1, 0, 0],
                      [-1, 0, 0, 0],
                      [0, 0, 0, 1],
                      [0, 0, -1, 0]])
    W = 0
    i = 0
    for eta in itertools.product(np.linspace(-trunc_length, trunc_length, 20), repeat=4):
        print(i)
        eta = torch.tensor(eta, dtype=torch.complex128).reshape(-1, 1)
        W = W + np.exp(-1j * x.dot(Omega.dot(eta))) * wigner_characreristic_funciton_two_mode(rho, eta, Nt) / (
                np.pi * 2) ** 2
        i = i + 1

    return W


def wigner_funciton_two_mode2(rho, x, wcm, Nt):
    x = x.reshape(1, -1)
    trunc_length = 3.0
    Omega = np.array([[0, 1, 0, 0],
                      [-1, 0, 0, 0],
                      [0, 0, 0, 1],
                      [0, 0, -1, 0]])
    W = 0
    qplist = np.linspace(-trunc_length, trunc_length, 20)
    for i, q1 in enumerate(qplist):
        for j, p1 in enumerate(qplist):
            for k, q2 in enumerate(qplist):
                for l, p2 in enumerate(qplist):
                    eta = torch.tensor([q1, p1, q2, p2], dtype=torch.complex128).reshape(-1, 1)
                    W = W + np.exp(-1j * x.dot(Omega.dot(eta))) * wcm[i, j, k, l] / (np.pi * 2) ** 2

    return W


def f1(xi_q, xi_p, q, p, n, m, realimag):
    alpha = (xi_q + 1j * xi_p) / np.sqrt(2)
    f1 = np.exp(1j * (p * xi_q - q * xi_p)) \
         * np.sqrt(math.factorial(n) / math.factorial(m)) \
         * np.power(alpha, m - n) \
         * np.exp((-np.abs(alpha) ** 2) / 2) \
         * assoc_laguerre(np.abs(alpha) ** 2, n, m - n) \
         / (2 * np.pi) ** 2
    if realimag == "real":
        return np.real(f1)
    else:
        return np.imag(f1)


def f2(xi_q, xi_p, q, p, n, m, realimag):
    alpha = (xi_q + 1j * xi_p) / np.sqrt(2)
    f2 = np.exp(1j * (p * xi_q - q * xi_p)) \
         * np.sqrt(math.factorial(m) / math.factorial(n)) \
         * np.power(-np.conjugate(alpha), n - m) \
         * np.exp((-np.abs(alpha) ** 2) / 2) \
         * assoc_laguerre(np.abs(alpha) ** 2, m, n - m) \
         / (2 * np.pi) ** 2
    if realimag == "real":
        return np.real(f2)
    else:
        return np.imag(f2)


def wigner_function_onemode(q, p, rho, integral_limit):
    Nt = rho.shape[0]
    value = 0
    errorlist = []  # tracking the integral error
    for m in range(Nt):
        for n in range(m + 1):  # m>=n
            if rho[n, m] != 0:
                # g1real = lambda xi_q, xi_p: f1(xi_q, xi_p, q, p, n, m, realimag="real")
                # integral_real = dblquad(g1real, -integral_limit, integral_limit, -integral_limit, integral_limit)
                # errorlist.append(integral_real[1])
                g1real = lambda xi_q_xi_p: f1(xi_q_xi_p[0], xi_q_xi_p[1], q, p, n, m, realimag="real")
                integral_real = monte_carlo_integration_2D(g1real, int(1e6), -integral_limit, integral_limit,
                                                           -integral_limit, integral_limit)

                # g1imag = lambda xi_q, xi_p: f1(xi_q, xi_p, q, p, n, m, realimag="imag")
                # integral_imag = dblquad(g1imag, -integral_limit, integral_limit, -integral_limit, integral_limit)
                # errorlist.append(integral_imag[1])
                g1imag = lambda xi_q_xi_p: f1(xi_q_xi_p[0], xi_q_xi_p[1], q, p, n, m, realimag="imag")
                integral_imag = monte_carlo_integration_2D(g1imag, int(1e6), -integral_limit, integral_limit,
                                                           -integral_limit, integral_limit)

                value = value + rho[n, m] * (integral_real + 1j * integral_imag)

        for n in range(m + 1, Nt):  # m<n
            if rho[n, m] != 0:
                # g2real = lambda xi_q, xi_p: f2(xi_q, xi_p, q, p, n, m, realimag="real")
                # integral_real = dblquad(g2real, -integral_limit, integral_limit, -integral_limit, integral_limit)
                # errorlist.append(integral_real[1])
                g2real = lambda xi_q_xi_p: f2(xi_q_xi_p[0], xi_q_xi_p[1], q, p, n, m, realimag="real")
                integral_real = monte_carlo_integration_2D(g2real, int(1e6), -integral_limit, integral_limit,
                                                           -integral_limit, integral_limit)

                # g2imag = lambda xi_q, xi_p: f2(xi_q, xi_p, q, p, n, m, realimag="imag")
                # integral_imag = dblquad(g2imag, -integral_limit, integral_limit, -integral_limit, integral_limit)
                # errorlist.append(integral_imag[1])
                g2imag = lambda xi_q_xi_p: f2(xi_q_xi_p[0], xi_q_xi_p[1], q, p, n, m, realimag="imag")
                integral_imag = monte_carlo_integration_2D(g2imag, int(1e6), -integral_limit, integral_limit,
                                                           -integral_limit, integral_limit)

                value = value + rho[n, m] * (integral_real + 1j * integral_imag)

    return value


def wigner_function_onemode_analytical(q, p, rho, integral_limit):
    Nt = rho.shape[0]


def wigner_matrix_onemode(rho, limit, bins, disp=True):
    qlist = np.linspace(-limit, limit, bins)
    plist = np.linspace(-limit, limit, bins)
    wigner_matrix = np.zeros((bins, bins), dtype=np.complex_)
    time0 = datetime.now()
    for i, q in enumerate(qlist):
        for j, p in enumerate(plist):
            wigner_matrix[i, j] = wigner_function_onemode(q, p, rho, limit)
            if disp:
                order = i * bins + j
                time1 = datetime.now()
                print(i, j, "running time:", time1 - time0, "remaining time:",
                      (bins ** 2 - order - 1) / (order + 1) * (time1 - time0))
    return wigner_matrix


def energy_n_QM(state, Nt):
    """
    Compute the mean photon number of the bosonic mode while tracing over the qubit branch.

    :formula: <n> = sum_{n=0}^{Nt-1} n (|psi_{0,n}|^2 + |psi_{1,n}|^2)
    :param state: one-mode qubit-mode state
    :param Nt: Fock-space truncation dimension
    :return: mean photon number of the bosonic mode
    """
    p = torch.abs(state) ** 2
    p_mode = p[0:Nt] + p[Nt:2 * Nt]
    energy = torch.sum(torch.arange(0, Nt).reshape(1, -1) * p_mode.reshape(1, -1))
    return energy


def energy_n_M(state, Nt):
    """
    Compute the mean photon number of a one-mode bosonic state.

    :formula: <n> = sum_{n=0}^{Nt-1} n |psi_n|^2
    :param state: one-mode bosonic state
    :param Nt: Fock-space truncation dimension
    :return: mean photon number
    """
    p_mode = torch.abs(state) ** 2
    energy = torch.sum(torch.arange(0, Nt).reshape(1, -1) * p_mode.reshape(1, -1))
    return energy


def error_probability_displacement_onemode(data, parameters, depth, Nt, entangle, r=0):
    """
    :formula: |psi_i> = V_m (I_qb kron D(alpha_i)) U_p |0>_qb |0>
    :formula: error_i = p0_i y_i^2 + p1_i (y_i - 1)^2
    :param entangle:EN: entangled; UNM: untangled mixed; UNP: unentangle projection
    :param r: the squeezing parameter
    :param data: data = [alpha_x,alpha_y,label]
    :param parameters:
    :param depth:
    :param Nt:
    :return:
    """
    dimension = 2 * Nt
    state = torch.zeros((dimension, 1), dtype=torch.complex128)
    state[0, 0] = 1
    S = torch.kron(paulio, squeezed_operator(r, torch.tensor(0), Nt))
    state = S @ state  # initial state

    alphas_t0_p = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in preparation
    alphas_t0_m = parameters[2 * depth:4 * depth]  # alphas for the  1st mode in measurement

    betas_t0_p = parameters[4 * depth:6 * depth]  # betas for the  1st mode in preparation
    betas_t0_m = parameters[6 * depth:8 * depth]  # betas for the  1st mode in measurement

    # training the input state
    for i in range(depth):
        state = ECD_unitary(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                            psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1], Nt=Nt) @ state

    # choose to measure or project to |0><0|
    if entangle == "EN":
        # the energy of the input state
        state_in = state.clone()
        n_in = energy_n_QM(state_in, Nt)

    elif entangle == "UEMR":
        # the energy of the input state
        n_in = energy_n_QM(state, Nt)
        state_in = state.clone()
        state0in = state[0:Nt]
        p0_in = torch.sum(torch.abs(state0in) ** 2)
        state1in = state[Nt:2 * Nt]
        p1_in = torch.sum(torch.abs(state1in) ** 2)
        errorlist = []
        n_outlist = []
        state_outlist = []
        for qubit in range(2):
            if qubit == 0:
                state = state0in / torch.sqrt(p0_in)
            else:
                state = state1in / torch.sqrt(p1_in)

            state = torch.concatenate((state, torch.zeros((Nt, 1))), dim=0)
            Displacement = torch.kron(torch.eye(2, dtype=torch.complex128),
                                      complex_displacement_operator(data[0], torch.tensor([0]), Nt=Nt))
            state = torch.mm(Displacement, state)

            # training the measurement
            for i in range(depth):
                state = ECD_unitary(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                    psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], Nt=Nt) @ state

            # the energy of the output state
            state_out = state.clone()
            n_out = energy_n_QM(state_out, Nt)
            n_outlist.append(n_out)
            state_outlist.append(state_out)

            # error probability of the data
            state0out = state[0:int(dimension / 2)].reshape(-1, 1)
            state1out = state[int(dimension / 2):dimension].reshape(-1, 1)
            p0_out = torch.real(dagger(state0out) @ state0out)
            p1_out = torch.real(dagger(state1out) @ state1out)
            # print("probability", p0_out.detach().item(), p1_out.detach().item(),p0_out.detach().item()+p1_out.detach().item())
            error = p0_out * (data[1]) ** 2 + p1_out * (data[1] - 1) ** 2
            errorlist.append(error)
        error = errorlist[0] * p0_in + errorlist[1] * p1_in
        n_out = n_outlist[0] * p0_in + n_outlist[1] * p1_in
        return torch.abs(error), n_in, state_in, n_out, state_outlist

    elif entangle == "UEMS":
        # the energy of the input state
        state_in = state.clone()
        n_in = energy_n_QM(state, Nt)

        # trace out the qubit
        state0 = state[0:Nt].reshape(-1, 1)
        state1 = state[Nt:2 * Nt].reshape(-1, 1)
        rho = state0 @ dagger(state0) + state1 @ dagger(state1)
        rho_qubit = torch.zeros((2, 2), dtype=torch.complex128)
        rho_qubit[0, 0] = 1
        rho = torch.kron(rho_qubit, rho)

        # go through the displacement

        D = torch.kron(torch.eye(2, dtype=torch.complex128),
                       complex_displacement_operator(data[0], torch.tensor([0]), Nt=Nt))
        rho = D @ rho @ dagger(D)

        # training the measurement
        for i in range(depth):
            U_ECD = ECD_unitary(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], Nt=Nt)
            rho = U_ECD @ rho @ dagger(U_ECD)

        rho_out = rho.clone()
        # the energy of the output state
        p = torch.real(torch.diag(rho))
        pout = p[0:int(dimension / 2)] + p[int(dimension / 2):dimension]
        n_out = torch.sum(torch.arange(0, Nt, 1).reshape(-1, 1) * pout.reshape(-1, 1))

        # error probability of the data
        p0 = torch.sum(p[0:Nt])
        p1 = torch.sum(p[Nt:2 * Nt])
        error = p0 * (data[1]) ** 2 + p1 * (data[1] - 1) ** 2
        return torch.abs(error), n_in, state_in, n_out, rho_out

    elif entangle == "UEP":
        state0 = state[0:Nt]
        p0 = torch.sum(torch.abs(state0) ** 2)
        state = state0 / torch.sqrt(p0)
        state = torch.concatenate((state, torch.zeros((Nt, 1))), dim=0)

        # the energy of the input state
        n_in = energy_n_QM(state, Nt)
        state_in = state.clone()
    else:
        raise ValueError("entangle is not defined")

    # go through the displacement

    Displacement = torch.kron(torch.eye(2, dtype=torch.complex128),
                              complex_displacement_operator(data[0], torch.tensor([0]), Nt=Nt))
    state = torch.mm(Displacement, state)

    # training the measurement
    for i in range(depth):
        state = ECD_unitary(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                            psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], Nt=Nt) @ state

    # the energy of the output state
    state_out = state.clone()
    n_out = energy_n_QM(state_out, Nt)

    # error probability of the data
    state0 = state[0:int(dimension / 2)]
    state1 = state[int(dimension / 2):dimension]
    p0 = torch.real(dagger(state0) @ state0)
    p1 = torch.real(dagger(state1) @ state1)
    error = p0 * (data[1]) ** 2 + p1 * (data[1] - 1) ** 2
    return torch.abs(error), n_in, state_in, n_out, state_out


def total_error_displacement_onemode(data, parameters, depth, Nt, entangle, r=0):
    n_data = data.shape[0]
    outputenergylist = []
    error = 0

    for i in range(n_data):
        result = error_probability_displacement_onemode(
            data=data[i, :], parameters=parameters, depth=depth, Nt=Nt, r=r, entangle=entangle)
        error = error + result[0]
        outputenergylist.append(result[3])
    outputenergylist = torch.tensor(outputenergylist)
    return error, result[1], result[2], outputenergylist


def error_probability_phaserotation_onemode(data, parameters, depth, Nt, entangle, r=0):
    """

    :param r: the squeezing parameter
    :param data: data = [theta,label]
    :param parameters:
    :param depth:
    :param Nt:
    :return:
    """
    dimension = 2 * Nt
    state = torch.zeros((dimension, 1), dtype=torch.complex128)
    state[0, 0] = 1
    S = torch.kron(torch.eye(2, dtype=torch.complex128), squeezed_operator(r, torch.tensor(0), Nt))
    state = S @ state  # initial state

    PhaseRoration = torch.kron(torch.eye(2, dtype=torch.complex128),
                               phase_rotation(data[0], Nt=Nt))

    alphas_t0_p = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in preparation
    alphas_t0_m = parameters[2 * depth:4 * depth]  # alphas for the  1st mode in measurement

    betas_t0_p = parameters[4 * depth:6 * depth]  # betas for the  1st mode in preparation
    betas_t0_m = parameters[6 * depth:8 * depth]  # betas for the  1st mode in measurement

    # training the input state
    # state = torch.mm(ECD1, state)
    # state = torch.mm(ECD2, state)
    for i in range(depth):
        state = ECD_unitary(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                            psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1], Nt=Nt) @ state

    # choose to measure or project to |0><0|
    if entangle == "EN":
        # the energy of the input state
        state_in = state.clone()
        n_in = energy_n_QM(state_in, Nt)

    elif entangle == "UEMR":

        # the energy of the input state
        n_in = energy_n_QM(state, Nt)
        state_in = state.clone()
        state0in = state[0:Nt]
        p0_in = torch.sum(torch.abs(state0in) ** 2)
        state1in = state[Nt:2 * Nt]
        p1_in = torch.sum(torch.abs(state1in) ** 2)
        errorlist = []
        n_outlist = []
        state_outlist = []
        for qubit in range(2):
            if qubit == 0:
                state = state0in / torch.sqrt(p0_in)
            else:
                state = state1in / torch.sqrt(p1_in)

            state = torch.concatenate((state, torch.zeros((Nt, 1))), dim=0)

            # go through the phase rotatation
            state = torch.mm(PhaseRoration, state)

            # training the measurement
            for i in range(depth):
                state = ECD_unitary(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                                    psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], Nt=Nt) @ state

            # the energy of the output state
            state_out = state.clone()
            n_out = energy_n_QM(state_out, Nt)
            n_outlist.append(n_out)
            state_outlist.append(state_out)

            # error probability of the data
            state0out = state[0:int(dimension / 2)].reshape(-1, 1)
            state1out = state[int(dimension / 2):dimension].reshape(-1, 1)
            p0_out = torch.real(dagger(state0out) @ state0out)
            p1_out = torch.real(dagger(state1out) @ state1out)
            # print("probability", p0_out.detach().item(), p1_out.detach().item(),p0_out.detach().item()+p1_out.detach().item())
            error = p0_out * (data[1]) ** 2 + p1_out * (data[1] - 1) ** 2
            errorlist.append(error)
        error = errorlist[0] * p0_in + errorlist[1] * p1_in
        n_out = n_outlist[0] * p0_in + n_outlist[1] * p1_in
        return torch.abs(error), n_in, state_in, n_out, state_outlist


    elif entangle == "UEP":
        state0 = state[0:Nt]
        p0 = torch.sum(torch.abs(state0) ** 2)
        state = state0 / torch.sqrt(p0)
        state = torch.concatenate((state, torch.zeros((Nt, 1))), dim=0)

        # the energy of the input state
        n_in = energy_n_QM(state, Nt)
        state_in = state.clone()
    else:
        raise ValueError("entangle is not defined")

    # go through the PhaseRotation
    state = torch.mm(PhaseRoration, state)

    # training the measurement
    for i in range(depth):
        state = ECD_unitary(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                            psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], Nt=Nt) @ state

    state_out = state.clone()
    # the energy of the output state
    n_out = energy_n_QM(state_out, Nt)

    # error probability of the data
    state0 = state[0:int(dimension / 2)]
    state1 = state[int(dimension / 2):dimension]
    p0 = torch.real(dagger(state0) @ state0)
    p1 = torch.real(dagger(state1) @ state1)
    error = p0 * (data[1]) ** 2 + p1 * (data[1] - 1) ** 2
    return torch.real(error), n_in, state_in, n_out, state_out


def total_error_phaserotation_onemode(data, parameters, depth, Nt, entangle, r=0):
    n_data = data.shape[0]
    outputenergylist = []
    error = 0

    for i in range(n_data):
        result = error_probability_phaserotation_onemode(
            data=data[i, :], parameters=parameters, depth=depth, Nt=Nt, entangle=entangle, r=r)
        error = error + result[0]
        outputenergylist.append(result[3])
    outputenergylist = torch.tensor(outputenergylist)
    return error, result[1], result[2], outputenergylist


def error_probability_kerr_onemode(data, parameters, depth, Nt, entangle, r=0):
    """

    :param r: the squeezing parameter
    :param data: data = [theta,label]
    :param parameters:
    :param depth:
    :param Nt:
    :return:
    """
    dimension = 2 * Nt
    state = torch.zeros((dimension, 1), dtype=torch.complex128)
    state[0, 0] = 1
    S = torch.kron(torch.eye(2, dtype=torch.complex128), squeezed_operator(r, torch.tensor(0), Nt))
    state = S @ state  # initial state

    alphas_t0_p = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in preparation
    alphas_t0_m = parameters[2 * depth:4 * depth]  # alphas for the  1st mode in measurement

    betas_t0_p = parameters[4 * depth:6 * depth]  # betas for the  1st mode in preparation
    betas_t0_m = parameters[6 * depth:8 * depth]  # betas for the  1st mode in measurement

    # training the input state
    # state = torch.mm(ECD1, state)
    # state = torch.mm(ECD2, state)
    for i in range(depth):
        state = ECD_unitary(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                            psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1], Nt=Nt) @ state

    # the energy of the input state
    # choose to measure or project to |0><0|
    if entangle == "EN":
        # the energy of the input state
        state_in = state.clone()

    elif entangle == "UEM":
        # the energy of the input state
        state_in = state.clone()
        state0 = state[0:Nt]
        p0 = torch.sum(torch.abs(state0) ** 2)
        state1 = state[Nt:2 * Nt]
        p1 = torch.sum(torch.abs(state1) ** 2)
        qubit_m = random.choices([0, 1], [p0.detach().item(), p1.detach().item()])[0]
        if qubit_m == 0:
            state = state0 / torch.sqrt(p0)

        else:
            state = state1 / torch.sqrt(p1)
        state = torch.concatenate((state, torch.zeros((Nt, 1))), dim=0)
    elif entangle == "UEP":
        state0 = state[0:Nt]
        p0 = torch.sum(torch.abs(state0) ** 2)
        state = state0 / torch.sqrt(p0)
        state = torch.concatenate((state, torch.zeros((Nt, 1))), dim=0)

        state_in = state.clone()
    else:
        raise ValueError("entangle is not defined")

    n_in = energy_n_QM(state_in, Nt)
    # go through the Kerr Rotation
    Kerr = torch.kron(torch.eye(2, dtype=torch.complex128), kerr(data[0], Nt=Nt))
    state = torch.mm(Kerr, state)

    # training the measurement
    for i in range(depth):
        state = ECD_unitary(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                            psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], Nt=Nt) @ state

    state_out = state.clone()
    # the energy of the output state
    n_out = energy_n_QM(state_out, Nt)

    # error probability of the data
    state0 = state[0:int(dimension / 2)]
    state1 = state[int(dimension / 2):dimension]
    p0 = torch.real(dagger(state0) @ state0)
    p1 = torch.real(dagger(state1) @ state1)
    error = p0 * (data[1]) ** 2 + p1 * (data[1] - 1) ** 2
    return torch.real(error), n_in, state_in, n_out, state_out


def total_error_kerr_onemode(data, parameters, depth, Nt, entangle, r=0):
    n_data = data.shape[0]
    outputenergylist = []
    error = 0

    for i in range(n_data):
        result = error_probability_kerr_onemode(data=data[i, :], parameters=parameters, depth=depth, Nt=Nt,
                                                entangle=entangle, r=r)
        error = error + result[0]
        outputenergylist.append(result[3])
    outputenergylist = torch.tensor(outputenergylist)
    return error, result[1], result[2], outputenergylist


def error_probability_U_onemode(U, data, parameters, depth, Nt, entangle, r=0):
    """

    :param entangle:EN: entangled; UNM: untangled mixed; UNP: unentangle projection
    :param r: the squeezing parameter
    :param data: data = [alpha_x,alpha_y,label]
    :param parameters:
    :param depth:
    :param Nt:
    :return:
    """
    dimension = 2 * Nt
    state = torch.zeros((dimension, 1), dtype=torch.complex128)
    state[0, 0] = 1
    S = torch.kron(paulio, squeezed_operator(r, torch.tensor(0), Nt))
    state = S @ state  # initial state

    alphas_t0_p = parameters[0 * depth:2 * depth]  # alphas for the  1st mode in preparation
    alphas_t0_m = parameters[2 * depth:4 * depth]  # alphas for the  1st mode in measurement

    betas_t0_p = parameters[4 * depth:6 * depth]  # betas for the  1st mode in preparation
    betas_t0_m = parameters[6 * depth:8 * depth]  # betas for the  1st mode in measurement

    # training the input state
    for i in range(depth):
        state = ECD_unitary(alpha1=alphas_t0_p[2 * i], alpha2=alphas_t0_p[2 * i + 1],
                            psi=betas_t0_p[2 * i], theta=betas_t0_p[2 * i + 1], Nt=Nt) @ state

    # choose to measure or project to |0><0|
    if entangle == "EN":
        # the energy of the input state
        state_in = state.clone()
        n_in = energy_n_QM(state_in, Nt)

    elif entangle == "UEM":
        # the energy of the input state
        n_in = energy_n_QM(state, Nt)
        state_in = state.clone()
        state0 = state[0:Nt]
        p0 = torch.sum(torch.abs(state0) ** 2)
        state1 = state[Nt:2 * Nt]
        p1 = torch.sum(torch.abs(state1) ** 2)
        qubit_m = random.choices([0, 1], [p0.detach().item(), p1.detach().item()])[0]
        if qubit_m == 0:
            state = state0 / torch.sqrt(p0)

        else:
            state = state1 / torch.sqrt(p1)
        state = torch.concatenate((state, torch.zeros((Nt, 1))), dim=0)
    elif entangle == "UEP":
        state0 = state[0:Nt]
        p0 = torch.sum(torch.abs(state0) ** 2)
        state = state0 / torch.sqrt(p0)
        state = torch.concatenate((state, torch.zeros((Nt, 1))), dim=0)

        # the energy of the input state
        n_in = energy_n_QM(state, Nt)
        state_in = state.clone()
    else:
        raise ValueError("entangle is not defined")

    # go through the displacement

    U = U.to(torch.complex128)
    U = torch.kron(torch.eye(2, dtype=torch.complex128), U)
    state = torch.mm(U, state)

    # training the measurement
    for i in range(depth):
        state = ECD_unitary(alpha1=alphas_t0_m[2 * i], alpha2=alphas_t0_m[2 * i + 1],
                            psi=betas_t0_m[2 * i], theta=betas_t0_m[2 * i + 1], Nt=Nt) @ state

    # the energy of the output state
    state_out = state.clone()
    n_out = energy_n_QM(state_out, Nt)

    # error probability of the data
    state0 = state[0:int(dimension / 2)]
    state1 = state[int(dimension / 2):dimension]
    p0 = torch.real(dagger(state0) @ state0)
    p1 = torch.real(dagger(state1) @ state1)
    error = p0 * (data[1]) ** 2 + p1 * (data[1] - 1) ** 2
    return torch.abs(error), n_in, state_in, n_out, state_out


def total_error_U_onemode(U, data, parameters, depth, Nt, entangle, r=0):
    n_data = data.shape[0]
    outputenergylist = []
    error = 0

    for i in range(n_data):
        result = error_probability_U_onemode(U=U, data=data[i, :], parameters=parameters, depth=depth, Nt=Nt,
                                             entangle=entangle, r=r)
        error = error + result[0]
        outputenergylist.append(result[3])
    outputenergylist = torch.tensor(outputenergylist)
    return error, result[1], result[2], outputenergylist


def error_set_zero(errorlist,threhold):
    errorlist_updated = []
    for i, error in enumerate(errorlist):
        if error<threhold:
            errorlist_updated.append(threhold)
        else:
            errorlist_updated.append(error)
    return  errorlist_updated



def Gaussian_error_onemode(data, n_constraint, thr):
    """
    Use the analytical Gaussian homodyne formula at fixed energy for a 1D dataset.

    :formula: r = asinh(sqrt(n_constraint))
    :formula: P(q>thr) = (1 + erf((sqrt(2) alpha - thr)(sqrt(n)+sqrt(n+1)))) / 2
    :formula: average error = mean_i[P_i y_i + (1-P_i)(1-y_i)]
    :param data: the linearly seperable  data
    :param n_constraint: the energy constrant
    :param thr: the q threshold
    :return:
    """
    r = torch.asinh(torch.sqrt(torch.tensor(n_constraint)))
    r = r.detach().numpy()
    data = data.detach().numpy()
    n_data = data.shape[0]
    error = 0
    for i in range(n_data):
        alpha = data[i, 0]
        y = data[i, 1]
        p0 = (1 + scipy.special.erf(
            (np.sqrt(2) * alpha - thr) * (np.sqrt(n_constraint) + np.sqrt(n_constraint + 1)))) / 2
        p1 = 1 - p0
        error = error + p0 * y + p1 * (1 - y)
    return error / n_data


# ---------------------------------------------------------------------------
# Dataset generators
#
# The last column is always the class label. Earlier columns are displacement
# coordinates. 1D real data uses [alpha, label]; complex/two-mode data uses
# [alpha_real, alpha_imag, label].
# ---------------------------------------------------------------------------


def data_one_dimensional_linear(epsilon, delta, n_data):
    """
    Generate the clean symmetric 1D displacement dataset used by the linear ECD scripts.

    :formula: class 0 alpha in [epsilon-delta, epsilon+delta], class 1 alpha = -class0 alpha
    :param epsilon: center displacement amplitude
    :param delta: half-width of the sampled interval
    :param n_data: number of samples per class
    :return: data = [alpha_x, label]
    """
    x = torch.linspace(epsilon - delta, epsilon + delta, n_data).reshape(-1, 1)
    data0 = torch.concatenate((x, torch.zeros(n_data).reshape(-1, 1)), dim=1)
    data1 = torch.concatenate((-x, torch.ones(n_data).reshape(-1, 1)), dim=1)
    data = torch.concatenate((data0, data1), 0)
    return data


def data_one_dimensional_linear_gaussian_noise(epsilon, delta, n_data):
    """
    Generate the 1D displacement dataset with Gaussian jitter added to each class center.

    :formula: alpha_0 ~ N(epsilon, delta^2), alpha_1 ~ N(-epsilon, delta^2)
    :param epsilon: center displacement amplitude
    :param delta: standard deviation of the Gaussian displacement noise
    :param n_data: number of samples per class
    :return: data = [alpha_x, label]
    """
    noise = np.random.normal(0, delta, n_data)

    x0 = (epsilon + torch.tensor(noise)).reshape(-1, 1)
    x1 = (-epsilon + torch.tensor(noise)).reshape(-1, 1)
    data0 = torch.concatenate((x0, torch.zeros(n_data).reshape(-1, 1)), dim=1)
    data1 = torch.concatenate((x1, torch.ones(n_data).reshape(-1, 1)), dim=1)
    data = torch.concatenate((data0, data1), 0)
    return data


def data_two_dimensional_linear_binaryline_variation(epsilon1, epsilon2, delta, n_data):
    """
    Generate two mirrored 2D line segments with tunable spread along both quadratures.

    :formula: class 0 = (x,y), class 1 = (-x,y), x in [epsilon1-delta, epsilon1+delta], y in [-epsilon2, epsilon2]
    :param epsilon1: displacement center along alpha_x
    :param epsilon2: half-width along alpha_y
    :param delta: half-width along alpha_x
    :param n_data: number of samples per class
    :return: data = [alpha_x, alpha_y, label]
    """
    x = torch.linspace(epsilon1 - delta, epsilon1 + delta, n_data)
    y = torch.linspace(-epsilon2, epsilon2, n_data)
    x = x.reshape(-1, 1)
    y = y.reshape(-1, 1)
    data0 = torch.concatenate((x, y, torch.zeros(n_data, 1)), dim=1)
    data1 = torch.concatenate((-x, y, torch.ones(n_data, 1)), dim=1)
    data = torch.concatenate((data0, data1), dim=0)
    return data


def data_fermat_spiral(a, phi_inital, phi_final, n_data):
    theta = torch.linspace(phi_inital, phi_final, n_data)
    x = a * torch.sqrt(theta) * np.cos(theta)
    y = a * torch.sqrt(theta) * np.sin(theta)
    x = x.reshape(-1, 1)
    y = y.reshape(-1, 1)
    data0 = torch.concatenate((x, y, torch.zeros(n_data, 1)), dim=1)
    data1 = torch.concatenate((-x, -y, torch.ones(n_data, 1)), dim=1)
    data = torch.concatenate((data0, data1), dim=0)
    return data


def data_semi_cirle(radius, n_data):
    theta = torch.linspace(0, np.pi, n_data)
    x0 = radius * torch.cos(theta).reshape(-1, 1)
    y0 = radius * torch.sin(theta).reshape(-1, 1)
    x1 = 2 * radius * torch.cos(theta).reshape(-1, 1)
    y1 = 2 * radius * torch.sin(theta).reshape(-1, 1)
    data0 = torch.concatenate((x0, y0, torch.zeros(n_data, 1)), dim=1)
    data1 = torch.concatenate((x1, y1, torch.ones(n_data, 1)), dim=1)
    data = torch.concatenate((data0, data1), dim=0)
    return data


def data_xorline(epsilon, delta1, delta2, n_data):
    def R(theta):
        return np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])

    mean = [epsilon, 0]  # Mean of x and y
    covariance_matrix = [[delta1 ** 2, 0], [0, delta2 ** 2]]  # Covariance matrix

    # Generate samples

    xy1 = R(np.pi / 4) @ np.random.multivariate_normal(mean, covariance_matrix, n_data).T
    xy2 = R(3 * np.pi / 4) @ np.random.multivariate_normal(mean, covariance_matrix, n_data).T
    xy3 = R(5 * np.pi / 4) @ np.random.multivariate_normal(mean, covariance_matrix, n_data).T
    xy4 = R(-np.pi / 4) @ np.random.multivariate_normal(mean, covariance_matrix, n_data).T

    xy1 = torch.tensor(xy1)
    xy2 = torch.tensor(xy2)
    xy3 = torch.tensor(xy3)
    xy4 = torch.tensor(xy4)

    data1 = torch.concatenate((xy1[0, :].reshape(-1, 1), xy1[1, :].reshape(-1, 1), torch.zeros(n_data, 1)), dim=1)
    data2 = torch.concatenate((xy2[0, :].reshape(-1, 1), xy2[1, :].reshape(-1, 1), torch.ones(n_data, 1)), dim=1)
    data3 = torch.concatenate((xy3[0, :].reshape(-1, 1), xy3[1, :].reshape(-1, 1), torch.zeros(n_data, 1)), dim=1)
    data4 = torch.concatenate((xy4[0, :].reshape(-1, 1), xy4[1, :].reshape(-1, 1), torch.ones(n_data, 1)), dim=1)
    data = torch.concatenate((data1, data2, data3, data4), dim=0)
    return data


def data_circle(radius0, radius1, n_data0, n_data1, random=False):
    """
    Generate concentric circular classes in complex-displacement phase space.

    :formula: class 0 = radius0(cos theta, sin theta), class 1 = radius1(cos theta, sin theta)
    :param radius0: radius of label-0 circle
    :param radius1: radius of label-1 circle
    :param n_data0: number of label-0 angular samples
    :param n_data1: number of label-1 angular samples
    :param random: add random angular samples when True
    :return: data = [alpha_x, alpha_y, label]
    """
    theta0 = torch.linspace(0, 2 * np.pi, n_data0)
    x0 = radius0 * torch.cos(theta0).reshape(-1, 1)
    y0 = radius0 * torch.sin(theta0).reshape(-1, 1)
    theta1 = torch.linspace(0, 2 * np.pi, n_data1)
    x1 = radius1 * torch.cos(theta1).reshape(-1, 1)
    y1 = radius1 * torch.sin(theta1).reshape(-1, 1)
    data0 = torch.concatenate((x0, y0, torch.zeros(n_data0, 1)), dim=1)
    data1 = torch.concatenate((x1, y1, torch.ones(n_data1, 1)), dim=1)
    data = torch.concatenate((data0, data1), dim=0)
    if random:
        theta0r = torch.rand(n_data0) * 2 * torch.pi
        x0r = radius0 * torch.cos(theta0r).reshape(-1, 1)
        y0r = radius0 * torch.sin(theta0r).reshape(-1, 1)
        theta1r = torch.rand(n_data1) * 2 * torch.pi
        x1r = radius1 * torch.cos(theta1r).reshape(-1, 1)
        y1r = radius1 * torch.sin(theta1r).reshape(-1, 1)
        data0r = torch.concatenate((x0r, y0r, torch.zeros(n_data0, 1)), dim=1)
        data1r = torch.concatenate((x1r, y1r, torch.ones(n_data1, 1)), dim=1)
        datar = torch.concatenate((data0r, data1r), dim=0)
        data = torch.concatenate((data, datar), dim=0)

    return data


def data_circlevsring(epsilon, delta, n_data0, n_data1):
    """
    Generate an inner disk-like class against an outer ring-like class.

    :formula: class 0 radii in [0, delta], class 1 radii in [epsilon-delta/2, epsilon+delta/2]
    :param epsilon: center radius of the outer ring
    :param delta: radius spread
    :param n_data0: number of angles per inner radius
    :param n_data1: number of angles per outer radius
    :return: data = [alpha_x, alpha_y, label]
    """
    radius0 = np.linspace(0, delta, 3).reshape(-1, 1)
    radius1 = np.linspace(epsilon - delta / 2, epsilon + delta / 2, 3).reshape(-1, 1)
    theta0 = np.linspace(0, 2 * np.pi, n_data0, endpoint=False).reshape(1, -1)
    theta1 = np.linspace(0, 2 * np.pi, n_data1, endpoint=False).reshape(1, -1)
    x0 = (radius0 * np.cos(theta0)).reshape(-1, 1)
    y0 = (radius0 * np.sin(theta0)).reshape(-1, 1)
    x1 = (radius1 * np.cos(theta1)).reshape(-1, 1)
    y1 = (radius1 * np.sin(theta1)).reshape(-1, 1)
    data0 = np.concatenate((x0, y0, torch.zeros(3 * n_data0, 1)), axis=1)
    data1 = np.concatenate((x1, y1, torch.ones(3 * n_data1, 1)), axis=1)
    data = np.concatenate((data0, data1), axis=0)
    return torch.tensor(data)


def data_two_dimensional_binaryline(epsilon1, epsilon2, n_data, theta=0):
    """
    Generate two parallel 2D binary lines, optionally rotated in phase space.

    :formula: R(theta) [[+/-epsilon1], y], y in [-epsilon2, epsilon2]
    :param epsilon1: separation from decision line
    :param epsilon2: half-length along the line
    :param n_data: number of samples per class
    :param theta: rotation angle of the two lines
    :return: data = [alpha_x, alpha_y, label]
    """
    R = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    x = (torch.ones(n_data) * epsilon1).reshape(1, -1)
    y = torch.linspace(-epsilon2, epsilon2, n_data).reshape(1, -1)
    xy0 = np.concatenate((x, y), axis=0)
    xy1 = np.concatenate((-x, y), axis=0)
    xy0 = R @ xy0
    xy1 = R @ xy1
    xy0 = torch.tensor(xy0)
    xy1 = torch.tensor(xy1)

    data0 = torch.concatenate((xy0[0, :].reshape(-1, 1), xy0[1, :].reshape(-1, 1), torch.zeros(n_data, 1)), dim=1)
    data1 = torch.concatenate((xy1[0, :].reshape(-1, 1), xy1[1, :].reshape(-1, 1), torch.ones(n_data, 1)), dim=1)
    data = torch.concatenate((data0, data1), dim=0)
    return data


def data_three_dimensional_linear_parallel_plane(epsilon, r, n_data):
    x = torch.ones(n_data) * epsilon
    radius = torch.rand(2 * n_data) * r
    thetas = torch.tensor(np.random.uniform(0, np.pi, 2 * n_data))
    y = radius * torch.cos(thetas)
    z = radius * torch.sin(thetas)
    x = x.reshape(-1, 1)
    y = y.reshape(-1, 1)
    z = z.reshape(-1, 1)
    data0 = torch.concatenate((x, y[0:n_data, 0].reshape(-1, 1), z[0:n_data, 0].reshape(-1, 1), torch.zeros(n_data, 1)),
                              dim=1)
    data1 = torch.concatenate(
        (-x, y[n_data:2 * n_data, 0].reshape(-1, 1), z[n_data:2 * n_data, 0].reshape(-1, 1), torch.ones(n_data, 1)),
        dim=1)
    data = torch.concatenate((data0, data1), dim=0)
    return data


def data_one_dimensional_linear_Gaussian(epsilon, delta, n_data):
    x0 = torch.tensor(np.random.normal(epsilon, delta, n_data)).reshape(-1, 1)
    x1 = torch.tensor(np.random.normal(-epsilon, delta, n_data)).reshape(-1, 1)
    data0 = torch.concatenate((x0, torch.zeros(n_data, 1)), dim=1)
    data1 = torch.concatenate((x1, torch.zeros(n_data, 1)), dim=1)
    data = torch.concatenate((data0, data1), dim=0)
    return data


def data_binary_pqaussian_noise(epsilon, sigma, n_data):
    """
    Generate a noisy binary 2D dataset with independent Gaussian noise in q and p.

    :formula: alpha_0 = (N(epsilon,sigma^2), N(0,sigma^2)), alpha_1 = (N(-epsilon,sigma^2), N(0,sigma^2))
    :param epsilon: center displacement amplitude on q
    :param sigma: standard deviation of Gaussian noise on q and p
    :param n_data: number of samples per class
    :return: data = [alpha_x, alpha_y, label]
    """
    x0 = torch.tensor(np.random.normal(epsilon, sigma, n_data)).reshape(-1, 1)
    y0 = torch.tensor(np.random.normal(0, sigma, n_data)).reshape(-1, 1)
    x1 = torch.tensor(np.random.normal(-epsilon, sigma, n_data)).reshape(-1, 1)
    y1 = torch.tensor(np.random.normal(0, sigma, n_data)).reshape(-1, 1)
    data0 = torch.concatenate((x0, y0, torch.zeros(n_data, 1)), dim=1)
    data1 = torch.concatenate((x1, y1, torch.ones(n_data, 1)), dim=1)
    data = torch.concatenate((data0, data1), dim=0)
    return data


def data_one_dimensional_nonlinear(epsilon, delta, n_data):
    """
    Generate a 1D nonlinear classification dataset with interleaved displacement clusters.

    :formula: class 0 near {-2epsilon, +epsilon}, class 1 near {-epsilon, +2epsilon}
    :param epsilon: displacement spacing
    :param delta: half-width around each center
    :param n_data: number of samples around each center
    :return: data = [alpha_x, label]
    """
    x1 = torch.linspace(-2 * epsilon - delta, -2 * epsilon + delta, n_data).reshape(-1, 1)
    x2 = torch.linspace(-epsilon - delta, -epsilon + delta, n_data).reshape(-1, 1)
    x3 = torch.linspace(epsilon - delta, epsilon + delta, n_data).reshape(-1, 1)
    x4 = torch.linspace(2 * epsilon - delta, 2 * epsilon + delta, n_data).reshape(-1, 1)

    d0 = torch.concatenate((x1, x3), dim=0)
    d1 = torch.concatenate((x2, x4), dim=0)
    data0 = torch.concatenate((d0, torch.zeros(2 * n_data, 1)), dim=1)
    data1 = torch.concatenate((d1, torch.ones(2 * n_data, 1)), dim=1)
    data = torch.concatenate((data0, data1), dim=0)
    return data


def data_lissajous_curve(delta0, delta1, A0, A1, ndata0,ndata1,wx=np.pi, wy=np.pi):
    """
    Generate curved complex-displacement classes from Lissajous-style phase-space trajectories.

    :formula: alpha_x = A sin(w_x t), alpha_y = A sin(w_y t + delta)
    :param delta0: phase offset for label 0
    :param delta1: phase offset for label 1
    :param A0: amplitude for label 0
    :param A1: amplitude for label 1
    :param ndata0: number of label-0 samples
    :param ndata1: number of label-1 samples
    :param wx: x angular frequency
    :param wy: y angular frequency
    :return: data = [alpha_x, alpha_y, label]
    """
    t0 = torch.linspace(0, 2, ndata0).reshape(-1, 1)
    x0 = A0 * torch.sin(wx * t0)
    y0 = A0 * torch.sin(wy * t0 + delta0)

    t1 = torch.linspace(0, 2, ndata1).reshape(-1, 1)
    x1 = A1 * torch.sin(wx * t1)
    y1 = A1 * torch.sin(wy * t1 + delta1)

    data0 = torch.concatenate((x0, y0, torch.zeros(ndata0, 1)), dim=1)
    data1 = torch.concatenate((x1, y1, torch.ones(ndata1, 1)), dim=1)
    data = torch.concatenate((data0, data1), dim=0)
    return data


def polar_to_cartesian(polar_coordinates):
    """
    Convert polar coordinates to Cartesian coordinates in n-dimensional space.

    :param polar_coordinates: A PyTorch tensor of polar coordinates [r, theta_1, theta_2, ..., theta_(n-1)]
                              where r is the radial distance and theta_i are the angles in radians.
    :return: A PyTorch tensor representing the Cartesian coordinates [x_1, x_2, ..., x_n].
    """
    r = polar_coordinates[0]
    angles = polar_coordinates[1:]

    cartesian_coords = []
    for i in range(len(angles)):
        cartesian_coords.append(r * torch.cos(angles[i]))
        r = r * torch.sin(angles[i])
    cartesian_coords.append(r)

    return torch.stack(cartesian_coords)


default_colors = [
    '#1f77b4',  # Blue
    '#ff7f0e',  # Orange
    '#2ca02c',  # Green
    '#d62728',  # Red
    '#9467bd',  # Purple
    '#8c564b',  # Brown
    '#e377c2',  # Pink
    '#7f7f7f',  # Gray
    '#bcbd22',  # Olive
    '#17becf'  # Cyan
]


def numerical_integral_1d(f, lowerbound, upperbound, num_points, method="t"):
    x_values = np.linspace(lowerbound, upperbound, num_points)
    if method == "t":  # Approximate the integral using the trapezoidal rule

        integral = np.trapz(f(x_values), x_values)
    else:  # Approximate the integral using Simpson's rule
        integral = simps(f(x_values), x_values)
    return integral


def numerical_integral_2d(f, xlowerbound, xupperbound, ylowerbound, yupperbound, xnum_points, ynum_points,
                          parallel):
    x_values = np.linspace(xlowerbound, xupperbound, xnum_points)
    y_values = np.linspace(ylowerbound, yupperbound, ynum_points)
    delta_x = (xupperbound - xlowerbound) / xnum_points
    delta_y = (yupperbound - ylowerbound) / ynum_points

    def integral_term(xy):
        x = xy[0]
        y = xy[1]
        term = f(x, y) + f(x + delta_x, y) \
               + f(x, y + delta_y) + f(x + delta_x, y + delta_y)
        term *= 0.25 * delta_x * delta_y
        return result

    if parallel:
        pool = Pool()  # Create a Pool with the desired number of processes
        variablelist = [(x, y)
                        for x in x_values
                        for y in y_values]
        result = pool.map(integral_term, variablelist)
        return np.sum(result)
        pool.terminate()

    else:
        result = 0.0
        for i, x in enumerate(x_values):
            for j, y in enumerate(y_values):
                print(i, j)
                result += integral_term((x, y))
        return result


def monte_carlo_integration_1D(f, num_samples, x_min, x_max):
    xlist = np.random.uniform(x_min, x_max, num_samples)
    results = f(xlist)
    total = np.sum(results)
    area = (x_max - x_min)
    average_value = total / num_samples
    integral_estimate = average_value * area

    return integral_estimate


def monte_carlo_integration_2D(f, num_samples, x_min, x_max, y_min, y_max):
    xlist = np.random.uniform(x_min, x_max, num_samples)
    ylist = np.random.uniform(y_min, y_max, num_samples)

    results = f(np.vstack((xlist, ylist)))
    total = np.sum(results)
    area = (x_max - x_min) * (y_max - y_min)
    average_value = total / num_samples
    integral_estimate = average_value * area

    return integral_estimate


def q1q2_qtwomode(state, Nt):
    state = qt.Qobj(state.detach().numpy(), dims=[[2, Nt, Nt], [1, 1, 1]])
    state1_rdm = state.ptrace(1)
    state2_rdm = state.ptrace(2)
    q1 = torch.trace(qt2torch(state1_rdm) @ position(Nt)).detach().item()
    q2 = torch.trace(qt2torch(state2_rdm) @ position(Nt)).detach().item()

    return q1, q2


def Error_squeezecounting_zeronoise_analytical1(alpha, r):
    def f(theta):
        a = (np.exp(2 * r) * np.cos(theta) ** 2
             + np.exp(-2 * r) * np.sin(theta) ** 2)
        lambda_ = alpha ** 2 * a
        # print(alpha*np.cos(theta), lambda_)
        return np.exp(-lambda_)

    integral = monte_carlo_integration_1D(f, int(1e6), 0, 2 * np.pi) / 2 / (2 * np.pi)

    return integral


def Error_squeezecounting_zeronoise_analytical2(alpha, r):
    error = 0
    num = round(2 * 3.14 * alpha * 5)
    for theta in torch.linspace(0, 2 * np.pi, num).detach().numpy():
        alpha1 = alpha * np.cos(theta)
        alpha2 = alpha * np.sin(theta)
        alpha_prime = np.exp(r) * alpha1 + 1j * np.exp(-r) * alpha2
        lambda_ = np.abs(alpha_prime) ** 2
        error = error + np.exp(-lambda_)
    error = error / num
    return error / 2


def number_state(n, Nt):
    """
    Return a single Fock basis vector for building analytical probe states.

    :formula: |n> = e_n in the truncated Fock basis
    :param n: photon number
    :param Nt: Fock-space truncation dimension
    :return: number state |n>
    """
    state = torch.zeros((Nt, 1), dtype=torch.complex128)
    state[n, 0] = 1
    return state


def squeezing_vacuum_state(r, Nt):
    """
    Build the squeezed vacuum directly from its even-photon Fock expansion.

    :formula: S(r)|0> = sum_n (-1)^n sqrt((2n)!)/(2^n n! sqrt(cosh r)) tanh(r)^n |2n>
    :param r: squeezing parameter
    :param Nt: Fock-space truncation dimension
    :return: squeezed vacuum state
    """
    state = torch.zeros((Nt, 1))
    for n in range(int(Nt / 2)):
        state[2 * n, 0] = (-1) ** n * (1 / np.sqrt(np.cosh(r))) * (np.tanh(r) ** n) * math.sqrt(
            math.factorial(2 * n)) / (
                                  2 ** n * math.factorial(n))
    norm = torch.sqrt(torch.sum(torch.abs(state) ** 2))
    state = state / norm
    return state


def expoential_state(lamd, Nt):
    state = torch.zeros((Nt, 1))
    for n in range(int(Nt / 2)):
        state[n, 0] = np.exp(-lamd * n)
    norm = torch.sqrt(torch.sum(torch.abs(state) ** 2))
    state = state / norm
    return state


from scipy.stats import binom


def binomial_state(p, N, Nt):
    """
    Build a finite binomial photon-number superposition for analytical comparisons.

    :formula: |psi> = sum_{i=0}^N sqrt(BinomPMF(i; N,p)) |i>
    :param p: binomial success probability
    :param N: binomial order
    :param Nt: Fock-space truncation dimension
    :return: binomial state amplitudes
    """
    state = np.zeros((Nt, 1))
    for i in range(N + 1):
        rv = binom(N, p)
        state[i, 0] = np.sqrt(rv.pmf(i))
    return state


def reciprocal_binomial_state(theta, N, Nt):
    """
    :formula: |psi> propto sum_{i=0}^N exp(i i(theta-pi/2)) / sqrt(C(N,i)) |i>
    :param theta: phase parameter
    :param N: binomial order
    :param Nt: Fock-space truncation dimension
    :return: normalized reciprocal-binomial state
    """
    state = np.zeros((Nt, 1), dtype=complex)
    for i in range(N + 1):
        state[i, 0] = np.exp(1j * i * (theta - np.pi / 2)) / np.sqrt(math.comb(N, i))
    norm = np.sqrt(np.abs(np.sum(np.conjugate(np.transpose(state)) @ state)))
    state = state / norm
    return state


def binomial_code_state(N, Nt, parity):
    """
    :formula: |psi_parity> = sum_{i mod 2 = parity} sqrt(C(N,i)/2^(N-1)) |i>
    :param N: binomial order
    :param Nt: Fock-space truncation dimension
    :param parity: selected photon-number parity, 0 or 1
    :return: binomial code state
    """
    state = np.zeros((Nt, 1), dtype=complex)
    for i in range(N + 1):
        if i % 2 == parity:
            state[i, 0] = np.sqrt(math.comb(N, i)) / np.sqrt(2 ** (N - 1))
    return state


def GKP_state_approx(j, delta, kappa, d, Nt=50, slimit=5, type_torch=False):
    """
    Approximate a finite-energy GKP code state by summing finitely many displaced squeezed peaks.

    :formula: |j_GKP> propto sum_s exp(-0.5(kappa alpha(ds+j))^2) exp(i pi s) X(alpha(ds+j)) S(-log|delta|)|0>
    :param j: logical GKP index
    :param delta: spike width
    :param kappa: envelope width
    :param d: code dimension
    :param Nt: Fock-space truncation dimension
    :param slimit: finite lattice cutoff
    :param type_torch: return torch tensor when True
    :return: approximate GKP state
    """
    alpha = np.sqrt(2 * np.pi / d)
    state = torch.zeros((Nt, 1), dtype=torch.complex128)
    for s in torch.arange(-slimit, slimit, 1):
        state0 = torch.zeros((Nt, 1), dtype=torch.complex128)
        state0[0, 0] = 1
        state0 = (q_displacemetn(alpha * (d * s + j), Nt) @
                  squeezed_operator(-torch.log((torch.abs(delta))), torch.tensor([0]), Nt) @ state0)

        state0 = torch.exp(-0.5 * (kappa * alpha * (d * s + j)) ** 2) * state0 * torch.exp(1j * np.pi * s)
        state = state + state0
    norm = torch.sum(torch.abs(state) ** 2)
    state = state / torch.sqrt(norm)
    if type_torch:
        return state
    else:
        return state.detach().numpy()


def cat_state(alpha, theta, Nt, torch=False):
    """
    Build a normalized even/odd-like cat state from two oppositely displaced vacuum states.

    :formula: |cat> propto D(alpha)|0> + exp(i theta) D(-alpha)|0>
    :param alpha: coherent displacement amplitude
    :param theta: relative phase
    :param Nt: Fock-space truncation dimension
    :param torch: return torch tensor when True
    :return: normalized cat state
    """
    state0 = torch.zeros((Nt, 1), dtype=torch.complex128)
    state0[0, 0] = 1
    D1 = complex_displacement_operator(alpha, 0, Nt)
    D2 = complex_displacement_operator(-alpha, 0, Nt)

    state = (D1 @ state0 + torch.tensor(np.exp(1j * theta)) * D2 @ state0)
    norm = torch.sum(torch.abs(state) ** 2)
    state = state / torch.sqrt(norm)
    if torch:
        return state
    else:
        return state.detach().numpy()


def cat_vacuum_superposition_state(alpha, theta, theta_w, Nt=50, torch=False):
    state = (torch.cos(theta_w) * cat_state(alpha, theta, Nt, torch)
             + torch.sin(theta_w) * number_state(0, Nt))
    norm = torch.sum(torch.abs(state) ** 2)
    state = state / torch.sqrt(norm)
    if torch:
        return state

    else:
        return state.detach().numpy()


def cat_state_energy(alpha, theta):
    """
    Compute the closed-form photon number of the two-component cat state.

    :formula: <n> = |alpha|^2(1 - cos(theta) exp(-2|alpha|^2)) / (1 + cos(theta) exp(-2|alpha|^2))
    :param alpha: coherent displacement amplitude
    :param theta: relative phase
    :return: mean photon number of the cat state
    """
    return (np.abs(alpha) ** 2
            * (1 - np.cos(theta) * np.exp(-2 * np.abs(alpha) ** 2))
            / (1 + np.cos(theta) * np.exp(-2 * np.abs(alpha) ** 2)))


from scipy.optimize import fsolve


def cat_state_alpha_theta_list(energy, span=0.9, num=30):
    alpha_theta_list = []
    lowerboound = max(np.sqrt(energy) - span, 0)
    upberbound = np.sqrt(energy) + span
    for alpha in np.linspace(lowerboound, upberbound, num):
        func_energy = lambda theta: cat_state_energy(alpha, theta) - energy
        theta_solution = fsolve(func_energy, np.random.rand() * np.pi * 2)
        theta_solution = theta_solution[0] % (2 * np.pi)
        if np.abs(func_energy(theta_solution)) < 1e-2:
            alpha_theta_list.append((alpha, theta_solution))
    return alpha_theta_list


def GKP_Wigner(q, p, delta, ell=np.sqrt(2 * np.pi), tlimit=10):
    W = 0
    N = 0
    for t1 in np.arange(-tlimit, tlimit, 1):
        for t2 in np.arange(-tlimit, tlimit, 1):
            W = W + np.exp(-delta ** 2 * p ** 2 + 1j * ell * p * (t1 - t2) - np.pi * delta ** 2 * (t1 ** 2 + t2 ** 2)
                           + (1 / delta ** 2) * (q - (t1 + t2) * ell / 2) ** 2)

            N = N + np.pi * np.exp(-(np.pi * (t1 - t2) ** 2) / (2 * delta ** 2) - delta ** 2 * (t1 ** 2 + t2 ** 2))

    return W / N


from scipy.special import eval_genlaguerre


def ON_projection_error(N, epsilon, n_energy):
    error = (((N - n_energy) / N * np.exp(-epsilon ** 2 / 2) * eval_genlaguerre(0, 0, epsilon ** 2)
              + (n_energy / N) * np.exp(-epsilon ** 2 / 2) * eval_genlaguerre(N, 0, epsilon ** 2)) ** 2 +
             2 * n_energy * (N - n_energy) / (N ** 2 * math.factorial(N)) * np.exp(-epsilon ** 2) *
             (eval_genlaguerre(0, N, epsilon ** 2) ** 2) * epsilon ** (2 * N))

    return error / 2


def ON_projection_error_numerical(N, epsilon, n_energy=1, Nt=50):
    state = (np.sqrt(1 - n_energy / N) * number_state(0, Nt)
             + np.sqrt(n_energy / N) * number_state(N, Nt))
    state = state.to(torch.complex128)
    r = 0
    for theta in torch.linspace(0, 2 * np.pi, 100):
        alpha1 = epsilon * np.sin(theta)
        alpha2 = epsilon * np.cos(theta)
        ip = dagger(state) @ complex_displacement_operator(alpha1, alpha2, Nt) @ state
        r = np.abs(ip) ** 2 + r
    r = r / 100
    return r / 2


def inner_product_ON_D(alpha, N):
    term1 = ((N - 1) / N) * np.exp(-np.abs(alpha) ** 2 / 2) * eval_genlaguerre(0, 0, np.abs(alpha) ** 2)
    term2 = (1 / N) * np.exp(-np.abs(alpha) ** 2 / 2) * eval_genlaguerre(N, 0, np.abs(alpha) ** 2)
    term3 = np.sqrt((N - 1) / (N ** 2 * math.factorial(N))) * (alpha ** N) * np.exp(
        -np.abs(alpha) ** 2 / 2) * eval_genlaguerre(0, N, np.abs(alpha) ** 2)
    term4 = np.sqrt((N - 1) / (N ** 2 * math.factorial(N))) * (-np.conjugate(alpha)) ** N * np.exp(
        -np.abs(alpha) ** 2 / 2) * eval_genlaguerre(0, N, np.abs(alpha) ** 2)
    return term1 + term2 + term3 + term4


def ON_projection_error_numerical2(N, epsilon):
    r = 0
    for theta in torch.linspace(0, 2 * np.pi, 100):
        alpha1 = epsilon * np.sin(theta)
        alpha2 = epsilon * np.cos(theta)
        alpha = alpha1 + 1j * alpha2
        ip = inner_product_ON_D(alpha, N)
        r = np.abs(ip) ** 2 + r
    r = r / 100
    return r / 2


def hl_1d_complex_displacement(data, inputstate, Nt=20):
    data0 = data[data[:, 2] == 0]
    data1 = data[data[:, 2] == 1]
    rho0 = torch.zeros((Nt, Nt), dtype=torch.complex128)
    rho1 = torch.zeros((Nt, Nt), dtype=torch.complex128)
    for i in range(data.shape[0]):
        Displacement = complex_displacement_operator(data[i, 0], data[i, 1], Nt=Nt)
        state = Displacement @ inputstate
        if data[i, 1] == 0:
            rho0 = rho0 + state @ dagger(state)
        else:
            rho1 = rho1 + state @ dagger(state)
    rho0 = rho0 / data0.shape[0]
    rho1 = rho1 / data1.shape[0]

    hl = helstrom_limit_torch(rho0, rho1)
    return hl


def matrix_one_norm(rho):
    A = rho @ np.conjugate(np.transpose(rho))
    return np.trace(scipy.linalg.sqrtm(A))


def matrix_one_norm_torch(rho):
    A = rho @ dagger(rho)
    eigenvalues, eigenvectors = torch.linalg.eig(A)
    sqrt_eigenvalues = torch.sqrt(eigenvalues)
    # sqrt_A = eigenvectors @ torch.diag(sqrt_eigenvalues) @ dagger(eigenvectors)

    return torch.sum(sqrt_eigenvalues)


def trace_distance(rho1, rho2):
    """
    Measure how distinguishable two density matrices are using trace distance.

    :formula: T(rho1,rho2) = ||rho1-rho2||_1 / 2
    :param rho1: first density matrix
    :param rho2: second density matrix
    :return: trace distance
    """
    return 0.5 * matrix_one_norm(rho1 - rho2)


def trace_distance_torch(rho1, rho2):
    """
    Measure how distinguishable two density matrices are using trace distance.

    :formula: T(rho1,rho2) = ||rho1-rho2||_1 / 2
    :param rho1: first density matrix
    :param rho2: second density matrix
    :return: trace distance
    """
    return 0.5 * matrix_one_norm_torch(rho1 - rho2)


def helstrom_limit(rho1, rho2):
    """
    Return the minimum binary discrimination error for two equally likely quantum states.

    :formula: P_err^* = (1 - T(rho1,rho2)) / 2
    :param rho1: first class density matrix
    :param rho2: second class density matrix
    :return: Helstrom minimum error for equal priors
    """
    return 0.5 * (1 - trace_distance(rho1, rho2))


def helstrom_limit_torch(rho1, rho2):
    """
    Return the minimum binary discrimination error for two equally likely quantum states.

    :formula: P_err^* = (1 - T(rho1,rho2)) / 2
    :param rho1: first class density matrix
    :param rho2: second class density matrix
    :return: Helstrom minimum error for equal priors
    """
    return 0.5 * (1 - trace_distance_torch(rho1, rho2))


def displacement_discrimination_HL(inputrho, data, type):
    Nt = inputrho.shape[0]
    rho0 = np.zeros((Nt, Nt))
    rho1 = np.zeros((Nt, Nt))
    if type == '1dlinear':
        data0 = data[data[:, 1] == 0]
        for k in range(data0.shape[0]):
            alpha = data0[k, 0]
            D = complex_displacement_operator(alpha, 0, Nt).detach().numpy()
            rho0 = rho0 + D @ inputrho @ np.conjugate(np.transpose(D))
        rho0 = rho0 / data0.shape[0]

        data1 = data[data[:, 1] == 1]
        for k in range(data1.shape[0]):
            alpha = data1[k, 0]
            D = complex_displacement_operator(alpha, 0, Nt).detach().numpy()
            rho1 = rho1 + D @ inputrho @ np.conjugate(np.transpose(D))
        rho1 = rho1 / data1.shape[0]
    elif type == '1dcomplexnonlinear':
        data0 = data[data[:, 2] == 0]
        for k in range(data0.shape[0]):
            alpha1 = data0[k, 0]
            alpha2 = data0[k, 1]
            D = complex_displacement_operator(alpha1, alpha2, Nt).detach().numpy()
            rho0 = rho0 + D @ inputrho @ np.conjugate(np.transpose(D))
        rho0 = rho0 / data0.shape[0]

        data1 = data[data[:, 2] == 1]
        for k in range(data1.shape[0]):
            alpha1 = data1[k, 0]
            alpha2 = data1[k, 1]
            D = complex_displacement_operator(alpha1, alpha2, Nt).detach().numpy()
            rho1 = rho1 + D @ inputrho @ np.conjugate(np.transpose(D))
        rho1 = rho1 / data1.shape[0]
    else:
        raise ValueError("wrong type")
    hl = helstrom_limit(rho0, rho1)
    return np.real(hl)


def continuous_color_transition(num_colors, start_color="#FF0000"):
    color_list = []

    # Convert start color from hex to RGB
    start_rgb = tuple(int(start_color[i:i + 2], 16) for i in (1, 3, 5))
    start_hsv = colorsys.rgb_to_hsv(*[val / 255.0 for val in start_rgb])

    for i in range(num_colors):
        hue = (start_hsv[0] + i / num_colors) % 1.0
        rgb_color = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
        int_color = tuple(int(val * 255) for val in rgb_color)
        hex_color = "#{:02x}{:02x}{:02x}".format(*int_color)
        color_list.append(hex_color)

    return color_list


def colorlist_generator(num, cmap):
    norm = matplotlib.colors.Normalize(vmin=0, vmax=num + 1)
    mapper = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorlist = np.array([(mapper.to_rgba(v)) for v in range(1, num + 1)])
    return colorlist
