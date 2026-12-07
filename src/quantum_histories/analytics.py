"""Closed-form predictions and deterministic benchmark parameters.

NumPy-only: intentionally independent of QuTiP's numerical operations.
"""
from __future__ import annotations

import math
import numpy as np


def resonant_probabilities(x, y, eta: float = 1.0):
    """For |a> preparation, delta=0, x=g*t1 and y=g*t2.

    p_b(eta) = measured + eta*(1/2)*sin(2x)*sin(2y).
    """
    x, y = np.asarray(x), np.asarray(y)
    coherent = np.sin(x + y)**2
    measured = (np.cos(x)**2 * np.sin(y)**2
                + np.sin(x)**2 * np.cos(y)**2)
    interference = 0.5 * np.sin(2*x) * np.sin(2*y)
    return measured + eta * interference, coherent, measured, interference


def detuned_parameters(g: float = 1.0, delta: float = 1.5) -> dict:
    """One example of weak consistency without medium decoherence.

    The choice theta2=atan(1/z^2) is defined only for z!=0.
    """
    if g <= 0 or delta == 0:
        raise ValueError('This benchmark requires g>0 and nonzero delta.')
    omega = math.hypot(g, delta/2)
    z = delta / (2*omega)
    theta1 = math.pi / 4
    theta2 = math.atan(1/z**2)
    return dict(g=g, delta=delta, omega=omega, z=z,
                theta1=theta1, theta2=theta2,
                t1=theta1/omega, t2=theta2/omega)


def phase_probability(phi, measured: float, D_ab: complex):
    """Two-history phase identity P(phi)=P_deph+2 Re[exp(i phi) D_ab].

    Valid for histories through |a> and |b> that feed the selected final
    outcome, for the same unitary intervals; no Lindblad noise here.
    """
    return measured + 2 * np.real(np.exp(1j * np.asarray(phi)) * D_ab)


def reconstruct_interference(p_zero, p_pi, p_minus_half_pi, p_half_pi):
    """4 phase settings: reconstruct complex D without known baseline.

    Re(D)=(P(0)-P(pi))/4,
    Im(D)=(P(-pi/2)-P(pi/2))/4.
    """
    return (p_zero - p_pi)/4 + 1j*(p_minus_half_pi - p_half_pi)/4


def theoretical_shot_uncertainty(p1: float, p2: float, shots: int) -> float:
    """1-sigma error of a phase-difference component of D from two shots sets."""
    if shots <= 0:
        raise ValueError('shots must be positive')
    return math.sqrt((p1*(1-p1) + p2*(1-p2))/shots)/4
