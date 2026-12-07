"""Two-spin histories model implemented in QuTiP 5.

Conventions
-----------
The computational basis is |00>, |01>=|a>, |10>=|b>, |11>.
|0> denotes spin up, |1> spin down. hbar=1. Both g and delta
have the dimensions of angular frequency.

This is standard quantum mechanics, not a modified theory.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import qutip as qt


KETS = tuple(qt.tensor(qt.basis(2, n // 2), qt.basis(2, n % 2)) for n in range(4))
PROJECTORS = tuple(ket.proj() for ket in KETS)
IDENTITY = qt.tensor(qt.qeye(2), qt.qeye(2))
A, B = KETS[1], KETS[2]
RHO_A = A.proj()


@dataclass(frozen=True)
class Parameters:
    g: float = 1.0
    delta: float = 0.0
    t1: float = math.pi / 4
    t2: float = math.pi / 4


def exchange_hamiltonian(g: float = 1.0, delta: float = 0.0) -> qt.Qobj:
    """H = g(|a><b| + |b><a|) + (delta/2)(|a><a| - |b><b|)."""
    return (g * (A * B.dag() + B * A.dag())
            + (delta / 2.0) * (PROJECTORS[1] - PROJECTORS[2]))


def propagator(H: qt.Qobj, duration: float) -> qt.Qobj:
    if duration < 0:
        raise ValueError('Evolution duration must be non-negative.')
    return (-1j * H * duration).expm()


def as_density_matrix(state: qt.Qobj) -> qt.Qobj:
    return state.proj() if state.isket else state


def complete_dephasing(rho: qt.Qobj) -> qt.Qobj:
    """Unrecorded projective measurement in the entire 4D computational basis."""
    return sum((P * rho * P for P in PROJECTORS), start=0 * rho)


def partial_dephasing(rho: qt.Qobj, eta: float) -> qt.Qobj:
    """CPTP channel eta*rho + (1-eta)*complete_dephasing(rho)."""
    if not 0 <= eta <= 1:
        raise ValueError('eta must lie in [0, 1].')
    return eta * rho + (1.0 - eta) * complete_dephasing(rho)


def channel_kraus(eta: float) -> list[qt.Qobj]:
    if not 0 <= eta <= 1:
        raise ValueError('eta must lie in [0, 1].')
    return [math.sqrt(eta) * IDENTITY,
            *(math.sqrt(1 - eta) * P for P in PROJECTORS)]


def phase_gate(phi: float) -> qt.Qobj:
    """Instantaneous controlled relative phase e^(i phi) on |a> only.

    This is a physically *different protocol*, not a passive readout of
    the original unperturbed system.
    """
    return (PROJECTORS[0] + np.exp(1j * phi) * PROJECTORS[1]
            + PROJECTORS[2] + PROJECTORS[3])


def lindblad_collapse_operators(gamma: float) -> list[qt.Qobj]:
    """Active-subspace pure dephasing with coherence rho_ab decay rate gamma.

    L = sqrt(gamma/2)(|a><a| - |b><b|). No thermal relaxation is assumed.
    """
    if gamma < 0:
        raise ValueError('gamma must be non-negative.')
    return [] if gamma == 0 else [math.sqrt(gamma / 2) * (PROJECTORS[1] - PROJECTORS[2])]


def evolve(rho: qt.Qobj, H: qt.Qobj, duration: float,
           gamma: float = 0.0) -> qt.Qobj:
    """Exact exponential for gamma=0, QuTiP Lindblad solver for gamma>0."""
    if duration < 0:
        raise ValueError('Evolution duration must be non-negative.')
    if gamma < 0:
        raise ValueError('gamma must be non-negative.')
    if duration == 0:
        return as_density_matrix(rho)
    rho = as_density_matrix(rho)
    if gamma == 0:
        U = propagator(H, duration)
        return U * rho * U.dag()
    result = qt.mesolve(H, rho, [0.0, duration],
                        c_ops=lindblad_collapse_operators(gamma), e_ops=[])
    return result.states[-1]


def sequence(rho0: qt.Qobj, H: qt.Qobj, t1: float, t2: float,
             *, eta: float = 1.0, phi: float = 0.0,
             gamma: float = 0.0) -> qt.Qobj:
    """Evolution -> dephasing channel -> phase gate -> evolution.

    eta=1: no intermediate measurement; eta=0: nonselective measurement.
    gamma describes continuous Lindblad pure dephasing on *both* intervals.
    The channel eta and phase phi are separate operations.
    """
    rho = evolve(rho0, H, t1, gamma)
    rho = partial_dephasing(rho, eta)
    V = phase_gate(phi)
    rho = V * rho * V.dag()
    return evolve(rho, H, t2, gamma)


def probabilities(rho: qt.Qobj) -> np.ndarray:
    rho = as_density_matrix(rho)
    return np.array([float(np.real(qt.expect(P, rho))) for P in PROJECTORS])


def probability(rho0: qt.Qobj, H: qt.Qobj, t1: float, t2: float,
                *, target: int = 2, eta: float = 1.0, phi: float = 0.0,
                gamma: float = 0.0) -> float:
    if target not in range(4):
        raise ValueError('target must be one of 0,1,2,3.')
    return float(probabilities(sequence(rho0, H, t1, t2,
                                        eta=eta, phi=phi, gamma=gamma))[target])


def decoherence_functional(rho0: qt.Qobj, H: qt.Qobj,
                            t1: float, t2: float) -> np.ndarray:
    """D[(k,j),(l,m)] = Tr[C_kj rho0 C_lm^dag] for CLOSED dynamics.

    C_kj=P_k U2 P_j U1. The 16 histories are ordered by k (final),
    then j (intermediate). Cross terms for k != l vanish under trace.
    This definition is not used for Lindblad open-system dynamics.
    """
    U1, U2 = propagator(H, t1), propagator(H, t2)
    rho0 = as_density_matrix(rho0)
    chain = [PROJECTORS[k] * U2 * PROJECTORS[j] * U1
             for k in range(4) for j in range(4)]
    return np.array([[(C * rho0 * L.dag()).tr() for L in chain]
                     for C in chain], dtype=complex)


def history_probabilities(D: np.ndarray, final_outcome: int) -> dict[str, float]:
    if D.shape != (16, 16):
        raise ValueError('Expected 16x16 decoherence functional.')
    if final_outcome not in range(4):
        raise ValueError('final_outcome must be 0,...,3.')
    s = slice(4 * final_outcome, 4 * (final_outcome + 1))
    block = D[s, s]
    coherent = float(block.sum().real)
    measured = float(np.trace(block).real)
    return {'coherent': coherent, 'measured': measured,
            'interference': coherent - measured}


def consistency_diagnostics(D: np.ndarray, tol: float = 1e-9) -> dict:
    off = np.asarray(D, dtype=complex).copy()
    np.fill_diagonal(off, 0)
    max_re = float(np.max(np.abs(off.real)))
    max_complex = float(np.max(np.abs(off)))
    return {'max_abs_real_offdiagonal': max_re,
            'max_abs_complex_offdiagonal': max_complex,
            'weak_consistency': max_re < tol,
            'medium_decoherence': max_complex < tol}
