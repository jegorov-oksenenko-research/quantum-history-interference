"""Independent 4x4 NumPy/SciPy reference (does not import QuTiP).

Usage: python reference/independent_scipy.py --outdir reference_results
This is a numerical cross-check, not an experiment or discovery of new physics.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm

# Allow running the reference as a stand-alone script from repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantum_histories.analytics import (detuned_parameters, phase_probability,
                                         reconstruct_interference, resonant_probabilities)

E = np.eye(4, dtype=complex)
P = [np.outer(E[:, j], E[:, j].conj()) for j in range(4)]
RHO_A = P[1].copy()


def H_of(g, delta):
    H = np.zeros((4, 4), dtype=complex)
    H[1, 2] = H[2, 1] = g
    H[1, 1], H[2, 2] = delta/2, -delta/2
    return H


def dephase(rho, eta):
    return eta*rho + (1-eta)*sum((p@rho@p for p in P), np.zeros_like(rho))


def phase_gate(phi):
    return np.diag([1, np.exp(1j*phi), 1, 1])


def final_rho(rho, H, t1, t2, eta=1, phi=0):
    u1, u2 = expm(-1j*H*t1), expm(-1j*H*t2)
    r = u1@rho@u1.conj().T
    r = dephase(r, eta)
    v = phase_gate(phi)
    r = v@r@v.conj().T
    return u2@r@u2.conj().T


def target_p(rho, H, t1, t2, target=2, eta=1, phi=0):
    return float(final_rho(rho, H, t1, t2, eta, phi)[target, target].real)


def lindblad_evolve(rho, H, t, gamma):
    """Independent exact Liouvillian exponential for the same collapse operator.

    This is based on explicit column-major vectorization, with no QuTiP code.
    """
    if gamma < 0 or t < 0:
        raise ValueError('gamma and time must be nonnegative')
    if t == 0:
        return rho.copy()
    if gamma == 0:
        U=expm(-1j*H*t)
        return U@rho@U.conj().T
    L=np.sqrt(gamma/2)*(P[1]-P[2])
    LdL=L.conj().T@L
    I=E
    superop=(-1j*(np.kron(I,H)-np.kron(H.T,I))
             +np.kron(L.conj(),L)
             -.5*np.kron(I,LdL)
             -.5*np.kron(LdL.T,I))
    return (expm(superop*t)@rho.reshape(16,order='F')).reshape((4,4),order='F')


def noisy_final_rho(rho,H,t1,t2,gamma,eta=1,phi=0):
    r=lindblad_evolve(rho,H,t1,gamma)
    r=dephase(r,eta)
    v=phase_gate(phi)
    r=v@r@v.conj().T
    return lindblad_evolve(r,H,t2,gamma)


def decoherence_matrix(rho, H, t1, t2):
    u1, u2 = expm(-1j*H*t1), expm(-1j*H*t2)
    chains = [P[k]@u2@P[j]@u1 for k in range(4) for j in range(4)]
    return np.array([[np.trace(c@rho@other.conj().T) for other in chains]
                     for c in chains], dtype=complex)


def run_checks(outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    H = H_of(1, 0)
    control = [
        ('max_positive', np.pi/4, np.pi/4, 1, .5, .5),
        ('max_negative', np.pi/4, 3*np.pi/4, 0, .5, -.5),
        ('no_interference', np.pi/2, np.pi/4, .5, .5, 0),
        ('off_axis', np.pi/6, np.pi/3, 1, .625, .375),
    ]
    table = []
    max_error = 0.0
    for name, x, y, pc_expected, pd_expected, diff_expected in control:
        pc, pd = (target_p(RHO_A,H,x,y,eta=eta) for eta in [1,0])
        pa = resonant_probabilities(x,y)[0]
        max_error = max(max_error,abs(pc-pc_expected),abs(pd-pd_expected),
                        abs(pc-pd-diff_expected),abs(pc-pa))
        table.append([name, float(x), float(y), pc, pd, pc-pd])
    with (outdir/'control_points.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['case','x=g*t1','y=g*t2','p_coherent_b','p_measured_b','delta_p_b'])
        w.writerows(table)

    for y in np.linspace(0,np.pi,401):
        for eta in [0,.5,1]:
            p = target_p(RHO_A, H, np.pi/4,float(y),eta=eta)
            a = float(resonant_probabilities(np.pi/4,y,eta)[0])
            max_error=max(max_error, abs(p-a))

    ex=detuned_parameters()
    H=H_of(ex['g'],ex['delta'])
    D=decoherence_matrix(RHO_A,H,ex['t1'],ex['t2'])
    # final |a> and intermediate a,b
    d=D[5,6]
    measured=float(np.trace(D[4:8,4:8]).real)
    coherent=float(D[4:8,4:8].sum().real)
    p0=target_p(RHO_A,H,ex['t1'],ex['t2'],target=1,eta=1,phi=0)
    pm=target_p(RHO_A,H,ex['t1'],ex['t2'],target=1,eta=0,phi=0)
    phases=[0, np.pi, -np.pi/2, np.pi/2]
    phase_p=[target_p(RHO_A,H,ex['t1'],ex['t2'],target=1,phi=phi)
             for phi in phases]
    reconstructed=reconstruct_interference(*phase_p)
    phase_err=max(abs(float(phase_probability(phi,measured,d))-p)
                  for phi,p in zip(phases,phase_p))
    max_error=max(max_error,phase_err,abs(d-reconstructed),abs(coherent-p0),abs(pm-measured))

    # Random independent physical states: positivity, normalization, and exact
    # affine channel identity (no Monte Carlo randomness in final probabilities).
    rng=np.random.default_rng(20261122)
    for _ in range(60):
        X=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
        rho=X@X.conj().T/np.trace(X@X.conj().T)
        g=float(rng.uniform(.01,2.0))
        delta=float(rng.uniform(-1.5,1.5))
        t1=float(rng.uniform(.01,2.0))
        t2=float(rng.uniform(.01,2.0))
        eta=float(rng.uniform(0,1))
        H=H_of(g,delta)
        r=final_rho(rho,H,t1,t2,eta)
        p0=final_rho(rho,H,t1,t2,0)
        p1=final_rho(rho,H,t1,t2,1)
        max_error=max(max_error, abs(np.trace(r)-1),
                      np.max(np.abs(r-((1-eta)*p0+eta*p1))))
        if np.min(np.linalg.eigvalsh(r)) < -1e-10:
            raise AssertionError('Density matrix positivity failed')

    # Explicit superoperator check: for H=0 the active off-diagonal
    # matrix element decays at rate gamma, by construction.
    gamma, elapsed = 0.4, 0.7
    state=np.outer((E[:,1]+E[:,2])/np.sqrt(2),
                   (E[:,1]+E[:,2]).conj()/np.sqrt(2))
    noisy=lindblad_evolve(state,H_of(0,0),elapsed,gamma)
    dephasing_rate_error=abs(noisy[1,2]-0.5*np.exp(-gamma*elapsed))
    max_error=max(max_error,dephasing_rate_error)
    if max_error > 2e-10:
        raise AssertionError(f'Independent SciPy check failed: {max_error}')
    if abs(d.real) > 2e-10 or abs(d.imag-0.2311614730878187) > 2e-10:
        raise AssertionError(f'Detuned consistency benchmark changed: {d}')
    payload={
        'backend':'NumPy/SciPy (independent of QuTiP)',
        'scope':'internal numerical verification of standard quantum mechanics, not experiment',
        'maximum_absolute_error':float(max_error),
        'resonant_control_points':len(control),
        'random_initial_density_matrices':60,
        'lindblad_pure_dephasing_rate_error':float(dephasing_rate_error),
        'detuned':{
            **ex,'D_ab_real':float(d.real),'D_ab_imag':float(d.imag),
            'p_coherent_a':coherent, 'p_measured_a':measured,
            'max_offdiagonal_real':float(np.max(np.abs(np.real(D-np.diag(np.diag(D)))))),
            'max_offdiagonal_complex':float(np.max(np.abs(D-np.diag(np.diag(D))))),
            'phase_reconstruction_max_error':float(phase_err),
            'reconstructed_D_real':float(reconstructed.real),
            'reconstructed_D_imag':float(reconstructed.imag),
            'phase_probabilities':{'zero':phase_p[0], 'pi':phase_p[1],
                                   'minus_pi_over_2':phase_p[2], 'pi_over_2':phase_p[3]}
        }
    }
    (outdir/'verification.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir',type=Path,default=Path('reference_results'))
    args=parser.parse_args()
    print(json.dumps(run_checks(args.outdir),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
