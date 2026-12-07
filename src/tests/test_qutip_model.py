"""QuTiP tests: run on a machine with QuTiP 5 installed.

No network service or experimental data is required.
"""
from __future__ import annotations
import math
import numpy as np
import pytest
import qutip as qt

from quantum_histories.analytics import (detuned_parameters, phase_probability,
                                         reconstruct_interference, resonant_probabilities)
from quantum_histories.model import (A, B, IDENTITY, KETS, PROJECTORS, RHO_A,
    channel_kraus, complete_dephasing, consistency_diagnostics,
    decoherence_functional, exchange_hamiltonian, history_probabilities,
    lindblad_collapse_operators, partial_dephasing, phase_gate, probability,
    probabilities, propagator, sequence, evolve)
from reference.independent_scipy import (
    H_of, final_rho as scipy_final_rho, noisy_final_rho as scipy_noisy_final_rho)

TOL=3e-10


@pytest.mark.parametrize('g,delta,t',[(1,0,.7),(1,1.5,2),(0,.8,1.6)])
def test_hermitian_hamiltonian_unitary_propagator(g,delta,t):
    H=exchange_hamiltonian(g,delta)
    U=propagator(H,t)
    assert (H-H.dag()).norm()<TOL
    assert (U.dag()*U-IDENTITY).norm()<TOL
    np.testing.assert_allclose(H.full(),H_of(g,delta),atol=TOL)


@pytest.mark.parametrize('eta',[0,.1,.5,.99,1])
def test_channel_is_cptp(eta):
    K=channel_kraus(eta)
    completeness=sum((k.dag()*k for k in K),start=0*IDENTITY)
    assert (completeness-IDENTITY).norm()<TOL
    state=qt.ket2dm((A+1j*B).unit())
    direct=partial_dephasing(state,eta)
    kraus=sum((k*state*k.dag() for k in K),start=0*state)
    assert (direct-kraus).norm()<TOL


def test_state_normalization_positivity():
    states=[RHO_A,B.proj(),qt.ket2dm((A+B).unit()),
            qt.ket2dm((A+1j*B).unit()),
            qt.ket2dm((KETS[0]+A+B+KETS[3]).unit())]
    for rho in states:
        for eta in [0,.5,1]:
            rho_f=sequence(rho,exchange_hamiltonian(1,.7),.6,1.4,eta=eta)
            probs=probabilities(rho_f)
            assert sum(probs)==pytest.approx(1,abs=TOL)
            assert min(probs)>=-TOL
            assert max(probs)<=1+TOL
            assert np.min(np.linalg.eigvalsh(rho_f.full()))>=-TOL


def test_resonant_grid():
    H=exchange_hamiltonian()
    for x in [0,math.pi/6,math.pi/4,math.pi/2,math.pi]:
        for y in np.linspace(0,math.pi,41):
            for eta in [0,.5,1]:
                p=probability(RHO_A,H,x,float(y),eta=eta)
                pred=resonant_probabilities(x,y,eta)[0]
                assert p==pytest.approx(float(pred),abs=TOL)


@pytest.mark.parametrize('x,y,pcoh,pmeas',[
    (math.pi/4,math.pi/4,1,.5),
    (math.pi/4,3*math.pi/4,0,.5),
    (math.pi/2,math.pi/4,.5,.5),
    (math.pi/6,math.pi/3,1,.625),
])
def test_paper_checkpoints(x,y,pcoh,pmeas):
    H=exchange_hamiltonian()
    assert probability(RHO_A,H,x,y,eta=1)==pytest.approx(pcoh,abs=TOL)
    assert probability(RHO_A,H,x,y,eta=0)==pytest.approx(pmeas,abs=TOL)


def test_bound_on_interference_contribution():
    for x in np.linspace(0,math.pi,30):
        for y in np.linspace(0,math.pi,30):
            diff=float(resonant_probabilities(x,y)[-1])
            assert abs(diff)<=.5+TOL


def test_decoherence_functional_reconstructs_both_protocols():
    rho=qt.ket2dm((A+1j*B).unit())
    for delta in [0,1.5]:
        H=exchange_hamiltonian(1,delta)
        D=decoherence_functional(rho,H,.7,1.3)
        np.testing.assert_allclose(D,D.conj().T,atol=TOL)
        assert np.trace(D).real==pytest.approx(1,abs=TOL)
        for k in range(4):
            reconstructed=history_probabilities(D,k)
            assert reconstructed['coherent']==pytest.approx(
                probability(rho,H,.7,1.3,target=k,eta=1),abs=TOL)
            assert reconstructed['measured']==pytest.approx(
                probability(rho,H,.7,1.3,target=k,eta=0),abs=TOL)


def test_detuned_weak_consistency_not_medium():
    ex=detuned_parameters()
    H=exchange_hamiltonian(ex['g'],ex['delta'])
    D=decoherence_functional(RHO_A,H,ex['t1'],ex['t2'])
    consistency=consistency_diagnostics(D)
    assert consistency['weak_consistency']
    assert not consistency['medium_decoherence']
    assert D[5,6].real==pytest.approx(0,abs=TOL)
    assert D[5,6].imag==pytest.approx(.2311614730878187,abs=TOL)
    reconstructed=history_probabilities(D,1)
    assert reconstructed['coherent']==pytest.approx(.4760339943342776,abs=TOL)
    assert reconstructed['measured']==pytest.approx(.4760339943342776,abs=TOL)


def test_resonant_weak_consistency_matches_medium_for_selected_family():
    H=exchange_hamiltonian(1,0)
    for x,y in [(math.pi/2,math.pi/4),(math.pi/4,math.pi/2),(0,.7)]:
        diag=consistency_diagnostics(decoherence_functional(RHO_A,H,x,y))
        assert diag['weak_consistency'] and diag['medium_decoherence']


def test_controlled_phase_matches_decoherence_functional():
    ex=detuned_parameters()
    H=exchange_hamiltonian(ex['g'],ex['delta'])
    D=decoherence_functional(RHO_A,H,ex['t1'],ex['t2'])
    baseline=history_probabilities(D,1)['measured']
    vals=[]
    for phi in [0,math.pi,-math.pi/2,math.pi/2]:
        unitary=phase_gate(phi)
        assert (unitary.dag()*unitary-IDENTITY).norm()<TOL
        p=probability(RHO_A,H,ex['t1'],ex['t2'],target=1,phi=phi)
        assert p==pytest.approx(float(phase_probability(phi,baseline,D[5,6])),abs=TOL)
        vals.append(p)
    assert reconstruct_interference(*vals)==pytest.approx(D[5,6],abs=TOL)


def test_lindblad_zero_gamma_equals_unitary():
    H=exchange_hamiltonian(1,.7)
    for phi in [0,.8]:
        a=probability(RHO_A,H,.4,.7,target=1,phi=phi,gamma=0)
        b=scipy_final_rho(RHO_A.full(),H.full(),.4,.7,phi=phi)[1,1].real
        assert a==pytest.approx(b,abs=TOL)


def test_lindblad_pure_dephasing_rate_convention():
    gamma=.4
    rho=(A+B).unit().proj()
    out=evolve(rho,exchange_hamiltonian(0,0),.7,gamma=gamma)
    expected=.5*math.exp(-gamma*.7)
    assert out.full()[1,2].real==pytest.approx(expected,abs=4e-6)
    assert out.tr().real==pytest.approx(1,abs=1e-7)


def test_phase_interference_under_noise_is_physical():
    H=exchange_hamiltonian(1,1.5)
    ex=detuned_parameters()
    for gamma in [0,.1,.5]:
        for phi in [0,math.pi/2,-math.pi/2]:
            result=sequence(RHO_A,H,ex['t1'],ex['t2'],gamma=gamma,phi=phi)
            p=probabilities(result)
            assert sum(p)==pytest.approx(1,abs=1e-6)
            assert min(p)>=-1e-7 and max(p)<=1+1e-7


@pytest.mark.parametrize('eta',[0,.25,.5,.9,1])
def test_partial_dephasing_affine(eta):
    H=exchange_hamiltonian(1,.75)
    rho=qt.ket2dm((A+1j*B).unit())
    p=probabilities(sequence(rho,H,.4,.9,eta=eta))
    p0=probabilities(sequence(rho,H,.4,.9,eta=0))
    p1=probabilities(sequence(rho,H,.4,.9,eta=1))
    np.testing.assert_allclose(p, (1-eta)*p0+eta*p1,atol=TOL)


def test_lindblad_against_independent_liouvillian():
    H=exchange_hamiltonian(1,1.5)
    rho=qt.ket2dm((A+1j*B).unit())
    for gamma in [.03,.2,.9]:
        q=sequence(rho,H,.4,.7,gamma=gamma,eta=.65,phi=.4)
        s=scipy_noisy_final_rho(rho.full(),H.full(),.4,.7,gamma,
                                eta=.65,phi=.4)
        np.testing.assert_allclose(q.full(),s,atol=5e-6,rtol=0)
