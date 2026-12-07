"""Tests that run with only NumPy/SciPy/pytest (without QuTiP)."""
from __future__ import annotations
import math
import numpy as np
import pytest
from quantum_histories.analytics import (detuned_parameters, phase_probability,
                                         reconstruct_interference, resonant_probabilities)
from reference.independent_scipy import (RHO_A, H_of, decoherence_matrix,
                                         final_rho, run_checks, target_p)


def test_resonant_control_points():
    H=H_of(1,0)
    for x,y,expected in [(math.pi/4,math.pi/4,.5),
                         (math.pi/4,3*math.pi/4,-.5),
                         (math.pi/2,math.pi/4,0)]:
        pc=target_p(RHO_A,H,x,y,eta=1)
        pd=target_p(RHO_A,H,x,y,eta=0)
        assert pc-pd == pytest.approx(expected,abs=1e-12)
        assert pc == pytest.approx(float(resonant_probabilities(x,y)[1]),abs=1e-12)


def test_phase_interferometry_independent():
    p=detuned_parameters()
    H=H_of(p['g'],p['delta'])
    D=decoherence_matrix(RHO_A,H,p['t1'],p['t2'])
    d=D[5,6]
    base=float(np.trace(D[4:8,4:8]).real)
    phases=[0,math.pi,-math.pi/2,math.pi/2]
    measured=[]
    for phi in phases:
        prob=target_p(RHO_A,H,p['t1'],p['t2'],target=1,phi=phi)
        measured.append(prob)
        assert prob == pytest.approx(float(phase_probability(phi,base,d)),abs=1e-12)
    assert reconstruct_interference(*measured) == pytest.approx(d,abs=1e-12)
    assert d.real == pytest.approx(0,abs=1e-12)
    assert d.imag == pytest.approx(.2311614730878187,abs=1e-12)


def test_random_density_matrix_reference(tmp_path):
    result=run_checks(tmp_path)
    assert result['maximum_absolute_error'] < 2e-10
    assert result['random_initial_density_matrices']==60
    assert (tmp_path/'verification.json').is_file()


def test_phase_curve_within_probability_bounds():
    p=detuned_parameters()
    D=decoherence_matrix(RHO_A,H_of(p['g'],p['delta']),p['t1'],p['t2'])
    base=float(np.trace(D[4:8,4:8]).real)
    prediction=phase_probability(np.linspace(-math.pi,math.pi,500),base,D[5,6])
    assert np.min(prediction)>=-1e-12
    assert np.max(prediction)<=1+1e-12
