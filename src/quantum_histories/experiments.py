"""Deterministic paper replication and exploratory phase/noise experiments.

Outputs are not a claim of scientific novelty or of experimental validation.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import qutip as qt

from . import __version__
from .analytics import (detuned_parameters, phase_probability,
                        reconstruct_interference, resonant_probabilities,
                        theoretical_shot_uncertainty)
from .model import (RHO_A, consistency_diagnostics, decoherence_functional,
                    exchange_hamiltonian, history_probabilities, probability)


def write_csv(path: Path, fields: list[str], rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def _matplotlib():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def reproduce_paper(outdir: Path) -> dict:
    """Paper sections 3--5: unitary, dephasing channel, and detuned example."""
    outdir.mkdir(parents=True, exist_ok=True)
    plt=_matplotlib()
    H=exchange_hamiltonian()
    x=math.pi/4
    y_values=np.linspace(0,math.pi,401)
    rows=[]
    worst=0.0
    fig,ax=plt.subplots(figsize=(7.1,4.4))
    for eta,label in [(1,'Coherent, eta=1'),(.5,'Partial dephasing, eta=0.5'),
                      (0,'Nonselective measurement, eta=0')]:
        vals=[]
        for y in y_values:
            p=probability(RHO_A,H,x,float(y),eta=eta)
            analytical=float(resonant_probabilities(x,y,eta)[0])
            err=abs(p-analytical)
            worst=max(worst,err)
            vals.append(p)
            rows.append([x,float(y),eta,p,analytical,err])
        ax.plot(y_values,vals,label=label)
    ax.set(xlabel=r'$gt_2$',ylabel=r'$P(|b\rangle)$',ylim=(-.02,1.02),
           title=r'Final probability, $gt_1=\pi/4$')
    ax.legend(fontsize=8);ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(outdir/'figure1_probabilities.png',dpi=180);plt.close(fig)
    write_csv(outdir/'paper_grid_401.csv',
              ['g*t1','g*t2','eta','qutip_p_b','analytic_p_b','abs_error'],rows)

    eta_grid=np.linspace(0,1,101)
    measured=probability(RHO_A,H,x,x,eta=0)
    vals=[probability(RHO_A,H,x,x,eta=float(eta)) for eta in eta_grid]
    fig,ax=plt.subplots(figsize=(7.1,4.4))
    ax.plot(eta_grid,vals,label=r'$P_b(\eta)$')
    ax.plot(eta_grid,np.asarray(vals)-measured,'--',label=r'$P_b(\eta)-P_b(0)$')
    ax.set(xlabel=r'Retained coherence $\eta$',ylabel='Probability / difference',
           title='Partial dephasing, two intervals')
    ax.legend();ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(outdir/'figure2_eta.png',dpi=180);plt.close(fig)

    grid=np.linspace(0,math.pi,241)
    delta_p=np.asarray(resonant_probabilities(grid[:,None],grid[None,:])[-1])
    fig,ax=plt.subplots(figsize=(6,5))
    im=ax.imshow(delta_p,origin='lower',extent=(0,math.pi,0,math.pi),
                 vmin=-.5,vmax=.5,cmap='coolwarm',aspect='equal')
    ax.set(xlabel=r'$gt_2$',ylabel=r'$gt_1$',title='Analytical interference contribution')
    fig.colorbar(im,ax=ax,label=r'$\Delta P_b$');fig.tight_layout()
    fig.savefig(outdir/'figure3_analytical_map.png',dpi=180);plt.close(fig)

    checkpoints=[('maximum_positive', math.pi/4,math.pi/4),
                 ('maximum_negative',math.pi/4,3*math.pi/4),
                 ('interference_zero',math.pi/2,math.pi/4),
                 ('off_axis',math.pi/6,math.pi/3)]
    control=[]
    for name,t1,t2 in checkpoints:
        pc=probability(RHO_A,H,t1,t2,eta=1)
        pd=probability(RHO_A,H,t1,t2,eta=0)
        control.append([name,t1,t2,pc,pd,pc-pd])
    write_csv(outdir/'control_points.csv',
              ['case','g*t1','g*t2','p_coherent_b','p_measured_b','delta_p_b'],control)

    ex=detuned_parameters()
    Hd=exchange_hamiltonian(ex['g'],ex['delta'])
    D=decoherence_functional(RHO_A,Hd,ex['t1'],ex['t2'])
    scores=consistency_diagnostics(D)
    p=history_probabilities(D,final_outcome=1)
    summary={'max_abs_error_401x3':float(worst),
             'detuned_parameters':ex,
             'D_final_a_inter_a_vs_b':{'real':float(D[5,6].real),
                                       'imag':float(D[5,6].imag)},
             'detuned_a_probabilities':p,
             'consistency':scores}
    (outdir/'paper_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return summary


def phase_experiment(outdir: Path, *, shots: int=10000, seed: int=2026) -> dict:
    """A *separate* physical protocol with an applied relative phase.

    The four-phase reconstruction identity is standard interferometry;
    it is used here as a verification exercise, not presented as new.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    plt=_matplotlib()
    ex=detuned_parameters()
    H=exchange_hamiltonian(ex['g'],ex['delta'])
    t1,t2=ex['t1'],ex['t2']
    D=decoherence_functional(RHO_A,H,t1,t2)
    cross=D[5,6]
    baseline=history_probabilities(D,1)['measured']
    phi_grid=np.linspace(-math.pi,math.pi,241)
    rows=[]
    worst=0.0
    for phi in phi_grid:
        pq=probability(RHO_A,H,t1,t2,target=1,phi=float(phi))
        pa=float(phase_probability(phi,baseline,cross))
        worst=max(worst,abs(pq-pa))
        rows.append([float(phi),pq,pa,baseline,abs(pq-pa)])
    write_csv(outdir/'phase_scan.csv',
              ['phi_rad','qutip_p_a','analytical_p_a','dephased_p_a','abs_error'],rows)

    fig,ax=plt.subplots(figsize=(7.2,4.5))
    ax.plot(phi_grid,[row[1] for row in rows],label='Phase-controlled coherent protocol')
    ax.axhline(baseline,linestyle='--',label='Intermediate nonselective measurement')
    ax.set(xlabel=r'Applied phase $\phi$ (rad)',ylabel=r'$P(|a\rangle)$',
           ylim=(-.02,1.02),title='Detuned example: hidden imaginary interference')
    ax.legend(fontsize=8);ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(outdir/'figure4_phase_scan.png',dpi=180);plt.close(fig)

    phases=[0,math.pi,-math.pi/2,math.pi/2]
    pvals=[probability(RHO_A,H,t1,t2,target=1,phi=phi) for phi in phases]
    reconstructed=reconstruct_interference(*pvals)
    rng=np.random.default_rng(seed)
    counts=[int(rng.binomial(shots,p)) for p in pvals]
    empirical=[c/shots for c in counts]
    estimate=reconstruct_interference(*empirical)
    sigma_re=theoretical_shot_uncertainty(pvals[0],pvals[1],shots)
    sigma_im=theoretical_shot_uncertainty(pvals[2],pvals[3],shots)
    write_csv(outdir/'four_phase_counts.csv',
              ['phi_rad','true_p_a','observed_count','shots','frequency'],
              [[phi,p,c,shots,c/shots] for phi,p,c in zip(phases,pvals,counts)])
    summary={'D_real':float(cross.real),'D_imag':float(cross.imag),
             'phase_scan_max_abs_error':worst,
             'four_phase_exact_reconstruction':{'real':float(reconstructed.real),
                                                'imag':float(reconstructed.imag)},
             'finite_shot_example':{
                 'shots_per_phase':shots,'random_seed':seed,
                 'reconstructed_D_real':float(estimate.real),
                 'reconstructed_D_imag':float(estimate.imag),
                 'theoretical_sigma_real':sigma_re,
                 'theoretical_sigma_imag':sigma_im},
             'note':'The 4-phase identity is established interferometric physics.'}
    (outdir/'phase_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return summary


def lindblad_noise_study(outdir: Path) -> dict:
    """Exploratory Markovian pure dephasing on both time intervals.

    Compute phase contrast, not a closed-system history functional for gamma>0.
    gamma is the decay rate of rho_ab *from the chosen Lindblad operator*.
    """
    outdir.mkdir(parents=True,exist_ok=True)
    plt=_matplotlib()
    ex=detuned_parameters()
    H=exchange_hamiltonian(ex['g'],ex['delta'])
    gammas=np.array([0,.01,.025,.05,.1,.2,.4,.8,1.5])
    rows=[]
    for gamma in gammas:
        p0=probability(RHO_A,H,ex['t1'],ex['t2'],target=1,phi=0,gamma=float(gamma))
        ppi=probability(RHO_A,H,ex['t1'],ex['t2'],target=1,phi=math.pi,gamma=float(gamma))
        pm=probability(RHO_A,H,ex['t1'],ex['t2'],target=1,phi=-math.pi/2,gamma=float(gamma))
        pp=probability(RHO_A,H,ex['t1'],ex['t2'],target=1,phi=math.pi/2,gamma=float(gamma))
        d_est=reconstruct_interference(p0,ppi,pm,pp)
        baseline=probability(RHO_A,H,ex['t1'],ex['t2'],target=1,
                             eta=0,gamma=float(gamma))
        rows.append([float(gamma),p0,ppi,pm,pp,baseline,
                     float(d_est.real),float(d_est.imag),
                     float(2*abs(d_est))])
    write_csv(outdir/'lindblad_noise.csv',
              ['gamma','p_phi_0','p_phi_pi','p_phi_minus_pi_over_2',
               'p_phi_pi_over_2','p_nonselective','phase_D_re',
               'phase_D_im','contrast_amplitude'],rows)
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.plot(gammas,[r[7] for r in rows],marker='o',label='Phase-estimated Im(D)-like contrast')
    ax.plot(gammas,[r[6] for r in rows],marker='s',label='Phase-estimated Re(D)-like contrast')
    ax.set(xlabel=r'Pure-dephasing rate $\gamma$ (angular-frequency units)',
           ylabel='Phase-difference estimator',
           title='Lindblad dephasing: phase response (exploratory)')
    ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(outdir/'figure5_lindblad_noise.png',dpi=180);plt.close(fig)
    summary={'gamma_values':gammas.tolist(),
             'imag_phase_estimate_zero_gamma':rows[0][7],
             'imag_phase_estimate_max_gamma':rows[-1][7],
             'note':'For gamma>0 phase estimator is operational; it is not the closed-history D matrix.'}
    (outdir/'noise_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return summary


def execute(mode: str, outdir: Path, shots: int=10000, seed: int=2026) -> dict:
    if mode not in {'all','paper','phase','noise'}:
        raise ValueError(f'Unknown mode: {mode}')
    outdir.mkdir(parents=True,exist_ok=True)
    report={'software':{'qutip':qt.__version__, 'numpy':np.__version__,
                        'package':__version__},
            'scope':'Theory and numerical simulations; no experimental confirmation.'}
    if mode in {'all','paper'}:
        report['paper']=reproduce_paper(outdir/'paper')
    if mode in {'all','phase'}:
        report['phase']=phase_experiment(outdir/'phase',shots=shots,seed=seed)
    if mode in {'all','noise'}:
        report['noise']=lindblad_noise_study(outdir/'noise')
    (outdir/'run_summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report
