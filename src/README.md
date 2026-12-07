# Quantum Histories: Two-Spin Interference

**Reproducible calculations in QuTiP and an independent NumPy/SciPy implementation.**

This repository studies interference between alternative intermediate histories of a two-spin system. It reproduces a November 2026 research manuscript and contains *exploratory* extensions: phase-controlled measurements, finite-shot simulation, and continuous Lindblad pure dephasing.

**Scientific status:** Numerical calculations within **standard quantum mechanics**. This repository does **not** establish a new physical interaction, an experimental discovery, or the novelty of a proposed measurement protocol. The manuscript is unpublished; no DOI is claimed.

## What the code does

- Reproduces coherent, nonselective-measurement, and partial-dephasing protocols from the manuscript.
- Computes the full 16 × 16 decoherence functional for closed dynamics.
- Checks weak consistency versus medium decoherence.
- Reproduces the detuned example with `Re(D) = 0` and `Im(D) ≠ 0`.
- Applies a controlled relative phase to make the imaginary contribution visible in a *modified measurement protocol*.
- Estimates a complex interference element from four phase settings, with simulated finite measurement counts.
- Investigates how an explicitly defined Lindblad pure-dephasing process changes phase contrast.
- Runs independent SciPy cross-checks and automated tests.

## Installation

Use **Python 3.11 or 3.12**. From the repository directory:

```bash
python -m venv .venv
```

Activate the virtual environment:

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe run.py --mode all --outdir results
```

**macOS / Linux**

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python run.py --mode all --outdir results
```

The `results/` directory is generated locally and excluded from Git.

For Russian step-by-step instructions, see [docs/START_RU.md](docs/START_RU.md).

## Run individual experiments

```bash
python run.py --mode paper   # reproduce manuscript sections 3-5
python run.py --mode phase   # controlled-phase reconstruction + finite shots
python run.py --mode noise   # Markovian pure dephasing (QuTiP mesolve)
python run.py --mode all     # all experiments
```

You can choose simulated counts and a fixed RNG seed:

```bash
python run.py --mode phase --shots 10000 --seed 2026
```

Independent reference, **without QuTiP**:

```bash
python reference/independent_scipy.py --outdir reference_results
```

## Model

Basis: `|00>`, `|01> = |a>`, `|10> = |b>`, `|11>`. Units: `ħ=1`.

```text
H = g (|a><b| + |b><a|) + (delta/2) (|a><a| - |b><b|)
E_eta(rho) = eta*rho + (1-eta)*sum_j(P_j rho P_j)
C_(k,j) = P_k U(t2) P_j U(t1)
D_(k,j),(l,m) = Tr[C_(k,j) rho0 C_(l,m)^dagger]
```

For `delta = 0`, `rho0 = |a><a|`, and `x = g t1`, `y = g t2`:

```text
P_b(coherent) = sin^2(x+y)
P_b(measured) = cos^2(x) sin^2(y) + sin^2(x) cos^2(y)
Delta P_b = 0.5 sin(2x) sin(2y)
P_b(eta) = P_b(measured) + eta*Delta P_b
```

For the paper's detuned example (`g=1`, `delta=1.5`), the independent reference obtains approximately:

```text
Re D_aa,ab       =  0
Im D_aa,ab       =  0.2311614731
P_a(coherent)    =  0.4760339943
P_a(measured)    =  0.4760339943
```

This is an example of **weak consistency without medium decoherence** and is *not* by itself a new theorem.

### Phase-controlled protocol

Apply `V(phi) = exp(i phi) |a><a| + |b><b| + P_perp` between the two intervals. For the two nonzero histories leading to a selected outcome:

```text
P(phi) = P_measured + 2 Re[exp(i phi)*D_ab]
Re D_ab = [P(0) - P(pi)]/4
Im D_ab = [P(-pi/2) - P(pi/2)]/4
```

The applied phase **changes the physical protocol**. This four-phase identity follows from ordinary interferometry and is not claimed to be new.

### Noise model

During each interval, `qutip.mesolve` evolves a Lindblad master equation with a collapse operator

```text
L = sqrt(gamma/2) (|a><a| - |b><b|)
```

For `g = 0`, this gives decay `rho_ab(t) = rho_ab(0)*exp(-gamma*t)`. The program distinguishes operational phase contrast under noise from the closed-system decoherence functional defined above. No relaxation, preparation errors, or hardware-specific calibration is assumed.

## Repository structure

```text
quantum_histories/
  model.py               # QuTiP physical model, phase gate, histories, Lindblad
  analytics.py           # analytic formulas (NumPy only)
  experiments.py         # runs, figures, CSV/JSON exports
reference/
  independent_scipy.py   # independent matrix-exponential implementation
reference_results/       # checked independent benchmark outputs
tests/
  test_reference.py      # tests independent of QuTiP
  test_qutip_model.py    # QuTiP physics and cross-backend checks
docs/
  START_RU.md            # Russian setup / GitHub instructions
  SCIENTIFIC_SCOPE.md    # interpretations, limitations, research agenda
.github/workflows/
  tests.yml              # CI on Python 3.11 and 3.12
run.py                   # main experiment entry point
requirements.txt
```

## Output files

- `results/paper/`: paper replication figures 1–3, grid data, control points, consistency diagnostics.
- `results/phase/`: phase scan figure 4, probabilities, four-phase shot counts and estimates.
- `results/noise/`: figure 5, Lindblad sweep and operational phase contrasts.
- `results/run_summary.json`: software versions and experiment summaries.
- `reference_results/`: independently generated baseline for reviewing exact-value claims.

## Verification status

- The **independent NumPy/SciPy** reference can be run without QuTiP and has numerical validation checks.
- The **QuTiP tests are included** and run in the GitHub Actions workflow once uploaded. An unexecuted CI test is not evidence that QuTiP has passed.
- Numerical agreement supports the implementation of the specified model; it does not experimentally validate the physical system or establish scientific originality.

## Manuscript and attribution

Corresponding source: *«Влияние альтернативных квантовых историй на вероятности последовательных спиновых переходов в двухчастичной системе»*, research manuscript dated **22 November 2026**. The article itself is **not included** to avoid uploading an unpublished draft unintentionally. Publication details and author contributions should be added only after confirmation by the authors.

No open-source license has been selected. If you decide to grant reuse rights, choose a license deliberately before publishing the repository.

## References

1. R. B. Griffiths, *Consistent histories and the interpretation of quantum mechanics*, J. Stat. Phys. **36**, 219–272 (1984). https://doi.org/10.1007/BF01015734
2. R. Omnès, *Consistent interpretations of quantum mechanics*, Rev. Mod. Phys. **64**, 339 (1992). https://doi.org/10.1103/RevModPhys.64.339
3. M. Gell-Mann and J. B. Hartle, *Classical equations for quantum systems*, Phys. Rev. D **47**, 3345 (1993). https://doi.org/10.1103/PhysRevD.47.3345
4. M. Schlosshauer, *Decoherence, the measurement problem, and interpretations of quantum mechanics*, Rev. Mod. Phys. **76**, 1267 (2005). https://doi.org/10.1103/RevModPhys.76.1267
5. [QuTiP documentation](https://qutip.org/docs/latest/) and [QuTiP installation guide](https://qutip.readthedocs.io/en/latest/installation.html).
