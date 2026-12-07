# Quantum Histories

**Effect of interference between alternative quantum histories on spin-transition probabilities in a two-particle system**

Aleksandr Jegorov, Elina Oksenenko  
Russian State Hydrometeorological University, St. Petersburg, Russia

## About the research

This project investigates how interference between alternative intermediate quantum histories affects spin-transition probabilities in an exchange-coupled two-particle system.

We compare coherent evolution with evolution under intermediate measurement and dephasing. We also examine how a controlled phase pulse can reveal interference that is not apparent from the final transition probability alone.

## Main results

- Analytical expressions were obtained for the spin-transition probabilities and their interference contribution.
- Conditions for full phase contrast were derived.
- Numerical optimisation in a Lindblad model indicated that pure dephasing preserved the symmetry of the optimal exchange times, whereas irreversible population transfer broke it.

These results are based on analytical calculations and numerical simulations within standard quantum mechanics, not laboratory measurements.

## Repository

The code uses Python, QuTiP, NumPy and SciPy. It includes simulations of coherent evolution, intermediate measurements, phase control and pure dephasing, as well as an independent SciPy reference calculation.

To run the simulations with Python 3.11 or 3.12:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python run.py --mode all
```

Further instructions are available in [START.md](START.md).

## Author contributions

**Aleksandr Jegorov:** theoretical formulation, analytical treatment of phase-controlled interference, and physical interpretation.

**Elina Oksenenko:** computational study, analysis of model parameters and decoherence, and presentation of numerical results.

Both authors contributed to the manuscript. Simulation scripts were generated using ChatGPT.

## Publication

- Conference: InfoGeo, 2026
- Status: presented at the conference; publication pending
- Publication link: not yet available
- DOI: not yet available
