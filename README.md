# HSP Seizure Dynamics

Computational neuroscience project studying the link between **Homeostatic Synaptic Plasticity (HSP)** and cyclic seizure dynamics, with a focus on the trade-off between seizure susceptibility and encephalopathy — quantified via **Information Processing Capacity (IPC)**.

The model is a conductance-based E/I leaky integrate-and-fire network (Brian2) where HSP acts as a slow homeostatic rule on AMPA/GABA synaptic conductances, driven by stochastic Poisson input.

---

## Repository structure

```
hsp-seizure-dynamics/
├── hsp_metrics.py       # Core Brian2 model, run utilities, LZc / multi-information
├── hsp_capacity.py      # IPC measurement (LZc, Fisher information, phase-resolved)
├── hsp_robustness.py    # Parameter sweeps and robustness analysis
├── HSP_Phase.py         # Phase-resolved IPC across the seizure cycle
├── plot_utils.py        # Shared plotting helpers
├── notebooks/           # Simulations and analyses
├── data/                # Saved network state (see below)
└── figures/             # Output figures
```

## Key notebooks

| Notebook | Description |
|---|---|
| `Traj_Stoch_inp.ipynb` | Stochastic-input trajectories, phase-resolved IPC |
| `Trajectories.ipynb` | Phase-plane trajectories under HSP |
| `clean_larger_network.ipynb` | Main E/I network simulation |
| `clean_simu_simple.ipynb` | Minimal clean simulation |
| `sanity_check_HSP.ipynb` | HSP convergence and unit checks |
| `benzo_simu.ipynb` | Benzodiazepine drug effect |
| `penumbra_stim.ipynb` | Penumbra stimulation protocol |
| `typeItypeII.ipynb` | Type I / Type II seizure regimes |
| `IBI-DT_failure.ipynb` | IBI-DT phenotyping failure modes in the model |
| `training_STDP_then_HSP.ipynb` | Sequential STDP → HSP learning |

## Network snapshot (`baseline_2hz.bri`)

All simulations restore from a pre-converged network state (`data/baseline_2hz.bri`, ~160 MB) saved after the HSP rule has settled at 2 Hz target firing rate. This file is not tracked in git due to its size. To regenerate it, run the **build network** cell in `notebooks/Traj_Stoch_inp.ipynb`:

```python
net.store('baseline', filename='baseline_2hz.bri')
```

Place the output at `data/baseline_2hz.bri` relative to the repo root.

## Requirements

```
brian2
numpy
scipy
matplotlib
```
