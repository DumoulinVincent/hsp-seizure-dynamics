# HSP Seizure Dynamics

**Computational neuroscience | Spiking network model | Information theory | Epilepsy**

---

## Scientific question

Homeostatic Synaptic Plasticity (HSP) is a slow negative-feedback rule that keeps neuronal firing near a target rate by up- or down-scaling synaptic conductances. In a balanced E/I network, this rule creates a limit cycle: when input drive pushes firing too high, HSP suppresses excitatory gain until the network eventually seizes, after which firing collapses and HSP ramps gain back up — generating cyclic, self-sustained seizure dynamics without any exogenous trigger.

The central question is: **can we quantify the cost this cycle imposes on the brain's ability to process information, and does anti-seizure treatment reduce that cost or simply trade one failure mode for another?**

Both failure modes collapse network complexity in opposite ways:
- **Seizure / ictal burst** → hypersynchrony → stereotyped activity → low complexity
- **Drug-induced suppression** → reduced firing → low entropy → low complexity
- **Healthy interictal** → structured yet variable → complexity peaks

This project uses **Information Processing Capacity (IPC)** from reservoir-computing theory to quantify this trade-off across input regimes, drug conditions, and phases of the HSP cycle.

---

## Model

Conductance-based leaky integrate-and-fire E/I network (Brian2), 400 E + 100 I neurons, driven by stochastic Poisson input at a controlled rate. HSP acts on AMPA and GABA conductance scaling factors (`k_AMPA`, `k_GABA`) with a 100-second time constant, targeting 2 Hz mean E-population firing. The network is saved after HSP convergence (`baseline_2hz.bri`) and all experiments restore from this state.

```
dv/dt = (-g_m(v-V_L) - g_AMPA_ext*s_ext*(v-V_E) - g_AMPA_rec*k_AMPA*s_rec*(v-V_E)
          - g_GABA*k_GABA*s_inh*(v-V_I)) / C_m

dk_AMPA/dt = (target_rate - r_avg) / tau_HSP      # HSP rule
```

Drug conditions:
- **Benzodiazepine**: locks `k_GABA` above baseline, preventing HSP downscaling of inhibition
- **Na⁺ channel blocker**: raises firing threshold + extends refractory period

---

## Capacity metrics

| Metric | What it captures | Module |
|--------|-----------------|--------|
| **LZc** (Lempel-Ziv complexity) | Bounded differentiation — collapses at both seizure and suppression, peaks in healthy interictal | `hsp_metrics.py` |
| **Multi-information** | Integration — how much neurons fire together above chance | `hsp_metrics.py` |
| **IPC** (linear + degree-2 nonlinear) | Task-based input-processing capacity via ridge readout on E-population state | `hsp_capacity.py` |
| **Phase-resolved IPC** | IPC snapshots at post-ictal / mid / pre-ictal phases of the HSP cycle | `HSP_Phase.py` |

IPC follows the reservoir-computing framework (Jaeger 2002; Dambre et al. 2012 *Sci Rep*). LZc follows the PCI/anaesthesia-depth literature. Surrogate thresholding corrects for the noise floor at each step.

---

## Repository structure

```
hsp-seizure-dynamics/
├── hsp_metrics.py        # Brian2 model, LZc, multi-information, TSE complexity, seizure burden
├── hsp_capacity.py       # IPC (linear + nonlinear) via ridge readout
├── hsp_robustness.py     # Seed averaging, rate-control residualisation, condition comparison
├── HSP_Phase.py          # Phase-resolved IPC and drug-intervention ranking
├── plot_utils.py         # Shared plotting helpers
├── notebooks/            # Simulations and analyses (see table below)
├── data/                 # Network snapshots (see below)
└── figures/              # Output figures
```

---

## Key notebooks

| Notebook | Description |
|----------|-------------|
| `clean_larger_network.ipynb` | Main E/I network build and HSP convergence |
| `clean_simu_simple.ipynb` | Minimal working simulation (entry point) |
| `Traj_Stoch_inp.ipynb` | Stochastic-input trajectories + phase-resolved IPC |
| `Trajectories.ipynb` | Phase-plane trajectories under HSP |
| `sanity_check_HSP.ipynb` | HSP convergence diagnostics and unit checks |
| `benzo_simu.ipynb` | Benzodiazepine effect on complexity and seizure burden |
| `penumbra_stim.ipynb` | Penumbra stimulation protocol (scotoma model) |
| `typeItypeII.ipynb` | Type I / Type II seizure regime characterisation |
| `IBI-DT_failure.ipynb` | Why inter-burst interval phenotyping fails at cycle boundaries |
| `training_STDP_then_HSP.ipynb` | Sequential STDP → HSP: does prior structure survive homeostasis? |
| `Phase_plane.ipynb` / `phase_plane2.ipynb` | E/I nullcline analysis across HSP states |
| `Simu_b2_v3.ipynb` / `Simu_b2_HS_HL*.ipynb` | Full sweep: input frequency × drug condition |

---

## Network snapshot

All simulations restore from `data/baseline_2hz.bri` (~160 MB), a Brian2 state snapshot of the network after HSP has converged to 2 Hz. This file is not tracked in git due to its size. To regenerate it, run the **build network** section in `notebooks/Traj_Stoch_inp.ipynb`:

```python
net.store('baseline', filename='data/baseline_2hz.bri')
```

---

## Requirements

```
brian2 >= 2.5
numpy
scipy
matplotlib
```

---

## References

- Jaeger H. (2002). *Short term memory in echo state networks.* GMD Report 152.
- Dambre J. et al. (2012). *Information processing capacity of dynamical systems.* Sci Rep 2:514.
- Turrigiano G.G. (2008). *The self-tuning neuron: synaptic scaling of excitatory synapses.* Cell 135.
