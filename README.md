# Run-level validation and permutation testing of impedance calibrations

Code for the simulations, the calculations and the data processing of the paper "Run-level validation and permutation testing of impedance calibrations: simulation and a case study in artificial sweat".

A calibration feature that is selected from thousands of ratios and differences often gives a straight line through the level means by chance. The code computes the largest within-run R2 over all features and compares it with the same search on labels permuted inside each run. It also computes a limit of detection (LOD) from runs that took no part in the search.

**The measured spectra are not included.** They are available from the corresponding authors on reasonable request. A generator of synthetic data with the same layout is provided, so every script can be run without them. The published spectra used as controls can be downloaded from their repositories (see below).

## Test your own calibration

The folder `tools` needs only Python 3.9 or later, NumPy and SciPy.

```
cd tools
python example.py                              # synthetic example, writes example_data.csv
python within_run.py example_data.csv          # within-run test of a table
python within_run.py --threshold 5 6           # reference values for 5 runs and 6 levels
python lod_after_search.py example_data.csv    # in-sample ("apparent"), chance and run-held-out LOD
python raman_example.py ILSdata.csv P01 "cAg@785" 5
```

The table has the columns `run` and `concentration` and one column per channel, with one row per specimen. Average repeated sweeps first. `threshold_table.csv` lists reference values for 2-20 runs and 3-12 levels.

## Analyses of the paper

The folder `src` was used with Python 3.11 and the packages in `requirements.txt`. The simulations search 1,312,500 features and are meant for a GPU (up to about 12 GB of memory); they also run on a CPU, slowly. Random numbers differ between CPU and GPU.

```
pip install -r requirements.txt
python src/make_synthetic_data.py     # or put your own sweeps.csv into data/ and run read_sweeps.py
python src/quality_control.py
python src/circuit_fit.py
python src/candidate_features.py      # writes a file of about 1 GB
```

Input is read from `data/` and results are written to `results/`. The environment variables `EIS_DATA` and `EIS_RESULTS` set other folders. The simulations take the mean spectrum, the noise and the circuit parameters from the data in `data/`, so with the synthetic data their results differ from the paper.

| Script | Content |
|---|---|
| **Data processing** | |
| `read_sweeps.py` | reads the exported sweeps |
| `quality_control.py` | 10 Hz screen, duplicates, Kramers-Kronig test |
| `circuit_fit.py` | equivalent circuit of every sweep, six features per droplet |
| `candidate_features.py` | the 1,312,500 candidate features |
| **Hormone data** | |
| `ratio_calibration.py` | fixed two-frequency ratios, in sample and on held-out runs |
| `ratio_search.py` | LOD-ranked search with held-out runs |
| `within_run_hormones.py` | within-run test and the seven secondary analyses |
| `detection.py` | detection, quantification and mixtures from circuit features |
| **Simulations** | |
| `chance_level.py` | chance of a high level-mean R2 |
| `noise_calibration.py` | choice of the smooth noise model |
| `power_by_runs.py` | power against the number of runs |
| `compare_tests.py`, `circuit_projection.py` | within-run test and multivariate tests |
| `power_by_type.py` | power by type and size of the change |
| `design_simulations.py` | response shape, levels, runs, measuring order, smallest change |
| `search_size.py` | effect of the number of candidates |
| `lod_simulation.py`, `check_lod_formula.py` | LOD after a search |
| **Measured spectra with a known relation** | |
| `sweep_control.py`, `sweep_lod.py` | time order of the sweeps of a droplet |
| `read_cambridge.py`, `published_impedance.py`, `salts_strict.py` | published impedance spectra |
| `conductivity_power.py`, `glucose_sensitivity.py` | simulated conductivity changes in these spectra |
| `raman.py`, `raman_strict.py`, `published_lod.py` | published Raman calibrations; LOD on published spectra |

The other files in `src` are modules: `model.py` and `noise_and_tests.py` (noise models and tests), `engine.py`, `fast.py` and `within_run_stats.py` (search), `lod.py`, `sim_tools.py`, `conductivity_change.py` and `config.py`. The usage of each script is given at its top.

### Names in the code

- `COR`, `NPE`, `EPI`, `MIX`: cortisol, norepinephrine, epinephrine, mixtures. `C0`-`C5`: levels from the blank to the highest.
- Noise models: `N1` empirical, `N3` smooth, `N4` measured droplets with permuted order. `N2` was used for development only.
- `T1`: largest within-run R2. `T3`: largest level-mean R2. `RHO`, `rho`: prediction of held-out runs.
- `g`: size of a simulated change; `g = 1` and `g = 2` are changes of |Z| of 2.1% and 4.2% in the paper.
- `logQ`, `n`, `R0`, `C1`: change in a circuit parameter. `bump3k`, `bump1M`: change in a band at 3 kHz or 1 MHz.

### Not included

The measured data, the figures, and the comparison of partial least squares and ridge regression on the full spectrum.

## Published data

- Impedance spectra of Wade and Kar-Narayan, https://doi.org/10.17863/CAM.115876 (CC BY 4.0): `anion_comparison.zip` and `nonionic_contaminants.zip`.
- Raman spectra of the interlaboratory study of Fornasaro et al., https://doi.org/10.5281/zenodo.3572359 (CC BY 4.0): `ILSdata.csv`.

## Limits

- A run is a set of freshly prepared solutions measured in its own session. If runs share solutions, the same permutation must be used for all of them (`--shared` in `tools`).
- The test cannot separate concentration from measuring order. Measure the levels in random order.
- The planning value helps to choose the number of runs. Use the permutation p for the decision.
- A significant result describes the measured runs. Prediction of new runs needs held-out runs.
