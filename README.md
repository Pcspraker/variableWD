# variableWD

**An automated Python pipeline for time-series analysis of pulsating white dwarfs with TESS.**

variableWD was developed for my undergraduate senior thesis, *A Space Symphony: On the Variability and Modes of White Dwarf Subjects* (University of North Georgia, 2026), to study why ZZ Ceti (DAV) white dwarfs stop pulsating at the cool (red) edge of the instability strip. It takes a list of white dwarf candidates from Gaia DR3, downloads and cleans their TESS photometry sector by sector, extracts pulsation frequencies, and measures how stable each pulsation mode is over time.

## What it does

1. **Target selection.** Queries Gaia DR3 for hydrogen-atmosphere (DA) white dwarfs in the ZZ Ceti instability strip (default 10,500 K ≤ Teff ≤ 13,000 K, 7.5 ≤ log g ≤ 9.0) and cross-matches them with the TESS Input Catalog, keeping only targets with short-cadence data and low crowding.
2. **Download.** Retrieves TESS target pixel files with [Lightkurve](https://docs.lightkurve.org/), keeping each sector separate.
3. **Cleaning.** Applies quality masks, normalization, sigma clipping, flattening, and a crowding correction.
4. **Pre-whitening.** Removes significant signals from each light curve with pywhiten (Gingras 2023).
5. **Peak extraction.** Computes Lomb-Scargle amplitude periodograms for each sector between 20 and 432 c/day and iteratively extracts frequencies with SNR ≥ 4 from the sector with the strongest signal.
6. **Characterization.** Measures the dominant frequency, amplitude-weighted mean frequency, peak width (FWHM), and high-frequency amplitude for each star.
7. **Phase coherence.** Fits the dominant mode in each TESS sector and tracks its phase across sectors months to years apart. The resultant length R = |⟨e^{iφ}⟩| equals 1 for a perfectly stable mode and approaches 0 for a disrupted one.
8. **Population trends.** Fits weighted linear regressions of each diagnostic against effective temperature, with bootstrap uncertainties, and estimates the sample size needed for each trend to reach significance.

Processed stars are saved to disk as compressed `.npz` files, so long runs can be stopped and restarted without reprocessing completed targets.

## Repository layout

```
variableWD/
├── variableWD/
│   ├── analysis.py      # target search, download, cleaning, pre-whitening, saving and loading
│   └── results.py       # final peak extraction, phase coherence, weighted regressions, summary figure
├── notebooks/
│   └── Final_Results.ipynb   # the notebook used to produce the thesis results
├── pyproject.toml
└── requirements.txt
```

## Results so far

Applied to a pilot sample of 81 white dwarfs, the pipeline detected pulsations in 51 (63%) and recovered the known dominant mode of the ZZ Ceti BPM 31594 (139.8 c/day, P ≈ 618 s), consistent with Romero et al. (2022). No diagnostic yet reaches statistical significance; a larger sample (200+ stars) is planned.

## Installation

Requires Python 3.9 or later.

```bash
git clone https://github.com/YOUR-USERNAME/variableWD.git
cd variableWD
pip install -e .
```

## Quick start

```python
from variableWD import *

# 1. Find candidate ZZ Ceti stars in Gaia DR3 with TESS short-cadence data
targets = search_zzceti_targets_v2(teff_min=10500, teff_max=13000)

# 2. Download, clean, and pre-whiten every target (skips stars already saved)
process_all_stars(targets, stars_dir="zzceti_data", exptime=20, max_workers=3)

# 3. Reload the processed sample and extract pulsation frequencies
stars = load_stars("zzceti_data")
results = build_results(stars)
print_summary(results)

# 4. Measure phase coherence and plot every diagnostic against Teff
coherence = compute_phase_coherence(results, stars)
plot_complete_weighted(results, coherence, save_path="complete_summary.png")
```

Downloading and pre-whitening a full sample can take several hours.

## Citation

If you use variableWD, please cite:

> Spraker, P. C. 2026, *A Space Symphony: On the Variability and Modes of White Dwarf Subjects*, B.S. thesis, University of North Georgia.

## Acknowledgments

Developed under the advisement of Dr. Gregory Feiden (University of North Georgia), in collaboration with Dr. Kurtis Williams (East Texas A&M University). This work uses data from the TESS and Gaia missions and builds on Lightkurve, pywhiten, Astropy, Astroquery, NumPy, SciPy, and Matplotlib. Large language models (Claude and Gemini) were used as coding assistants for debugging, optimization, and parts of the phase coherence and regression implementation.

## License

MIT License. See [LICENSE](LICENSE).
