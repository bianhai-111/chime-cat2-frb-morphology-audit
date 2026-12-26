# CHIME/FRB Catalog 2 Reproducible Morphology & Repeater Audit

**Author**: Kangyuan Huang (Independent Researcher)  
**ORCID**: [0009-0003-2672-1121](https://orcid.org/0009-0003-2672-1121)

Deterministic, zero-external-dependency Python verification suite accompanying two Research Notes of the AAS (RNAAS) manuscripts based exclusively on the public **Second CHIME/FRB Catalog** ([arXiv:2601.09399](https://arxiv.org/abs/2601.09399), DOI: `10.11570/25.0066`; 5,045 sub-burst rows across 4,539 unique FRBs and 83 confirmed repeaters).

## Key Verified Results

### 1. Two-Regime Dichotomy in Sub-Burst Frequency Drift Sign
Across all **380** clean interior consecutive sub-burst steps ($415 \le f_{\rm peak} \le 785\;\mathrm{MHz}$, $\Delta t > 0.2\;\mathrm{ms}$) from **133** unique Catalog 2 sources (99 apparent one-offs, 34 confirmed repeaters):
- **Overall & intra-burst ($\Delta t \le 15\;\mathrm{ms}$)**: Apparent one-offs step upward ($\Delta f > 0$) in **30.4%** (41/135) vs. **13.1%** (32/245) for repeaters ($p = 6.8 \times 10^{-5}$), widening to **31.4%** vs. **6.1%** ($p = 7.0 \times 10^{-9}$; envelope midpoint $f_{\rm mid}$: $p = 1.2 \times 10^{-9}$) within intra-burst separations after isolating multi-envelope resets in FRB 20220912A (median $\Delta t = 32.7$ vs. $9.8\;\mathrm{ms}$, $p = 4.7 \times 10^{-5}$).
- **Broadband, narrow-width regime ($\mathrm{BW} \ge 120\;\mathrm{MHz}$, $w < 2.5\;\mathrm{ms}$)**: Apparent one-offs show nearly symmetric steps (**41.8%** upward, median $\Delta f = -7.3\;\mathrm{MHz}$) whereas morphology-matched repeaters remain strongly downward-drifting (**8.9%** upward, median $-40.1\;\mathrm{MHz}$; Fisher $p = 6.3 \times 10^{-7}$, KS $p = 1.2 \times 10^{-7}$).
- **Narrowband or wide regime ($\mathrm{BW} < 120\;\mathrm{MHz}$ or $w \ge 2.5\;\mathrm{ms}$)**: Apparent one-offs match confirmed repeaters (**14.3%** vs. **15.5%**, $p = 1.00$), differing sharply from broadband/narrow one-offs ($p = 6.1 \times 10^{-4}$).
- **Controls**: Survives CR1 source-clustered Newton–Raphson logistic regression ($z_{\rm cl} = -4.78$, $p_{\rm cl} = 1.8 \times 10^{-6}$; excluding FRB 20220912A: $p_{\rm cl} = 2.0 \times 10^{-5}$), cutoff-free $\mathrm{repeater} \times \log_{10}\mathrm{BW}$ interaction ($p_{\rm cl} = 0.013$; edge-clipping $p_{\rm cl} = 0.50$), greedy 6D caliper 1:1 matching including $\Delta\mathrm{DM}_{\rm fb}$ ($N = 85$ pairs, 28.2% vs. 9.4%, McNemar $p = 3.7 \times 10^{-3}$), and strictly under-dedispersed bursts ($\mathrm{DM}_{\rm fitb} \le \mathrm{DM}_{\rm bonsai}$: 40.7% vs. 8.3%, $p = 1.7 \times 10^{-3}$).

![Sub-Burst Frequency Drift Sign Dichotomy](figures/fig1_drift_dichotomy.png)

### 2. Systematic Six-Pair Audit of Sub-Threshold Repeating FRB Candidates
Scanning all **3,187** clean unassociated bursts isolated ($>2.5^\circ$ or $|\Delta\mathrm{DM}| \ge 15\;\mathrm{pc\,cm}^{-3}$) from all 83 known repeaters yields exactly **six** isolated pairs with $\theta < 0.25^\circ$ and $|\Delta\mathrm{DM}_{\rm fitb}| < 3.0\;\mathrm{pc\,cm}^{-3}$ (full table in `results/note2_verified_metrics.json`), including two previously unreported, temporally clustered ($\Delta t = 13$–$14\;\mathrm{d}$) candidates with repeater morphology:
- **Pair 1**: `FRB 20211116C / FRB 20211129A` ($\mathrm{Dec} = +22.25^\circ$, FAST-accessible; $\Delta t = 13.0\;\mathrm{d}$, shared 400–516 MHz narrowband emission, source-weighted $\mathrm{BF}_{\rm morph} = 27.3\times$, $R_{\rm cc,loc} = 0.38$ single-lobe / $1.14$ 3-lobe).
- **Pair 2**: `FRB 20220607C / FRB 20220621D` ($\mathrm{Dec} = +74.59^\circ$, circumpolar; $\Delta t = 14.0\;\mathrm{d}$, downward-drifting doublet, source-weighted $\mathrm{BF}_{\rm morph} = 9.8\times$, $R_{\rm cc,loc} = 2.57$ single-lobe / $7.70$ 3-lobe over 509 h CHIME exposure).

## Quick Reproduction (~15 seconds)

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the official CHIME/FRB Catalog 2 JSON (`chimefrbcat2.json`) from [https://chime-frb.ca/catalogs/catalog2](https://chime-frb.ca/catalogs/catalog2) (DOI: `10.11570/25.0066`).
3. Run:
   ```bash
   python3 reproduce_all.py --data chimefrbcat2.json
   ```

## Repository Structure
- `reproduce_all.py` — Standalone deterministic verification & plotting script
- `results/note1_verified_metrics.json` — Exact verified numbers for Manuscript 1
- `results/note2_verified_metrics.json` — Exact verified 6-pair contamination & morphology audit for Manuscript 2
- `figures/fig1_drift_dichotomy.{pdf,png}` — Publication-grade 300 DPI Figure 1 for Manuscript 1
- `requirements.txt` — Python dependencies (`numpy`, `scipy`, `matplotlib`, `pillow`)

## Data Attribution & License
All burst parameters are public data products of the **CHIME/FRB Collaboration** (DOI: `10.11570/25.0066`, arXiv:2601.09399). Raw CHIME Stokes-I waterfall and localization images are not redistributed in this repository and can be retrieved directly from the CHIME/FRB public catalog. Code in this repository is released under the MIT License.
