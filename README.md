# AIM-AC

Action-independent magnitude control for fully streaming actor–critic. The
repository contains the implementation, frozen experiment manifests, raw
outputs, analysis, report, and poster for the RL final project.

The central comparison is between a fixed-step streaming actor–critic, the
sampled-action intentional normalizer, and two action-independent variants:
**AIM-RMS** uses a policy-weighted RMS cross-action sensitivity, whereas
**AIM-Max** uses the largest sensitivity. Every method performs exactly one
actor update and one critic update per transition, without replay or batches.
The shared critic is normalized/clipped TD(0): it divides the TD error by a
lagged absolute-error scale, clips the result to $[-1,1]$, applies the fixed
critic step, and caps the resulting parameter-update norm at 1.

## Results in brief

The exact finite-action diagnostics support the mechanism: AIM-RMS and AIM-Max
preserve the conditional expected update direction, while the sampled
normalizer reversed it in 510 of 2,328 non-degenerate scale-expanded settings
(21.9%; 510 of 4,656 including zero-reference cases). In the
three-task, 15-seed control study, AIM-Max had no failed seeds and the smallest
mean seed-level 99th-percentile policy-jump tails on CartPole and Acrobot.
Sampled normalization had a slightly smaller tail on MountainCar but failed
every seed. AIM-Max tied the tuned fixed step on CartPole and performed best on
MountainCar, but the fixed step remained better on Acrobot. AIM-RMS was not
consistently faster and was seed-sensitive.

| Environment | Fixed | Sampled | AIM-RMS | AIM-Max |
|---|---:|---:|---:|---:|
| CartPole-v1 | **500.0** | 406.1 | 123.6 | **500.0** |
| Acrobot-v1 | **-81.9** | -500.0 | -93.3 | -89.6 |
| MountainCar-v0 | -148.5 | -200.0 | -144.8 | **-119.0** |

Entries are median final 20-episode returns across 15 seeds. Bootstrap
intervals, failure rates, update diagnostics, and limitations are reported in
[`output/pdf/report.pdf`](output/pdf/report.pdf).

## Install and test

Python 3.11 or newer and Git LFS are required. The compressed per-transition
diagnostic arrays are tracked with LFS, so install it before cloning or pulling
the complete raw results.

```bash
git lfs install
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
pytest
python scripts/audit_results.py
```

## Reproduce

The pilot uses seeds 0--2. The frozen main evaluation uses disjoint seeds
3--17, and the ablations use seeds 18--27. The evaluation comprises 45 million
main plus 15 million ablation transitions. Including the 2.16-million-transition
pilot gives 62.16 million transitions in the complete study. Rerunning these
experiments takes substantially longer than the tests.

```bash
aim-ac diagnostics
aim-ac run-manifest configs/pilot.yaml --workers 4
aim-ac freeze-pilot results/pilot configs/frozen_steps.yaml
aim-ac build-study-manifests configs/frozen_steps.yaml configs/main.yaml configs/ablations.yaml
aim-ac run-manifest configs/main.yaml --workers 4
aim-ac run-manifest configs/ablations.yaml --workers 4
aim-ac analyze
```

Each run directory records the resolved configuration, seed, package versions,
episode curve, compressed per-update diagnostics, final weights, timing, and a
completion record. A completed run is reused only after its stored resolved
specification matches the requested one; a mismatch fails explicitly. Pass
`--overwrite` to rerun a matching specification intentionally.

## Rebuild the paper artifacts

A TeX distribution with `latexmk` and BibTeX rebuilds the report directly into
`output/pdf/`. The editable A0 PPTX is the canonical poster source and uses
Arial for all authored slide text. LibreOffice exports that deck to PDF; the
poster script checks that the result is a one-page A0 portrait document. Its
charts remain vector graphics because the deck embeds the shared SVG figures.

```bash
(cd latex && latexmk -pdf -interaction=nonstopmode -halt-on-error \
  -output-directory=../output/pdf report.tex)
python scripts/make_poster_pdf.py
```

## Layout

- `src/aim_ac/`: NumPy model, streaming updates, experiment runner, diagnostics,
  and analysis
- `tests/`: gradient, invariant, determinism, integration, and adversarial tests
- `configs/`: pilot grid, frozen choices, main study, and ablation manifests
- `results/`: raw pilot/main/ablation runs and summary tables
- `figures/`: shared report/poster figures in PDF and SVG formats
- `latex/`: proposal and final report sources using the supplied report style
- `output/`: compiled report, printable poster, and editable poster deck

Authorship, reused resources, dependencies, and AI assistance are documented in
[`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).
