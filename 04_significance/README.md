# 04 - Expected significance versus integrated luminosity (Combine)

| File | What it does |
|---|---|
| `make_single_signal_cards.py` | NN region cards ("any VBS" signal) -> one-signal-at-a-time cards |
| `scan_nn.py` | significance vs luminosity for the NN regions: every dataset, datasets combined, summary plots, any yield re-weighting |
| `scan_cards.py` | significance vs luminosity for any set of counting cards (kinematic analyses, single NN regions, ...), with comparison plots |
| `kinematic/kinematic_datacards.py` | datacards without the NN: one variable (bins), user cuts, window scan, ranking of all variables + optimised cut flow |
| `kinematic/run_kinematic_all.py` | runs the ranking + cut flow on every dataset / signal / re-weighting of a config and collects the results |
| `significance_lib.py`, `significance_plots.py` | card parsing and merging, Combine / Python-replica significance, cache, plots |
| `significance_config.json` | nominal luminosity, luminosity grid, re-weightings (FL, SL, FH, ...), dataset labels and colours |

Run everything with the Combine environment active (`combine`, `text2workspace.py`,
`combineCards.py` in the PATH). Without it, or with `--replica-only`, a Python replica of the
same likelihood (Poisson x lnN, nuisances profiled) is used; points where Combine does not
converge are also computed with the replica and drawn without marker (counted in the CSV).
Results are cached in `<out>/_cache/` (key = card content + scale factors): rerunning only to
restyle the plots is immediate.

Estimates in every plot: Combine (Asimov, mu = 1, nuisances profiled), Combine without
nuisances, sqrt(sum_i S_i^2/B_i) and the analytic Asimov sqrt(sum_i 2[(S_i+B_i)ln(1+S_i/B_i)-S_i]),
summed over the channels.

## NN analysis

```bash
# 1. one-signal cards for every dataset (region cards from 03_nn_classification/make_datacards.py)
for ds in 2l 4l 6l; do
  python make_single_signal_cards.py --datacards ../03_nn_classification/datacards/$ds --out datacards_single/$ds
done
# 2. scans: per dataset, combined datasets, summary; FL + semileptonic + fully hadronic extrapolations
python scan_nn.py --cards datacards_single --out significance_nn --reweightings fl sl fh --jobs 8
```

Output: `<out>/<reweighting>/<dataset>/`, `.../combined/`, `.../summary/` plots,
`summary.csv` (values at the nominal luminosity) and `curves.csv` (every curve point by point).

## Kinematic analyses (no NN)

```bash
cd kinematic
# single run (mode bins | cut | scan | rank in the config)
python kinematic_datacards.py kinematic_example_config.json --mode bins
# all datasets and signals: best single variables (shape) + optimised cut-and-count
python run_kinematic_all.py --config run_kinematic_all_config.json
cd ..
python scan_cards.py --results kinematic/results --out significance_kinematic
```

`scan_cards.py --results` scans every `datacard_combined.txt` of the results tree and, for every
(dataset, signal), overlays its analyses (single variables vs cut flow). Explicit lists also work:

```bash
python scan_cards.py --analyses kinematic/results/2l/WW/shape__m kinematic/results/2l/WW/cutflow__cut_and_count \
                     --labels "m (shape)" "cut flow" --overlay "WW, 2 leptons" --out compare_WW
python scan_cards.py --analyses ../03_nn_classification/datacards/4l/datacard_WW.txt --out nn_4l_WW_region
```

`scan_cards.py` needs counting cards (`"format": "counting"` in the kinematic configs).

## Yield re-weighting

* In the scans: `--reweightings` picks entries of `significance_config.json`, each with a factor
  for the signal (process id <= 0) and one for the background (id > 0). Defaults: `fl` (1, 1),
  `sl` (2R, 2R), `fh` (R^2, R^2) with R = BR(V->had)/BR(V->lep), `sl_signal_only`; add your own.
* In the kinematic datacards: datasets with `"like"` and `scale_all` / `scale_signals` /
  `scale` (per process) in `run_kinematic_all_config.json` (the selection is re-optimised on the
  re-weighted yields).
* In the NN datacards: `make_datacards.py --scale/--scale-signal/--scale-background/--lumi`.
