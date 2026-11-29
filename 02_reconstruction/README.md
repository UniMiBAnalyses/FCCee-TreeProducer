# 02 - Reconstruction and kinematic variables

From the MadGraph `.lhe` files to flat ROOT trees with the detector-level kinematic variables
used by the neural networks (`03_nn_classification`) and by the kinematic analyses
(`04_significance/kinematic`).

```text
events_*.lhe(.gz) ──lhe2root.py / convert_lhe_batch.py──> merged.root   (LHEPart_*, Weight_weight, kind_event)
                  ──reconstruct.py──> reco/<output>.root                  (flat trees, one per final-state category)
                  ──plot_kinematics.py / compare_samples.py──> plots + binned CSV
```

| Script | What it does |
|---|---|
| `lhe2root.py` | One LHE file -> ROOT tree `Events` with a NanoAOD-like `LHEPart_*` collection, the event weight and the generator label `kind_event` |
| `convert_lhe_batch.py` | Runs `lhe2root.py` in parallel on all the LHE files of a directory and merges the outputs (`hadd`, or uproot if ROOT is not available) |
| `reconstruct.py` | Splits the events by final state, pairs the charged leptons and computes the kinematic variables |
| `plot_kinematics.py` | Stacked (expected yields) and normalised distributions of every variable, per process |
| `compare_samples.py` | Comparison of two samples of the same final state (e.g. inclusive vs MadSpin): yields, ratio, pulls, shapes |
| `plot_true_higgs_mass.py` | Generator-level mass of the leptons coming from the Higgs boson |
| `plot_common.py` | Helpers shared by the plotting scripts |
| `processes.json` | Process codes, names, colours, plotting order and merge presets |
| `variable_labels.json` | Axis labels of the variables (anything not listed uses the branch name) |

## Event labels (`kind_event` / `kind_events`)

| Code | Process | | Code | Process |
|---|---|---|---|---|
| -1 | WW | | +1 | background |
| -2 | WZ | | +2 | background with a Higgs boson |
| -3 | ZZ | | 0 | inconsistent classification (should never appear) |
| -4 | ZZ + H (H -> ZZ) | | | |
| -5 | WW + H (H -> WW) | | | |

Only events with six final-state particles (the VBS topology e+e- -> l l V V) are classified.
`--z-window <GeV>` additionally requires, for the ZZ and ZZ+H categories, the two
highest-pT charged leptons to have |m_ll - m_Z| inside the window (used for the
6-charged-lepton samples); without the option no mass requirement is applied.

## 1. Conversion

```bash
# single file
python lhe2root.py events_1.lhe.gz events_1.root [--z-window 10]

# whole directory, 8 parallel workers, merged output
python convert_lhe_batch.py --lhe-dir lhefiles --root-dir rootfiles --prefix 4l2v \
                            --output ../samples/4l2v_merged.root --workers 8
```

`--pattern` (default `events_*.lhe*`) selects the input files, `--no-merge` keeps only the
per-file outputs. The script prints the number of events per `kind_event` code.

## 2. Reconstruction

```bash
python reconstruct.py --input samples/ --output reco/                       # every .root in samples/
python reconstruct.py --input samples/4l2v_merged.root --output reco/ --outputs reco4lep pair4lep
```

The final-state charged leptons are kept individually, the neutrinos are summed into one
invisible four-vector (the only quantity accessible at detector level). Outputs:

| Category | File | Content |
|---|---|---|
| 6 charged leptons | `reco6lep.root` | Z1, Z2 and tag-pair assignment (chi2 on the pair masses), recoil masses |
| | `allpairs6lep.root` | single leptons + the 9 opposite-charge pairs ranked by mass |
| | `reco6lep_allpairs.root` | union of the two above |
| | `pair6lep.root` | the opposite-charge pair closest to m_Z |
| 4 charged leptons + neutrinos | `reco4lep.root` | single leptons + the 4 opposite-charge pairs ranked by mass, missing momentum |
| | `pair4lep.root` | highest-pT opposite-sign same-flavour pair (+ missing momentum) |
| | `pair4lep_other.root` | the complementary pair |
| 2 charged leptons + neutrinos | `pair2lep.root` | the pair + dilepton / missing-momentum variables (m_llnu, mT, mT2, cos theta*, ...) |

Every tree (`Events`) is flat, one value per event and branch, and contains `kind_events`
(generator label) and `Weight_weight` (event weight). Variables that cannot be computed for
an event (e.g. no valid pairing) are NaN: `03_nn_classification` detects them automatically
(`missing_reconstruction: "auto"`). Branch names use underscores (`m_Z1`, `pt_lep1`,
`dphi_ll_met`, ...).

## 3. Plots

Expected yields are w * L / N, with L = 10.8 ab^-1 (`--lumi`, in pb^-1) and N the number of
events of the file (`--norm-events` when the file contains only part of the generated sample).

```bash
# all the variables of the files
python plot_kinematics.py reco/reco4lep.root reco/pair2lep.root --out plots

# selection of variables, Higgs processes merged into their non-Higgs partners
python plot_kinematics.py reco/reco6lep.root --variables "m_*" "pt_Z*" --merge-preset higgs

# only some processes, same-/different-flavour pairs drawn separately
python plot_kinematics.py reco/pair4lep.root --processes WW WZ ZZ --split-flavour --bins 30
```

For every variable: `<var>_stacked.pdf` (yields with statistical band), `<var>_overlayed.pdf`
(unit-area shapes) and the corresponding `.csv` with the bin contents and errors, so the plots
can be redrawn without rereading the trees. `--exclude` drops variables (glob patterns),
`--merge FROM:TO` merges single processes, `--style plain` disables the CMS style.

```bash
# two samples of the same final state
python compare_samples.py reco/pair2lep.root reco_madspin/pair2lep.root \
       --labels Inclusive MadSpin --processes WW WZ ZZ --out compare_2l

# generator-level Higgs mass (ZZ+H events)
python plot_true_higgs_mass.py samples/6l_merged.root --kinds -4 --out plots
```

`compare_samples.py` writes `event_yields.pdf/.csv` (yield per process, ratio, pull), and per
variable `<var>_overlayed_norm.pdf`, `<var>_overlayed_yields.pdf`, `<var>_comparison.csv`.

## Requirements

`uproot`, `awkward`, `numpy`, `matplotlib`, `vector`, `pylhe`, `mplhep`, `mt2`
(`hadd` from ROOT is optional).
