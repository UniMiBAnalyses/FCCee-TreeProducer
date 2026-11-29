# 03 - Event classification with neural networks

Two independent fully connected networks per dataset (2, 4 or 6 charged leptons):

* **sb** - binary, VBS signal vs background (sigmoid);
* **multi** - multiclass over the VBS channels (softmax), optionally with an extra
  *background* output trained on the background the sb network finds most signal-like
  (plus a fraction of "easy" background).

They are combined in a **cascade**: events with sb score below the threshold are background,
the others take the class chosen by the multi network (`cascade.apply_sb_cut = false`: the
multi network alone decides). The predicted classes are the **signal regions** of the
statistical analysis.

Everything is configured in one JSON file per dataset (`configs/dataset_{2l,4l,6l}.json`),
no option is hard-coded.

## Files

| File | Content |
|---|---|
| `train.py` | train (or load) the networks of a dataset, evaluate them on train/val/test |
| `apply.py` | apply trained networks to any ROOT sample (e.g. a different dataset or the two halves of one), evaluate, optionally write a classified ROOT file |
| `make_plots.py` | redo every plot from the saved files (merge samples, change threshold or normalisation) |
| `make_datacards.py` | Combine datacards of the NN regions, with optional luminosity / yield re-weighting |
| `split_root.py` | split a ROOT file into independent parts |
| `configs/dataset_*.json` | some dataset configurations |
| `vbsnn/` | the package: `config`, `data`, `features`, `model`, `training`, `inference`, `metrics`, `plotting` |

## Quick start

```bash
python train.py --config configs/dataset_4l.json
python apply.py --config configs/dataset_4l.json --run-dir runs/4l --inputs split_1.root split_2.root \
                --out applied/4l --write-root
python make_datacards.py --records applied/4l/evaluation_merged.npz --config configs/dataset_4l.json \
                         --out datacards/4l
```

Any configuration value can be changed from the command line, e.g.
`--set networks.multi.epochs=50 --set output_dir=runs/4l_test --set cascade.threshold=0.4`.

## Configuration

Only the keys that differ from the defaults (`vbsnn/config.py`) need to be written;
`configs/dataset_template.json` lists every option with its default. 

**Classes**

| Key | Meaning |
|---|---|
| `signals` | `"auto"`: every label code found in the input that is not background is a signal class (sorted by code, names from `process_names`); or an explicit list `[{"code": -4, "name": "ZZ_H"}, ...]` to choose which signals to use and their order |
| `background_codes` | list of codes, or `"auto"` (every positive code) |
| `unlisted_codes` | codes that are neither listed signals nor background: `"background"` (merged into it) or `"drop"` |
| `exclude_codes` | codes removed from the input |

The networks adapt to the classes found: the multi network has one output per signal class,
plus one for the background if `include_background_class` is true. The resolved classes are
saved in `<output_dir>/labels.json` and reused by `apply.py`.

**Input variables**: every flat numeric branch of the input files (common to all of them) is a
variable, except the label and weight branches and those matching `exclude_branches` (dataset
level, for both networks) or `networks.<name>.exclude_branches` (one network only). Entries are
exact names or shell-style patterns (`"pdg*"`, `"*_truth"`). Jagged and non-numeric branches are
skipped automatically. The branches actually used are saved with each network (`features.json`)
and `apply.py` reads exactly those from any other sample.

**Feature engineering** (`feature_engineering`): which variables get sin/cos, charge/flavour,
sqrt, cos, momentum and mass scaling is decided by name prefixes / exact names listed in the
configuration (defaults: the thesis naming conventions, scales sqrt(s)/2 = 120 GeV and
sqrt(s) = 240 GeV); variables matching no rule are used as they are.

**Missing values**: NaN, +-inf and the sentinel values in `missing_values` (e.g. `[-999]`) mark a
missing entry (typically a failed reconstruction). With `missing_reconstruction: "auto"` (default),
if the training input contains missing entries the network gets the extra input `has_full_reco`
(0 for events with missing entries) and the missing entries are replaced by the column mean;
if there are none, nothing is added. `true` / `false` force the choice. The choice is saved with
the network and reproduced by `apply.py`.

**Dataset level** (other keys): `input_files`, `tree_name`, `label_branch`, `weight_branch`,
`luminosity_pb`, `physics_weight_normalization`, `split`, `cascade`, `evaluation`, `datacards`,
`output_dir`, `networks`.

**Network level** (`networks.sb`, `networks.multi`; either can be omitted):

| Key | Meaning |
|---|---|
| `mode` | `"train"`, or `"load"` with `model_path` + `scaler_path` (`best_model.keras` and `scaler.pkl` of a previous run) |
| `exclude_branches` | branches not used by this network (on top of the dataset-level ones) |
| `hidden_layers`, `normalization` (`layer`/`batch`/`none`), `dropout`, `l2`, `use_residual` | architecture |
| `loss` | `crossentropy` or `focal` (`focal_gamma`, `focal_alpha`) |
| `optimizer` | `AdamW`/`Adam`/`SGD`, learning rate, weight decay, `global_clipnorm`, gradient accumulation |
| `scheduler` | `ReduceLROnPlateau`, `CosineAnnealing`, `OneCycle`, `StepLR`, `WarmupCosine`, `none` |
| `batch_size`, `epochs`, `early_stopping_patience`, `checkpoint_monitor` | training |
| `bootstrap` | resample every class to the size of the largest |
| `weights` | loss weights: `normalization` (`per_class`, `per_class_sublinear` with `alpha`, `mean_one`, ...), sb only `balance_signal_channels` and `class_weight`, multi only `class_multipliers`; `unit_mean`; `validation` = `raw` or `training` |
| `include_background_class` | multi only: add the background output (otherwise the network is trained on signal events only) |
| `background_selection` | multi with background output: training background = the most signal-like for the sb network + a random `easy_fraction` (needs the sb network); `enabled: false` uses all the background |

**Cascade** (`cascade`): `apply_sb_cut: true` = sb cut at `threshold`, then the multi decision;
`false` = the multi network alone (with its background output) defines the regions, as for the
6-lepton dataset.

**Training only one network.** Put the other network in `load` mode (e.g. the sb network of a
previous run) and, to keep the same train/val/test events, set
`split.indices_file` to the `split_indices.npz` of that run.

## What is saved

`<output_dir>/`

* `config_used.json`, `split_indices.npz` (event indices of train/val/test);
* `sb/`, `multi/`: `best_model.keras` (checkpoint), `final_model.keras` (end of training, best
  val_loss weights), the same weights alone in `best_model.weights.h5` and `final_model.weights.h5`, `scaler.pkl` + `scaler.json` (standardisation), `features.json` (branches read, feature-engineering
  settings, missing-value treatment and fill values, feature names in input order: with the scaler
  this is the whole preprocessing, reused by `apply.py` and by a later run that loads the network), `network_config.json`, `history.csv` / `history.json` (loss, every metric and the
  learning rate per epoch, train and validation), `history_live.csv` (written during training),
  `lr_per_batch.npy`, `val_confusion_per_epoch.npz` (validation confusion matrices with physical
  weights every N epochs), `training_summary.json`, `multi_training_events.npz` (events used by
  the multi network), `plots/`;
* `evaluation/evaluation_{train,val,test}.npz`: **evaluation records**, one entry per event with
  true labels, raw weights, sb score, all multi outputs, native and cascade decisions and the
  metadata needed to compute physical yields (see `vbsnn/inference.py`);
* `evaluation/features_test_*.npz`: test-set input features (for the feature ranking);
* `evaluation/test/`: confusion matrices (+ numbers in `.npz`), ROC curves (+ points), score
  distributions, threshold scans (+ `.csv`), cascade region yields, purity/efficiency tables,
  feature ranking, `report.txt`, `summary.json`, and the **final score distributions** in
  `scores/scores_events.csv.gz` (one row per event: labels, weights, every score, decisions) and
  `scores/score_histograms.csv` (binned, per score and true class: MC counts, yields, errors,
  unit-area densities), usable with any other tool;
* `evaluation/overtraining/`: train vs test score distributions per class and KS tests.

`apply.py` writes the same evaluation record and plots for every input file (and for their
merge), and optionally `<sample>_classified.root` with the input branches plus `SB_Score`,
`SB_Selected`, `prob_<class>`, `class_native` and `class_predicted` (cascade).

## Physical yields

The yield of an event is `w * L / N`. In the train/val/test records N is the size of the subset
itself (`physics_weight_normalization: "subset"`), so the yields estimate the full-luminosity
expectation; with `"full"` N is the size of the whole input (the subset then shows a fraction of
the yield). `apply.py` uses the number of events of each file; merged records use the sum.
`make_plots.py --norm-events N` and `make_datacards.py --norm-events N` override it.

## Datacards

`make_datacards.py` writes one counting datacard per signal region (`class_final == region`):
rates = yields of every process in the region, the region's process with id 0, the other VBS
processes with negative ids, the background with id 1, Asimov observation, lumi and EW lnN
(from the `datacards` block of the configuration) and `autoMCStats`. Yields can be rescaled to
another luminosity (`--lumi`) and re-weighted (`--scale`, `--scale-signal`, `--scale-background`).
The one-signal-at-a-time cards and the significance scans are in `../04_significance`.

