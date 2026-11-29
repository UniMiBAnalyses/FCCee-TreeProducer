# VBS at FCC-ee (240 GeV): simulation, NN classification and expected significance

Code for the analysis of vector boson scattering (VBS) in e+e- collisions at
FCC-ee, organised in the four steps of the analysis chain:

| Folder | Step | Main scripts |
|---|---|---|
| `01_xsec_scan/` | MadGraph5 cross-section scan versus sqrt(s) and plots | `xsec_scan.py`, `plot_xsec.py`, `plot_xsec_multi.py` |
| `02_reconstruction/` | LHE -> ROOT conversion, sample comparison, detector-level reconstruction, kinematic variables | `lhe2root.py`, `convert_lhe_batch.py`, `reconstruct.py`, `plot_kinematics.py`, `compare_samples.py` |
| `03_nn_classification/` | Two neural networks (S/B and VBS channel), cascade, evaluation, datacards | `train.py`, `apply.py`, `make_plots.py`, `make_datacards.py` |
| `04_significance/` | Expected significance versus integrated luminosity with Combine (NN regions, kinematic analyses, re-weighted yields) | `make_single_signal_cards.py`, `scan_nn.py`, `scan_cards.py`, `kinematic/` |

Typical chain:

```text
MG5 process dirs ──01──> xsec CSV + plots
MG5 events ──02──> flat ROOT trees (kind_events, Weight_weight, kinematic variables)
          ──03──> trained networks ──> evaluation records (.npz) ──> NN region datacards
          ──04/kinematic──> datacards from single variables / optimised cuts
          ──04──> significance vs luminosity (single datasets, combined, SL/FH extrapolations)
```

Every folder has its own README with the details and examples.

## Requirements

Python >= 3.10 with the packages of `requirements.txt` (TensorFlow/Keras 3 only for
`03_nn_classification`). Step `01` needs MadGraph5_aMC@NLO, step `04` the
[CMS Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/) tool
(`combine`, `text2workspace.py`, `combineCards.py` in the PATH; without them a
Python replica of the same likelihood is used).

```bash
pip install -r requirements.txt
```

## Conventions shared by all steps

* Event label branch `kind_events` (thesis codes; any coding can be configured in step 03): VBS signals `-5` (WW+H), `-4` (ZZ+H), `-3` (ZZ),
  `-2` (WZ), `-1` (WW); background `1`, `2`.
* Weight branch `Weight_weight`: MadGraph event weight; the expected yield of an
  event at luminosity L is `w * L / N`, with N the number of events of the sample.
* Nominal luminosity 10.8 ab^-1 (FCC-ee ZH run); 3.6 and 7.2 ab^-1 after one and two years.
* Systematics in the datacards: luminosity (lnN 1.001) and EW-scheme cross-section
  uncertainty per final state (2l 0.9717/1.0260, 4l 0.9758/1.0255, 6l 0.9658/1.0422).
