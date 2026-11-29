# 01 - Cross-section scan versus centre-of-mass energy

| Script | What it does |
|---|---|
| `xsec_scan.py` | Runs an MG5 process directory at every sqrt(s) of a grid (plus the FCC-ee working points) and writes the cross sections to a CSV |
| `plot_xsec.py` | sigma vs sqrt(s) of one CSV; optional expected events at the working points |
| `plot_xsec_multi.py` | Several processes on the same plot, with the expected events at the selected working points |
| `xsec_common.py` | CSV reader, FCC-ee luminosities, plot styles |
| `processes.json` | CSV file name -> LaTeX label of the process (plot titles/legends) |

## 1. Generate the scan

The MG5 process directory must exist already (`generate ...` + `output <dir>` in MG5,
with the run/param cards set as wanted: only the beam energy and the number of events are changed).

```bash
python xsec_scan.py --process-dir /path/to/MG5_aMC/VBSeeww --emin 158 --emax 365 --step 1 \
                    --nevents 10000 --output csv/VBSeeww.csv
python xsec_scan.py --process-dir ... --dry-run          # only list the energy points
```

Each point is a separate MG5 run named `scan_<i>_<sqrt(s)>GeV`; the cross section and its
MC error are read from `HTML/<run>/results.html`. The CSV columns are

```
sqrt_s_GeV, cross_section_pb, error_pb, special_label
```

`special_label` marks the working points (default: `Z` 91.188, `2W` 160.838, `T` 173,
`Z+H` 240, `2T` 346 GeV); use `--special-points file.json` (`{"label": sqrt_s}`) to change them.
The file is flushed after every point, so an interrupted scan keeps the finished points.

## 2. Plots

```bash
python plot_xsec.py csv/VBSeeww.csv                                 # sigma [ab] vs sqrt(s)
python plot_xsec.py csv/VBSeeww.csv --logy --events --auto-lumi     # + expected events (FCC-ee luminosities)
python plot_xsec.py csv/VBSeeww.csv --events --lumi 10.8 --units pb --mode points --xmin 200
python plot_xsec_multi.py csv/VBSww.csv csv/VBSzz.csv csv/VBSewzve.csv --logy --output all.pdf
```

FCC-ee luminosities used by `--auto-lumi` (ab^-1): Z pole 205, WW 19.2, ZH 10.8, ttbar 3.12
(`xsec_common.FCCEE_LUMI_AB`). Plots are never overwritten (`_1`, `_2`, ... suffixes) unless
`--output` is given.
