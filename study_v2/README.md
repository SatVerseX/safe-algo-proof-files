# study_v2 — SAFE: training-free, validated, loss-adaptive inference for sparse MCS

Extension of KNN-ST (Marchang & Tripathi, IEEE Sensors J., 2021) for environmental
readings from **fixed stations**.

```
code/       datasets.py  methods.py  run.py  analyze.py  audit.py
results/    <dataset>/runs.csv (one row per method x configuration x seed), summaries, audits
paper/      main.tex, refs.bib, IEEEtranDOI.bst, numbers.tex (generated), tables/, figures/
diagrams/   safe_flow.drawio  (method flow diagram, draw.io)
tools/      doi2bib.py  check_refs.py  make_drawio.py  IEEEtranDOI.bst
data/       (not in git) mumbai.csv, delhi.csv
```

## Method (SAFE)
For a missing reading of station *s* at hour *t*:
1. **Temporal**: straight line between the station's known readings before and after *t*.
2. **Residual**: how far the *m* nearest stations known at *t* depart from their own
   straight line over the same gap (inverse-distance weighted) — residual interpolation
   as in regression kriging, with nothing fitted.
3. **Spatial**: KNN-ST with distances in units of δ (median station distance) and
   τ (lag where autocorrelation = 0.5), both from the data.
4. **Blend**: `v = β_b (v_T + γ r) + (1 − β_b) v_S`, *b* = gap-length bin.

α, γ and β_b are chosen by **leave-one-out on known readings only**. Under random loss,
a left-out known reading has the same gap distribution as a missing one (Proposition 1
in the paper), so the settings follow the missing rate without using deleted values.

## Running
```
cd code
python audit.py seoul                 # data audit (resolution, gaps, gap-filling signs)
python run.py seoul                   # 3 variables x 5 spans x 4 losses x 10 seeds, all methods
python analyze.py                     # tables, figures, paper/numbers.tex
cd ../paper && latexmk -pdf main.tex
```
`run.py` appends to `results/<dataset>/runs.csv` and skips finished configurations,
so an interrupted run resumes.

## Adding Mumbai and Delhi
Put the files in `data/mumbai.csv` and `data/delhi.csv` in long format (one row per
station and hour) and check the column names in `DATASETS` in `code/datasets.py`
(`datetime, station, latitude, longitude, <variables>`). Then:
```
python audit.py mumbai && python run.py mumbai
python audit.py delhi  && python run.py delhi
python analyze.py
```
and fill in the red `\pending{...}` parts of `paper/main.tex` (sources, Table III).

## Paper conventions (apply to old and new paper)
- **BibTeX from one code**: every reference is one entry in `refs.bib`, cited by `\cite{key}`.
  Add a reference from its DOI: `python tools/doi2bib.py <DOI> --key <key> --add paper/refs.bib`.
  DOIs are printed by `IEEEtranDOI.bst` (IEEEtran + `doi` field).
- **Reference check**: `python tools/check_refs.py paper/refs.bib` checks each DOI against
  Crossref (metadata, retractions/corrections incl. Retraction Watch, publication type,
  publisher flagged if on the archived Beall's list).
- **Flow diagram**: draw.io source in `diagrams/safe_flow.drawio` (old paper:
  `paper_revised/figures/safe_flow.drawio`); regenerate with `python tools/make_drawio.py`.
  Export to PDF in draw.io (File → Export as → PDF, "Crop" ticked) to
  `diagrams/safe_flow.pdf` / `paper_revised/figures/safe_flow.pdf`, or from the command line
  `draw.io.exe -x -f pdf --crop -o safe_flow.pdf safe_flow.drawio`.
  The papers use the PDF when it exists, otherwise a TikZ copy.
- **Present tense** throughout.
- **Algorithms**: `algpseudocodex` — numbered lines and vertical block lines.
