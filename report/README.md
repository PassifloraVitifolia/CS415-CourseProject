# Final report

- `main.pdf`: the compiled report (5 pages with references, then the appendix)
- `main.tex`, `references.bib`, `figures/`: LaTeX source (IEEE conference template, `IEEEtran`)
- `overleaf.zip`: the same source, ready for Overleaf (New Project > Upload Project)
- `data/`: numbers of the report and the test predictions of the runs from the other two machines
- `scripts/`: code that recomputes the numbers, figures and table rows

## Compile

    cd report
    latexmk -pdf main.tex

## Recreate the numbers and figures

Run from the repository root in the environment `cs415-aid`. It needs `data/` (01_data_preparation.ipynb and
prepare_ucm.py) and `results/`.

    python report/scripts/report_numbers.py   # data/scores.csv, data/differences.csv, data/scene_facts.csv
    python report/scripts/make_figures.py     # figures/label_curve.pdf and the photos
    python report/scripts/make_tables.py      # prints the table rows that are used in main.tex

`data/predictions_rtx.npz` (RTX 5070) and `data/predictions_dino.npz` (T4) were packed with
`scripts/pack_predictions.py`. The diagrams (Fig. 1 and Fig. 2) are drawn in `main.tex` with TikZ.
