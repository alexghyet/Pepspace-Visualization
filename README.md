# PepSpace Visualization

PepSpace maps peptide embeddings in linked 2D and 3D views. Use it to see
whether peptides with similar embeddings share activity labels, inspect their
sequences, and export groups for further analysis.

The bundled Veltri dataset contains **3,556 peptides** with 256-dimensional
embeddings from the PeptideBERT v2.0 solubility model. You can explore it
without downloading model weights.

![Veltri peptides in a 2D scatter plot and a 3D globe, with AMPs in blue and non-AMPs in red](docs/figures/veltri-projections.png)

*Veltri in 2D and 3D densMAP projections. Blue marks antimicrobial peptides (AMPs) and red marks non-AMPs.*

## Run locally

Use Python 3.12 (x64 on Windows ARM).

```sh
git clone https://github.com/alexghyet/Pepspace-Visualization
cd Pepspace-Visualization
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed by Streamlit. PepSpace caches the first projection
to speed up later runs.

## Explore Veltri

1. Keep **Explore a dataset** and **Veltri (PeptideBERT)** selected.
2. Hover over a point to read its sequence and AMP status. Unlabeled peptides appear gray.
3. Draw a box or lasso around a group in 2D. Inspect the same peptides on the
   3D globe and compare the AMP and non-AMP counts in the selection summary.
4. Choose **Download selected rows (.csv)** for sequences, labels, and coordinates.

**Interpreting proximity** — PepSpace fits each view separately, so nearby
points in 2D may appear farther apart in 3D. AMP labels come from the dataset
and do not influence the fit. Proximity alone cannot establish antimicrobial activity.

## Use your own data

| Workflow | When to use it |
| --- | --- |
| **Explore a dataset** | Choose **Upload my data** to fit UMAP or densMAP on at least three peptides. |
| **Project onto Veltri** | Place new peptides on a fixed UMAP projection of Veltri. Existing embeddings require a compatible `manifest.json`. |
| **Holdout demo** | See where withheld peptides land after fitting UMAP on the remaining rows. Requires at least four rows. |

- **Existing embeddings** — Upload NPY, NPZ, CSV, TSV, or Parquet with one vector
  per row. Match optional metadata by row order or unique ID. Try the
  [sample CSV](data/examples/sample_embeddings.csv) with `emb_1` through `emb_8`
  as features and `cohort` as the label. Choose **Project dataset**.
- **Peptide sequences** — Open **How to use PepSpace** in the app for CSV
  templates. Generating embeddings requires the
  [PeptideBERT checkpoint and configuration](docs/methods.md#sequence-embeddings).

See [Methods and reproducibility](docs/methods.md) for projection settings,
quality scores, and how to save a run.

## Credits

Alejandro Lopez · Faculty advisor Jesus Armando Beltran Verdugo

Department of Computer Science, California State University, Los Angeles · [MIT license](LICENSE)
