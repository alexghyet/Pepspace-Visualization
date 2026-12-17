# PepSpace Visualization

PepSpace is an interactive Streamlit application for exploring bioactive peptide embedding spaces. It visualizes peptide datasets with UMAP and densMAP, supports default Veltri data paths, and allows users to upload custom embedding and metadata files.

## Features

* Interactive 2D UMAP and densMAP projections
* Consistent class colors in every dimension: AMP blue, non-AMP red, unlabeled grey
* Hover inspection for peptide IDs, sequences, and labels
* Upload existing embeddings as NPY, NPZ, CSV, TSV, or Parquet and optionally match metadata by row order or identifier
* Upload peptide sequences and generate compatible PeptideBERT embeddings on CPU
* Place new peptides in a fitted Veltri reference map with independent reference/new layer visibility
* Reproducible holdout demos on Veltri or uploaded data, with reference-only fitting
* Activity/dataset coloring, optional numeric bubble sizes in 2D, and an uploaded PDB inspector
* Metadata source switching between processed Veltri metadata and raw Veltri CSV
* Level ScatterGL globe with rotation, scroll zoom, optional spin, and a reproducible reset view
* Native ScatterGL point and text-label modes, hover inspection, and 3D box selection
* Optional labeled axes, pointer hover labels, and Front / Side / Top camera presets
* Switchable light and dark themes shared by the page, tables, and both plots
* Points inside the globe by default, with optional sphere surface projection
* Linked Plotly 2D box/lasso and ScatterGL 3D box selection, with export of selected peptides
* Automatic globe filtering to the selected source rows, retained across 3D–8D modes
* Adjustable UMAP and densMAP parameters from the sidebar
* Cached data loading and persistent projection results for faster interaction and restarts
* Exact full-data trustworthiness scores calculated on demand and cached

These features are available in `app.py`.

## Python Version

Python 3.12 is recommended. This project was developed with Python 3.12.10.

## Installation

Clone the repository:

```bash
git clone https://github.com/alexghyet/Pepspace-Visualization
cd Pepspace-Visualization
```

On Windows, install Python 3.12 first if it is not already installed. Download it from [python.org](https://www.python.org/downloads/) and enable the Python launcher during installation. Open a new terminal afterward and confirm that `py --version` reports Python 3.12. If `python` opens the Microsoft Store or reports that Python was not found, the interpreter is not installed or available on `PATH`; installing a virtual environment cannot replace installing Python.

On Windows ARM devices, use the x64 build of Python 3.12 for this project. Some pinned scientific packages may not have ARM64 wheels, which can make pip try to compile them locally.

Create a virtual environment.

Windows (PowerShell or Command Prompt):

```bash
py -3.12 -m venv .venv
```

Mac/Linux:

```bash
python3 -m venv .venv
```

Activate the environment.

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bash
.venv\Scripts\activate.bat
```

Mac/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Application

Start the main Streamlit app:

```bash
python -m streamlit run app.py
```

After launching, Streamlit will print a local URL and usually open the application in your browser automatically.

If your installed dependencies are in `.venv-x64`, run this in PowerShell:

```powershell
.\.venv-x64\Scripts\python.exe -m streamlit run app.py
```

## Globe Controls and Structure

The camera menu offers **Front (XY)**, **Side (YZ)**, and **Top (XZ)** views. Moving or spinning the camera changes the menu to **Custom view**; Reset returns to Front. Presets change only the camera, leaving projections, selections, and exports intact. **Show axes** enables neutral axis lines and X/Y/Z annotations that follow camera rotation. **Show hover labels** enables a compact label beside the pointer; the full peptide details remain below the plot.

For a 3D UMAP/densMAP result, the axis descriptions name that result's three components. Outputs with 4–8 dimensions already use deterministic PCA inside `pepspace/projections/sphere.py` for display, so their descriptions read **Display PC 1–3**. The 2D and 3D UMAP/densMAP outputs are displayed without PCA. These are centered/scaled display coordinates rather than direct biological measurements.

The default **Inside globe** view centers the 3D UMAP coordinates and applies one uniform scale so that the points fit inside a complete wireframe globe. Translation and uniform scaling preserve all relative distances, angles, and nearest neighbors in the 3D UMAP result. They do not undo information lost by UMAP when reducing the original embeddings.

The globe uses the actual [ScatterGL](https://github.com/PAIR-code/scatter-gl) WebGL renderer. It starts stationary with vertical poles and a horizontal equator. The grid follows the camera's Y-up convention, with exactly closed latitude and longitude circles. Choose **Rotate / Pan** to explore the scene, scroll to zoom, and select **Reset view** to return to the same level camera. **Spin globe / Pause spin** controls optional rotation. **Points / Labels** switches between point markers and native ScatterGL text labels. Hover a peptide to inspect its ID, sequence, and AMP status. These browser controls reuse the existing projection. Unsupported characters in native text labels display as `?`; full IDs remain available in hover details, tables, and exports.

Box selection is enabled initially in the 2D plot. Select a region to show **only those peptides** in the globe automatically. Switching between 3D–8D, changing point styling, or applying projection settings keeps the same selected source rows. Clear the selection to restore all peptides. Loading a different embedding array or metadata table clears the selection. Different projections place the same peptides at different coordinates; filtering preserves each full projection's coordinates and bounds instead of refitting or recentering the selected subset.

Choose **Select region** and drag a rectangle over the 3D globe to refine the selection. Native selections update the table, exports, and 2D highlights. AMP stays blue, non-AMP stays red, and unlabeled peptides stay grey. Original row indices remain the identity across both views, even if IDs repeat or browser filtering changes the displayed indices. Only fresh selection gestures update the selected rows; a temporary empty Plotly widget state cannot erase a valid selection.

**Sphere surface** centers the coordinates before normalizing each point to unit length. This avoids the origin-dependent patch produced by normalizing uncentered UMAP coordinates. Radial normalization changes distances and can change neighborhoods; use **Inside globe** with **Sphere Dimensions = 3** when preserving the 3D layout matters. A point exactly at the centroid remains at the origin because it has no radial direction. Clusters are not artificially spread to cover the whole sphere.

For UMAP outputs with 4–8 dimensions, the display uses deterministic PCA to obtain three coordinates. This extra projection loses information. The n-dimensional UMAP result is retained, and optional quality scores distinguish it from the displayed coordinates.

## Light and Dark Appearance

Open the app's top-right **⋮ → Settings → Choose app theme** selector and choose **Light**, **Dark**, or **Use system setting**. The native Streamlit selector applies the palettes in `.streamlit/config.toml` across the page, sidebar, tables, Plotly chart, and ScatterGL view. Theme changes keep the current selection and camera; peptide colors remain blue for AMP, red for non-AMP, and grey for unlabeled. Each browser controls its own preference.

## Performance

The app fits 2D for selection and the chosen 3D–8D projection for the globe. In automatic mode each fit resolves settings for its own dimension, the selected method, and the fingerprint of the exact validated fit matrix. Changing the globe dimension loads settings for that dimension and reuses the 2D fit. The sidebar identifies the settings source for each fit.

* A matching study takes priority. For the full bundled Veltri reference, the November 24, 2026 presets supply 2D UMAP and 3D/4D densMAP settings when the method and embedding shape match. These presets predate fingerprinted studies and record trustworthiness using Euclidean input distances. Live app scores use cosine input distances. Other unmatched fits use built-in settings.
* The controls show values for the current globe dimension. **Apply projection settings** uses the edited values for both fits and keeps the override when the globe dimension changes. **Use study settings** restores automatic resolution.
* Projection results are saved in `.cache/projections/` and reused for matching embedding contents, parameters, and scientific-library versions, including after restarting the app.
* Display changes and selections reuse the cached fits. Fits use a fixed random seed and all fit rows. The first unseen configuration takes time for UMAP/Numba startup and fitting.

The file restructure changed the paths Joblib uses to look up cached results. After upgrading, the app rebuilds each previously cached projection, quality score, or reference overlay the first time it is requested. Subsequent launches reuse the new entries. You can rerun precomputation for the projections you use and optionally remove `.cache/projections/utils/` to reclaim space from the old cache.

Precompute the default projections before opening the app:

```bash
python scripts/precompute_projections.py
```

To also prepare exact quality scores, or prepare another sphere dimension:

```bash
python scripts/precompute_projections.py --quality
python scripts/precompute_projections.py --dimensions 5
python scripts/precompute_projections.py --method densMAP --dimensions 5
```

The script uses the app's cache and resolves the two fits independently. Pass `--embeddings path/to/embeddings.npy` for a custom matrix. To apply one explicit override to both fits, pass `--params path/to/params.json` and apply the same values in the app. **Clear Cache** clears cached fits and scores along with the in-memory data cache. The next live projection fits again.

### Save and reopen a projection

1. Once the plots are ready, enter a **Projection name** below them. If prompted,
   you can record where the embeddings were computed. Choose **Save on this device**.
2. In the sidebar, pick a projection under **Saved projections on this device**
   and choose **Open**. Use **Refresh** if the entry has yet to appear.
3. In **Display settings**, use **Point layout** to switch between **Inside
   globe** and **Sphere surface**. Choose **Return to workflow** to go back to
   the live workspace.

A saved projection restores the 2D, n-dimensional, and globe coordinates, source
metadata, display settings, fit provenance, and the full selection, including
rows hidden by filters. You can reopen it without uploading the original files or
running a new fit. Browser storage is specific to the site and browser profile on
that device. Clearing that site's browser data removes the saved projections.

### Projection quality

Enable **Calculate exact quality scores** to evaluate the 2D fit, the full n-dimensional fit, and the displayed 3D coordinates after any PCA or surface transformation. Exact trustworthiness requires quadratic pairwise work and scores are cached. The app evaluates all fit rows by default. Overlays evaluate **Reference fit rows** by default, with **Reference and new rows** available as a descriptive score for the combined map. Visibility and selection filters do not change the evaluation rows.

Trustworthiness penalizes points that appear among the nearest neighbors in the projection but rank farther away in the input. Each evaluation uses `k = min(5, (n - 1) // 2)` neighbors for `n` evaluation rows. Cosine distance in the input matches the fitting metric, and projected distances use Euclidean geometry. Earlier scores used Euclidean input distances and are not directly comparable. The score measures local neighborhood agreement. Independent validation is needed to assess AMP biology, density preservation, global geometry, or generalization.

## Data

The main app loads PeptideBERT v2.0 solubility embeddings for Veltri by default (3,556 peptides, 256 dimensions). The files are:

```text
data/embeddings/veltri_peptidebert_sol_v2/veltri_embeddings.npy
data/embeddings/veltri_peptidebert_sol_v2/veltri_metadata.csv
```

It can also read the raw Veltri CSV from:

```text
data/raw/veltri/all_veltri.csv
```

If the default embedding files are not present, restore them before using the default dataset, generate them with the scripts in `scripts/`, or upload custom files through the sidebar.

Custom embeddings can be a 2D `.npy` array, a matrix selected from a `.npz` archive, or a CSV, TSV, or Parquet table with one numeric column per dimension. Each row represents one point. Fitting an independent projection requires at least three rows and two dimensions containing finite real numbers. A Veltri overlay can accept a single query row.

Metadata is optional. For tables, columns outside the selected dimensions are available as metadata. You can also attach a CSV, TSV, or Parquet file. Matching by row order requires one metadata row per embedding in the same order. Matching by identifier accepts shuffled rows and different column names. Both files must contain the same unique, nonblank keys. Matching trims surrounding whitespace, respects case, and preserves leading zeros in text IDs.

Sequence and ID columns are optional. Missing IDs fall back to source row numbers, and repeated IDs retain distinct row identities. Choose the **AMP status column** in the sidebar if needed. Accepted explicit status values are booleans, `1`/`0`, or `AMP`/`Non-AMP` strings, ignoring case, spaces, hyphens, and underscores. Present status columns with missing or invalid values produce an actionable error. Without a status column, peptides are explicitly unlabeled and grey rather than being classified as non-AMP.

Common metadata columns:

```text
id, sequence, label, is_amp
```

or:

```text
peptide_id, sequence, source, AMP
```

## Example Workflow

Select one of three modes in **Choose workflow**:

| Mode | What it does |
| --- | --- |
| Explore a dataset | Fits UMAP or densMAP to Veltri or an uploaded dataset independently. Other encoders and synthetic vectors are supported here. |
| Project onto Veltri | Fits UMAP to Veltri and transforms new data into that reference map. |
| Holdout demo | Splits Veltri or an uploaded dataset, fits UMAP only on reference rows, and transforms the held-out rows. |

Open **How to use PepSpace** in the app for a walkthrough and downloadable
minimal and detailed CSV templates. Once the app is open, upload, inspection,
and export work entirely through the browser.

In either upload workflow, choose **Peptide sequences (.csv)** or **Existing embeddings**.
Sequences are embedded with the same official PeptideBERT v2.0 solubility weights,
residue encoding, and masked-mean pooling as the default reference. Review the
preview and check the suggestions under **Metadata columns**. If needed, change
the separator, header setting, or column mappings. Row-level validation reports
empty sequences, unsupported residues, and length errors before generation.
Select **Generate embeddings** once the uploaded rows pass validation.
The local checkpoint and matching configuration must be present in
`.cache/peptidebert/v2.0/sol/`. Inference runs on CPU and is cached. IDs are
optional and missing IDs use stable row identifiers. Blank AMP labels are
unlabeled. Use **Map AMP values manually** to assign custom codes to AMP,
non-AMP, or unlabeled. Download the embedding/metadata/manifest ZIP to reuse the
results. It includes the original source columns.

Use **Metadata fields to display** to add your own columns to the plot hover and
selection table. Sequence length is derived when the sequence contains residue
letters. **Download selected rows (.csv)** and **Download all projected rows
(.csv)** include the original columns, mapped metadata, and projection coordinates.

Existing vectors from any model can be explored independently. Veltri overlays
additionally require the matching embedding `manifest.json`.
The app compares the checkpoint hash, model, task, encoder configuration, pooling,
encoding, truncation, and feature count. If the manifest supplies an embeddings
hash, the app checks the original NPY bytes or the selected NPY member inside
an NPZ archive. For tables, it checks the selected matrix saved as a contiguous
float32 NPY in file column order.

The default holdout demo holds out 30 peptides with seed 42. Exact duplicate
sequences remain together, so the actual holdout can be slightly larger. If no
sequences are supplied, the split is by row. The reference needs at least three
rows. The split fits UMAP and never retrains PeptideBERT; labels do not enter UMAP.

Under **Layers and labels**, the reference and new data layers each have
visibility, point size, opacity, and an optional custom color. These settings
apply to both plots. Reference points start smaller and faint, and new points
start larger and opaque. Both layers follow **Color by** until you enable a custom
color for that layer. Styling reuses the loaded projection coordinates and keeps
selected source rows. In overlay workflows the globe shows
all visible layers by default. Enable **Filter globe to selection** to restrict it
to selected visible rows. **AMPs only** shows confirmed AMP rows in both plots
and works together with the layer controls. It is available when the dataset
contains confirmed AMP labels. Hidden selected rows remain selected when you
refine the visible selection. **Clear Selection** clears the whole selection.
The selection summary reports visible and hidden counts and totals for AMP,
non-AMP, and unlabeled rows. Selections and exports use dataset identity and
source-row indices, even when peptide IDs repeat.

**Color by** supports AMP status, label, activity, or dataset in both views.
Optional `activity`, `activity_type`, and `pdb_id`/`structure_id` columns appear in
hover details and exports. **2D bubble size** uses a numeric metadata column;
missing, negative, or nonfinite values get the minimum size. Example CSV:

```csv
id,sequence,activity,measurement,pdb_id
example-1,KWKLFKKIGAVLKVL,antibacterial,2.5,
```

The optional **Inspect a molecular structure (PDB)** panel shows alpha-carbon
positions from the first model in a supplied PDB file, colored by chain. It does
not predict structures or infer a link to an embedding point. Molecular positions
are distinct from UMAP/globe coordinates.

### Fitted reference maps

Reference fitting and query transformations have separate persistent caches in
`.cache/projections/`, keyed by inputs, parameters, and library versions. Changing
queries reuses the reference model. The original reference coordinates stay fixed;
for the globe, PCA, centering, and scale are fitted on reference coordinates only.
New points may lie outside the reference globe. Plot bounds include all loaded
points so hiding a layer does not change the frame.

**Prepare fitted reference map download** packages the 2D and selected n-dimensional UMAP
reducers, reference coordinates, reference identities, display transformation,
and provenance into a `.joblib` file. The app reuses its own local cached models
automatically; it does not accept uploaded pickle/joblib files. A trusted exported
bundle can be reused in Python with the same library versions:

```python
import joblib
import numpy as np

bundle = joblib.load("pepspace_reference.joblib")  # Only load trusted files.
new_vectors = np.load("embeddings.npy", allow_pickle=False)
new_2d = bundle["models"][2]["reducer"].transform(new_vectors)
```

This requires the same embedding method as the reference. densMAP does not
support transforming unseen data, so reference overlays and holdout demos use
standard UMAP. **Download all projected rows (.csv)** exports reference and query
coordinates with their identities, independently of current visibility. Selection
JSON exports also include the split, embedding provenance, and display transform.

The 3D component includes vendored browser dependencies: ScatterGL 0.0.13 and Three.js 0.125.2 in `pepspace/components/globe/frontend/vendor/`, with their upstream licenses in `SCATTER_GL_LICENSE` and `THREE_LICENSE`. They are served locally; running the app requires no CDN connection or npm installation.

Both selection JSON exports include every selected peptide, including rows hidden by a layer or AMP filter. They record selected IDs and row indices, visible and hidden counts, hidden row indices, and active visibility filters. Schema version 2 provenance includes dataset and fit-matrix fingerprints, source paths, embedding shape and dtype, scientific-library versions, and the settings and source for each fit. When calculated, quality scores include the evaluation scope, row count, metrics, and neighborhood size. Globe exports contain both the displayed coordinates and the original n-dimensional coordinates for selected rows. Keep the original embedding and metadata files in their original row order alongside an export to reproduce a run.

## Project Structure

```text
Pepspace-Visualization/
  app.py                         Streamlit entry point
  README.md                      Project documentation
  LICENSE                        Project license
  requirements.txt               Python dependencies
  .gitignore                     Local artifacts and generated outputs
  .streamlit/config.toml          Light and dark themes
  pepspace/
    paths.py                     Default dataset and example paths
    datasets/                    Validation, uploads, PeptideBERT, and holdout workflows
    projections/                 Fitting, study settings, caching, and display geometry
    ui/                          Workflow and plot controls, 2D scatter, selection, exports, and structure inspector
    components/
      globe/                     Python bridge, renderer, geometry, and vendored assets
      local_projections/         Python bridge and browser storage for saved maps
  data/
    raw/veltri/                  Source Veltri metadata
    embeddings/                  Bundled Veltri matrix, metadata, and manifest
    examples/                    Example embeddings for uploads
  optuna_results/
    2d_params.json               November 24, 2026 UMAP preset
    3d_params.json               November 24, 2026 densMAP preset
    4d_params.json               November 24, 2026 densMAP preset
    studies/                     Fingerprinted study records as they are generated
  scripts/                       Data preparation, precomputation, and optimization
  tests/                         Dataset, projection, UI, and component regression tests
  docs/figures/                  Presentation diagrams
  selections/                    Generated selection exports (ignored)
  .cache/                        Local checkpoints and projection caches (ignored)
```

See the [methodology slide](docs/figures/methodology_slide.html) and [pipeline figure](docs/figures/pipeline_figure.html) for an overview of the two views and projection settings.

## Scripts

### PeptideBERT embeddings

The default Veltri vectors use the official **PeptideBERT v2.0 solubility** checkpoint
and padding-masked mean pooling. To regenerate them, use the command below.
A repository clone does not include trained weights. Official weights are available
in the [authors' GitHub releases](https://github.com/ChakradharG/PeptideBERT/releases/tag/v2.0).
The v2.0 `checkpoints.tar` archive includes `sol`, `hemo`, and `nf` checkpoints
with matching configurations. The extractor supports both the original and v2
configuration/checkpoint layouts. On this machine the downloaded v2 files are
under `.cache/peptidebert/v2.0/` (ignored by Git).

```powershell
.\.venv-x64\Scripts\python.exe scripts/make_peptidebert_embeddings.py --checkpoint "C:\path\to\checkpoint\model.pt"
```

For the downloaded solubility checkpoint:

```powershell
.\.venv-x64\Scripts\python.exe scripts/make_peptidebert_embeddings.py --checkpoint .cache/peptidebert/v2.0/sol/model.pt --output-dir data/embeddings/veltri_peptidebert_sol_v2 --device cpu --batch-size 16
```

This writes `veltri_embeddings.npy`, `veltri_metadata.csv`, and `manifest.json`
under `data/embeddings/veltri_peptidebert_sol_v2/`, the same paths loaded by the app,
projection precomputation, and optimization scripts by default. Existing outputs
are never overwritten; choose a new `--output-dir` to regenerate. Use
`--batch-size` to control memory use.

The extractor matches this repository's custom residue vocabulary, without
inserting CLS/SEP tokens. It uses a padding-masked mean of final encoder residue
states, not classifier probabilities. This is an explicit embedding convention,
not a reproduction of the paper's CLS visualization. It rejects unsupported
residues and overlength sequences, strictly loads all encoder weights without
downloading or substituting base ProtBERT weights, and records checkpoint and
dataset hashes. The checkpoint task (e.g. solubility) describes its training;
Veltri AMP labels remain metadata, not model predictions.

### Projection parameter studies

Run independent Optuna studies for each method and output dimension. These PowerShell commands use the bundled Veltri embeddings and allocate 75 trials to each method/dimension pair.

```powershell
.\.venv-x64\Scripts\python.exe scripts/optimize_umap.py --methods UMAP --dimensions 2 3 4 5 6 7 8 --trials 75
.\.venv-x64\Scripts\python.exe scripts/optimize_umap.py --methods densMAP --dimensions 2 3 4 5 6 7 8 --trials 75
```

Use `--embeddings path/to/embeddings.npy` to study a custom validated matrix. Use `--results-dir optuna_staging` to stage records for review. The app and precompute script look in `optuna_results` by default. Within the results directory, each record is saved at `studies/<veltri|custom>/<fingerprint>/<method>_<dimension>d.json`, with a lowercase method such as `densmap_4d.json`.

Each study maximizes exact fit-row trustworthiness with cosine input distances and Euclidean projected distances. The optimizer seeds both Optuna and UMAP, then refits and scores the winner with the recorded settings before atomically publishing its record. Records capture the matrix fingerprint and shape, method, dimension, score, trial count, search space, fit arguments, seed, metric, timestamp, and library versions. The optimizer leaves the historical parameter files in place.

Useful scripts in this repository:

```text
scripts/make_peptidebert_embeddings.py Generate Veltri embeddings with PeptideBERT
scripts/optimize_umap.py             Run independent UMAP and densMAP parameter studies
scripts/precompute_projections.py    Prepare the app's persistent projection cache
scripts/download_veltri.py          Download the source Veltri dataset
```

## Tests

Run the dataset, settings, quality, geometry, projection-cache, and linked-selection regression checks. Linked-view tests use small temporary datasets and stub projection fitting to exercise Streamlit reruns across 3D–8D.

```bash
python -m unittest discover -s tests -t . -v
```

An optional frontend geometry check uses Node's built-in assertion library:

```bash
node tests/components/test_globe_geometry.cjs
node tests/components/test_globe_layers.cjs
```

Node is not needed to run the app.

## Methods

UMAP is used for nonlinear dimensionality reduction of peptide embedding vectors.

densMAP is a density-preserving extension of UMAP that can better maintain relative cluster density.

Protein language model embeddings convert peptide sequences into numerical vectors suitable for projection and visualization.

The default globe display centers and uniformly scales 3D UMAP outputs. An optional surface display uses radial normalization. Higher-dimensional UMAP outputs use PCA for their 3D display.

## Usage With Custom Datasets

1. Choose **Explore a dataset → Upload my data → Existing embeddings** and upload your file.
2. For a table, preview the rows and select the **Embedding columns**. Names such as `emb_1` and `dim_2` are suggested automatically. The app uses file column order. For a wide matrix, **Select columns to leave out instead** lets you choose the metadata columns. For a headerless CSV or TSV, clear the first-row checkbox. For an NPZ, choose the matrix and optionally a 1D identifier array.
3. If you have a separate metadata file, attach it and choose how to match rows. With identifiers in both files, choose **Identifier** and select the key on each side. A plain NPY matrix uses row order. The preview follows embedding order. If a column name appears in both files, the attached column gets an `attached.` prefix.
4. Under **Metadata columns**, choose any column for ID, label, sequence, or activity. Leave the ID unset to use zero-based row numbers. Review the point preview and click **Project dataset**.

To try a single-file upload, use [sample_embeddings.csv](data/examples/sample_embeddings.csv), also available from **Download example embeddings** in the sidebar. It contains 72 synthetic points with eight dimensions. Use `emb_1` through `emb_8` as the dimensions, `specimen_no` as the ID, and `cohort` as the label. Both plots use the three cohort colors. The numeric `batch_number` is available for bubble size.

## Author

Alejandro Lopez <br>
Faulty Advisor: Jesus Armando Beltran Verdugo<br>
Department of Computer Science<br>
California State University - Los Angeles
