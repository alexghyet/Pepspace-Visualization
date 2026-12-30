# PepSpace methods and reproducibility

[Return to the quick start](../README.md)

## Sequence embeddings

The [Veltri reference](../data/embeddings/veltri_peptidebert_sol_v2/) includes
the embedding matrix, row-aligned metadata, and a manifest recording the model
configuration and file hashes. PepSpace encodes residues without CLS or SEP
tokens and averages the final hidden states over non-padding residues. This
produces one 256-dimensional vector per peptide.

To generate embeddings from a sequence CSV, download `checkpoints.tar` from
the [PeptideBERT v2.0 release](https://github.com/ChakradharG/PeptideBERT/releases/tag/v2.0).
Place the solubility checkpoint and its matching configuration at these paths
relative to the repository root.

```text
.cache/peptidebert/v2.0/sol/model.pt
.cache/peptidebert/v2.0/sol/config.yaml
```

Choose **Peptide sequences (.csv)**, map the sequence column, review the
preview, and select **Generate embeddings**. Inference runs on CPU.
**Download embeddings + metadata** saves the vectors, metadata, and
`manifest.json` together. Keep these files together for future Veltri overlays.
Matching the vector length alone is insufficient. PepSpace also checks the
model, checkpoint, encoding, and pooling against the reference manifest.

## Projection and display

PepSpace fits the 2D map and the 3D–8D projection separately using cosine
distance. UMAP emphasizes local neighborhoods. densMAP also aims to preserve
relative local density. Under **Projection settings**, the app reports the
settings source for each fit. **Apply projection settings** applies your edits
to both fits. **Use study settings** restores automatic selection.

| Globe setting | Effect on interpretation |
| --- | --- |
| **Inside globe**, 3D | Centering and uniform scaling preserve relative distances within the 3D projection. |
| 4D–8D | Principal component analysis (PCA) reduces the result to three display axes. This can change which points appear close. |
| **Sphere surface** | Moving points onto the surface discards radial distance and can change neighborhoods. |

For **Project onto Veltri** and **Holdout demo**, UMAP fits only the reference
rows and transforms the remaining rows into that map. The globe also derives
its display transformation from the reference rows. New points can fall
outside the globe. The holdout split uses seed 42 by default and keeps
duplicate sequences together when sequences are available.

## Check neighborhood preservation

Enable **Calculate exact quality scores** to compare trustworthiness for the
2D map, the full 3D–8D projection, and the displayed globe. Higher scores
indicate fewer misleading neighbors. A drop between the full projection and
the globe suggests the display transformation changed local neighborhoods.

The score compares cosine distances in the embeddings with Euclidean distances
in the projection, using `k = min(5, (n - 1) // 2)` for `n` evaluated rows.
Overlays default to **Reference fit rows**. Choose **Reference and new rows**
to describe the combined map. Selections and visibility filters leave the
evaluation rows unchanged. Older Veltri presets used Euclidean input distances,
so their scores are not directly comparable with current scores.

## Save a run

- **For analysis**, download selected rows or all projected rows as CSV.
  Selection exports include selected rows hidden by filters.
- **For reproducibility**, choose **Save 2D Selection** or **Save 3D Sphere
  Coordinates**. Keep the JSON in `selections/` alongside the original inputs
  in their original row order. It records row identities, data fingerprints,
  fit parameters, library versions, and any calculated quality scores.
- **To resume locally**, enter a projection name and choose **Save on this
  device**. Reopen it from the sidebar in the same browser profile. Clearing
  site data removes these saved projections.
- **To reuse an overlay in Python**, choose **Prepare fitted reference map
  download** and download the resulting `.joblib` bundle. It contains both
  UMAP models, reference coordinates, the globe transformation, and provenance.

## Optional commands

Run these from the repository root with your virtual environment active.
The first command prepares the projection cache. The second runs 75 Optuna
trials per dimension to maximize trustworthiness on the fit rows and writes
study records under `optuna_results/studies/`.

```sh
python scripts/precompute_projections.py --quality
python scripts/optimize_umap.py --methods UMAP --dimensions 2 3 --trials 75
```

Both commands accept `--embeddings path/to/embeddings.npy` for a custom matrix.
To regenerate the Veltri embeddings, choose a new output directory to preserve
the bundled files.

```sh
python scripts/make_peptidebert_embeddings.py --checkpoint .cache/peptidebert/v2.0/sol/model.pt --output-dir .cache/veltri_rebuilt --device cpu
```

Run the Python tests and optional Node.js checks with the commands below.

```sh
python -m unittest discover -s tests -t . -v
node tests/components/test_globe_geometry.cjs
node tests/components/test_globe_layers.cjs
```
