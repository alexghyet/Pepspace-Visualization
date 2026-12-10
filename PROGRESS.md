# PepSpace remediation handoff

## Researcher upload and onboarding

- Investigation started. The upload workflow already shares column selectors, validates embedding alignment, and preserves source metadata. The sequence CSV path needs a visible preview, row-level preflight validation, and support for optional and custom AMP labels. The projection views need selectable display fields and browser downloads for selected rows.
- Checked for `AGENTS.md` at the repository root and in its parent paths. No applicable file was found. Reviewed the existing handoff, encoder, upload parsers, selection exports, and tests before editing.
- Added sequence CSV previews and format controls, encoder preflight checks, explicit AMP mapping, a browser guide and templates, and source metadata display and downloads. The implementation uses the existing encoder and projection paths. Synthetic regression validation is in progress.
- The upload regressions exercised the preflight, missing labels, existing embedding and Veltri workflows, and source metadata details. One test needed to send the same explicit “Use row numbers” option as the browser. The real local checkpoint produced finite embeddings for three synthetic sequence rows.
- Full discovery caught a 2D selection regression when every sequence length was missing. The nullable length column could change the chart identity between reruns. Lengths now use integers and explicit missing values, and the existing linked-view regression passes in isolation.
- Final validation passed all **95 Python tests**, both Node globe suites, the JavaScript syntax check, and `git diff --check`. A read-only check confirmed that the bundled Veltri metadata and manifest align with all 3,556 embeddings. Streamlit UI coverage used AppTest and the globe tests ran in Node.
- Sequence uploads require a configured PeptideBERT checkpoint on the app host. Single-peptide uploads use **Project onto Veltri**. Independent maps require three points, and holdout demos require four. The changes are local and uncommitted.

## Project context

PepSpace explores local neighborhoods of peptide embeddings in a 2D selection plot and a 3D globe. The bundled reference is a 3,556 × 256 PeptideBERT solubility embedding matrix. Streamlit prepares the dataset, resolves projection settings and calls cached fits. For overlays, a separate fitted UMAP reducer transforms queries. PCA, centering and scaling for globe display use the reference fit. Source-row identity links both views to selection exports.

The scope covers evaluation, parameter discovery and storage, selection integrity, and regression validation. The original independent review was not attached. The eight numbered entries below reconstruct its topics from the user's phase requirements. Priority is the implementation team's assessment.

## Overall progress

| Phase | Status |
|---|---|
| 0 · Investigation and baseline | Completed — validated |
| 1 · Scientific correctness | Completed — validated |
| 2 · Data integrity | Completed — validated |
| 3 · Optimization | Completed — validated |
| 4 · User experience | Completed — validated |
| 5 · Regression validation | Completed — validated |
| 6 · Coordinator final diff and scientific review | Completed — validated |
| 6 · Full independent Astra review | Completed — validated |

## Findings tracker

All eight entries passed regression validation. The original priorities and numbering remain unverified.

| # · Priority | Finding and initial validation | Files and resolution | Regression coverage and residual concern |
|---|---|---|---|
| 1 · High | Quality scores were not comparable. **Partially confirmed.** Both paths already used Euclidean input distances. Only the app/precompute tied evaluation k to the fit. | embedding_runtime.py, app.py, both projection scripts. One evaluator uses cosine input ranks and bounded, independent k. Overlays identify reference and combined scores. | test_quality, test_linked_views, test_optimization_studies. Historical scores belong to a different protocol. |
| 2 · High | Method and dimension were conflated. **Confirmed.** One winner per dimension competed across methods, then both views loaded the 3D winner. For overlays the method was overwritten. | projection_settings.py, optimizer, precompute, app.py, reference_projection.py, workflow*.py. Resolve each fit independently. Use UMAP for transformed data and export the actual reducers/settings. | test_projection_settings, test_linked_views, test_reference_workflow, test_overlay_ui. Unhashed legacy presets have limited provenance. |
| 3 · High | Custom runs could overwrite Veltri results and lacked reproducibility metadata. **Confirmed.** | optimize_umap.py, projection_settings.py. Namespace by input source and exact matrix fingerprint. Record fit arguments, evaluation, trials, versions, and associated embedding manifest where available. | test_optimization_studies covers same-shaped custom inputs and incompatible records. An unknown encoder remains unknown. |
| 4 · Medium | The min_dist search stopped at 0.5. **Confirmed.** | projection_settings.py and optimizer. Search 0–1 with spread fixed at 1. Separate studies for each method and dimension. | test_optimization_studies. A wider search provides no evidence of a better score by itself. |
| 5 · High | Interrupted writes could truncate the previous result. **Confirmed.** | optimize_umap.py. Verify completed trials, refit the winner, serialize to a same-directory temporary file, flush, fsync and replace. | test_optimization_studies exercises replay, interrupted/incomplete publication and replacement failures. Trials of an unfinished in-memory study need rerunning. |
| 6 · High | Filters could lose selected rows and exports lacked filter context. **Partially confirmed.** Ordinary toggles already preserved selections. Subsequent edits could discard hidden rows. | app.py and globe.js. Merge edits to visible selections with hidden rows. Explicit clear clears all. Export filters, counts, row identities and coordinates. | test_overlay_ui, test_linked_views, test_globe_layers.cjs. IDs may repeat, so row indices identify points. |
| 7 · Medium | AMPs-only availability and empty states were misleading. **Partially confirmed.** Unlabeled datasets already disabled the filter, but all-negative datasets enabled it. | app.py and globe.js. Require a positive label, reset stale state, show visible and hidden counts and explain empty views. | test_overlay_ui and Node layer checks. Labels are supplied metadata. |
| 8 · Low | The default-dimension comment had stale instructions and broken encoding. **Confirmed.** | optimize_umap.py. Removed obsolete instructions. CLI help and README describe dimensions and the 3D default. | CLI parsing, optimizer command examples and source inspection. |

## Completed work

- Inspected repository structure, existing working diff, tests, overlay compatibility checks, UMAP fits, and selection bridges. No repository AGENTS.md was found.
- Preserved baseline edits in app.py, scripts/optimize_umap.py, tests/test_overlay_ui.py, optuna_results/2d_params.json through 4d_params.json, and the untracked backups directory. The remediation has not written to those result files.
- Added exact-matrix study discovery, separate fit settings in the app and precomputation, and scope-aware quality evaluation. The explicit manual settings form still applies a shared override.
- Added additive selection provenance and tested hidden-row retention in both views. Removed a stale precomputation example after independent review.
- Final diff review traced parameter selection through both fits, fitted-map bundles, quality scores and JSON exports. The original results and their backups still carry their original modification dates. The November optimization log ends with the saved 4D winner. No interrupted study or temporary result remains from this work in optuna_results.

## Scientific and architectural decisions

- Evaluate trustworthiness at `k = min(5, (n - 1) // 2)` for at least three evaluation rows. This satisfies scikit-learn's strict bound and keeps the same local scale while varying fit hyperparameters. Cosine matches the embedding metric used by both reducers. Output-distance ranks are Euclidean. Compare scores only for the same input rows/order, metric, k, output representation, fit settings, seed and software environment when reproducing a study.
- Filter visibility never defines the evaluation set. Reference-only scoring can reproduce the fitting objective. Combined reference/query scores and scores after PCA or radial normalization describe different representations. Trustworthiness alone does not validate density, global structure, AMP function or predictive generalization.
- Separate UMAP and densMAP by method, dimension and matrix. SHA-256 covers shape and ordered float32 values. The fitted-map bundle retains per-dimension constructor arguments. New data never enter the reference reducer or the display transform fit. Manifests compare encoder, checkpoint, pooling, encoding, truncation, network and width; an optional file hash binds the declaration to specific bytes.
- With an exact-study miss, the bundled reference can use historical parameters whose shape, method and dimension match, labeled unverified. Git history (14a623e, 18a33c2) shows the 5D–7D presets predate the current embedding matrix. Shape-free files remain readable as explicit overrides. Manual settings and historical scores are never published as new study results.
- Fit and sampler seeds are 42. Search n_neighbors up to the smaller of 50 and n−1, min_dist across 0–1 with spread 1, and dens_lambda across 0.1–0.3 for densMAP. Small fits use random initialization when spectral initialization lacks sufficient rows. A replay checks reproducibility on the same data. It is not independent scientific validation.
- Library references for future review: [scikit-learn trustworthiness](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html) and [UMAP transformation of new data](https://umap-learn.readthedocs.io/en/latest/transform.html).

## Modified files

| Files | Purpose | Validation |
|---|---|---|
| app.py | Settings, per-view fits, quality scopes, filtering, exports | Streamlit regressions |
| utils/embedding_runtime.py | Shared exact evaluator and cache | Quality tests and tiny real fits |
| utils/projection_settings.py | Typed study records, matrix identity and lookup | Study and settings tests |
| scripts/optimize_umap.py | Independent studies, replay and atomic persistence | Study, manifest and completed-trial tests passed |
| scripts/precompute_projections.py | Match app fits and report evaluation protocol | CLI regressions |
| utils/workflow.py, utils/workflow_ui.py | Full-reference provenance and manifest checks | Upload and reference tests |
| utils/reference_projection.py | Per-dimension fitted-map export | Reference workflow tests |
| utils/globe_frontend/globe.js | Browser selection edits and explicit clear | Node layer checks |
| tests/test_quality.py, tests/test_optimization_studies.py | New metric, study and atomicity regressions | Passed in final discovery |
| tests/test_linked_views.py, tests/test_overlay_ui.py | App reruns, hidden exports, controls, fit settings and evaluation | Streamlit regressions |
| tests/test_projection_settings.py, tests/test_reference_workflow.py | Parameter resolution, CLI, fit/transform isolation and bundle tests | Python regressions |
| tests/test_globe_layers.cjs | Browser mapping and explicit vs gesture clear | Node checks |
| README.md, PROGRESS.md | Usage, scientific interpretation, handoff and validation history | Documentation inspection |

## Testing and validation

- Baseline on the original working tree: **65/65 Python tests passed**, both Node scripts passed.
- Interim run: **76/76 Python tests passed** before the optimizer test module entered discovery. An earlier interim CLI test fixture omitted dens_lambda, was corrected, and passed on rerun.
- Real UMAP and densMAP at 2D and 8D on seeded synthetic matrices with 3, 4 and 10 rows produced finite coordinates and scores in all 12 configurations. In an isolated temporary directory, one CLI trial per method on a seeded 32 × 8 synthetic matrix was replayed by the optimizer, then loaded and scored through the application's projection runtime. Both scores matched the published records to an absolute tolerance of 1e−12. Changing three query vectors left the real UMAP reference coordinates identical.
- Before the independent review fixes, 87/87 Python tests and both Node suites passed. After the fixes, **89/89 Python tests and both Node suites passed**. Git diff whitespace validation passed. Astra independently passed the three targeted regressions and confirmed that the runtime records the SciPy version. Joblib emitted a Windows core-count fallback warning and Streamlit emitted test-harness context warnings.
- On the packaged matrix, all-row, self-excluded nearest-five cosine and Euclidean sets shared 73.94% of neighbors (958 of 3,556 sets identical, float64 calculations with stable row-index tie ordering). This supports making the evaluation metric explicit. Read-only lookup against the actual Veltri files yielded legacy UMAP for 2D, legacy densMAP for 3D and 4D, and built-in settings elsewhere. No new full-data scores were generated.
- Final suite command and frontend checks (PowerShell from the repository root):

```powershell
.\.venv-x64\Scripts\python.exe -m unittest discover -s tests -v
node tests/test_globe_geometry.cjs
node tests/test_globe_layers.cjs
git diff --check
```

## Remaining work

- [x] Check the latest optimizer manifest/trial validation and the real temporary-directory CLI/application score replay.
- [x] Run complete Python discovery and both Node suites against the final tree.
- [x] Inspect the final changes, confirm the original parameter files and backups are intact, and record results.
- [x] Address the resumed independent review's four reproducibility findings. Reference bundles record random initialization for small fits. Quality exports record the globe fit dimension and layout. Precomputation uses per-fit defaults when automatic settings are invalid. SciPy participates in runtime cache identity and export provenance.
- [x] Verify the four fixes with the independent reviewer and record the final suite results.

Research follow-up: to obtain current Veltri winners, run the studies below. The acceptance criterion for each record is a matching fit-matrix fingerprint, method, dimension, evaluation protocol and successful fixed-seed replay. For a score comparison across methods also match the trial budget, software versions and fit rows.

## Blockers and limitations

The original review's wording and numbering are unavailable. GPT-6.2 Astra High signed off after rechecking all four fixes. No independent review findings remain open. The current tree has no full-budget Veltri study under the new protocol. Older manifests without a vector hash document the encoder by declaration.

## Session handoff

The requested implementation and final local validation are complete as of 2026-12-09. The working tree is uncommitted. No operation needs resuming. For a new session, check `git status --short`, inspect the diff, and run the tests above if the tree has changed. To generate the scientific studies later, use:

```powershell
.\.venv-x64\Scripts\python.exe scripts/optimize_umap.py --methods UMAP --dimensions 2 3 4 5 6 7 8 --trials 75
.\.venv-x64\Scripts\python.exe scripts/optimize_umap.py --methods densMAP --dimensions 2 3 4 5 6 7 8 --trials 75
```

## Session history

- 2026-12-09: Baseline recorded. Astra High reviewed methodology and architecture. Sol High implemented studies and provenance, Sol Medium implemented selection and regression tests, and Sol Low updated README. Work stayed local.
- 2026-12-09: Independent Astra High review identified a misleading legacy-command example, now removed. Coordinator resumed the final review and handoff after the usage-limit interruption.
- 2026-12-09: Coordinator verified the actual bundled profile resolution, completed the diff review, confirmed real CLI/application score replay, and recorded 87 passing Python tests and two passing Node suites. The host did not expose the coordinator's exact model variant or effort.
- 2026-12-09: GPT-6.2 Astra High completed the independent Phase 6 review and signed off after verifying four reproducibility fixes. GPT-6.2 Sol applied the fixes and reran the complete validation suite.
