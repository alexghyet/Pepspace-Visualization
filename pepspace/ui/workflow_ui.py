"""Streamlit inputs for independent datasets, uploads, and reference overlays."""

from io import BytesIO
import hashlib
import json
from pathlib import Path
import zipfile

from joblib import hash as joblib_hash
import numpy as np
import pandas as pd
import streamlit as st

from pepspace.datasets.dataset import (
    amp_tokens, build_plot_dataframe, resolve_amp_labels, standard_amp_labels, validate_embeddings, validate_row_alignment,
)
from pepspace.datasets.embedding_upload import (
    TABLE_FORMATS, array_identifiers, attach_metadata, npz_member_bytes, npz_members,
    read_npy, read_table, split_embedding_table, suggested_dimensions,
)
from pepspace.datasets.peptidebert import embed_sequences, load_encoder, read_encoder_config, sequence_issues
from pepspace.paths import (
    CHECKPOINT_PATH, EMBEDDINGS_PATH, EXAMPLE_EMBEDDINGS_PATH, MANIFEST_PATH,
    METADATA_PATH, PROJECT_ROOT, VELTRI_PATH,
)
from pepspace.datasets.workflow import (
    Workflow, check_compatibility, combine_workflow, default_columns,
    holdout_indices, plot_metadata, read_manifest,
)

EXPLORE = "Explore a dataset"
OVERLAY = "Project onto Veltri"
HOLDOUT = "Holdout demo"

read_upload_table = st.cache_data(max_entries=6, show_spinner=False)(read_table)
unpack_member = st.cache_data(max_entries=4, show_spinner=False)(npz_member_bytes)
validate_sequences = st.cache_data(max_entries=8, show_spinner=False)(sequence_issues)


@st.cache_data(max_entries=8)
def read_embeddings(contents, min_rows=3):
    return validate_embeddings(read_npy(contents), min_rows=min_rows)


@st.cache_data(max_entries=4, show_spinner=False)
def selected_table_embeddings(source_key, dimensions, min_rows, _table):
    """Cache by file digest and parsing options while reusing the table already open for preview."""
    return split_embedding_table(_table, dimensions, min_rows)


@st.cache_data(max_entries=8)
def read_metadata(contents):
    frame = pd.read_csv(BytesIO(contents))
    if frame.empty:
        raise ValueError("The metadata CSV needs at least one row.")
    return frame


@st.cache_resource(max_entries=1)
def cached_encoder(checkpoint, config, revisions, expected_hash, expected_config):
    return load_encoder(checkpoint, config, expected_hash=expected_hash, expected_config=expected_config)


@st.cache_data(max_entries=8)
def generated_embeddings(sequences, checkpoint, config, revisions, expected_hash, expected_config):
    encoder = cached_encoder(checkpoint, config, revisions, expected_hash, expected_config)
    progress = st.progress(0., text="Generating PeptideBERT embeddings on CPU…")
    try:
        return embed_sequences(sequences, encoder, progress=lambda done, total: progress.progress(done / total))
    finally:
        progress.empty()


def embedding_archive(X, meta, manifest):
    """A reusable upload pair and matching provenance, preserving CSV row order."""
    array = BytesIO()
    np.save(array, X)
    metadata = meta.to_csv(index=False).encode("utf-8")
    manifest = {**manifest, "shape": list(X.shape), "dataset_sha256": hashlib.sha256(metadata).hexdigest(),
                "embeddings_sha256": hashlib.sha256(array.getvalue()).hexdigest()}
    stream = BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("embeddings.npy", array.getvalue())
        archive.writestr("metadata.csv", metadata)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    return stream.getvalue()


def column_controls(meta, key, id_hint=None, *, expanded=False):
    columns = default_columns(meta)
    if not len(meta.columns):
        return columns
    if id_hint is not None:
        columns["id_col"] = id_hint
    options = [None, *meta.columns]
    with st.sidebar.expander("Metadata columns", expanded=expanded):
        for field, label in (("id_col", "ID column"), ("seq_col", "Sequence column"), ("label_col", "Label column"),
                             ("amp_col", "AMP status column"), ("activity_col", "Activity column"),
                             ("structure_col", "Structure ID column")):
            fallback = "Use row numbers" if field == "id_col" else "None"
            columns[field] = st.selectbox(
                label, options, index=options.index(columns[field]), key=f"{key}_{field}",
                format_func=lambda value, empty=fallback: empty if value is None else str(value),
            )
        amp_col = columns["amp_col"]
        if amp_col is not None:
            columns["amp_mapping"] = amp_mapping_controls(meta[amp_col], f"{key}_{amp_col}")
    return columns


def amp_mapping_controls(values, key):
    tokens = amp_tokens(values)
    choices = sorted(set(tokens) - {""})
    if not choices:
        return None
    standard = standard_amp_labels(pd.Series(choices))
    has_unknown = standard.isna().any()
    custom = st.checkbox("Map AMP values manually", value=bool(has_unknown), key=f"{key}_custom_amp",
                         help="Use this for custom codes or when the standard interpretation differs from your dataset.")
    if not custom:
        return None
    st.caption("Assign only values whose meaning you know. Blank cells are unlabeled.")
    positive = st.multiselect("Values for AMP", choices, default=[token for token, label in zip(choices, standard) if label is True],
                              key=f"{key}_amp_positive")
    negative = st.multiselect("Values for non-AMP", choices, default=[token for token, label in zip(choices, standard) if label is False],
                              key=f"{key}_amp_negative")
    unlabeled = st.multiselect("Values for unlabeled", choices, key=f"{key}_amp_unlabeled")
    conflicts = (set(positive) & set(negative)) | (set(unlabeled) & (set(positive) | set(negative)))
    if conflicts:
        st.warning("Assign each AMP value to only one group.")
    mapping = {**dict.fromkeys(positive, True), **dict.fromkeys(negative, False), **dict.fromkeys(unlabeled, None)}
    return {value: label for value, label in mapping.items() if value not in conflicts}


def validate_upload_rows(meta, columns, sequence_errors=None):
    issues = {row: [message] for row, message in (sequence_errors or {}).items()}
    if columns["amp_col"] is not None:
        labels = meta[columns["amp_col"]]
        _, invalid = resolve_amp_labels(labels, mapping=columns.get("amp_mapping"), allow_unlabeled=True)
        for row in np.flatnonzero(invalid.to_numpy()):
            issues.setdefault(row, []).append(f"AMP value {labels.iloc[row]!r} needs a mapping.")
    st.write(f"**{len(meta) - len(issues):,} valid · {len(issues):,} invalid peptides**")
    if issues:
        st.caption("Data row 1 is the first peptide row in your file. The count excludes column headers.")
        st.dataframe(pd.DataFrame([{"Data row": row + 1, "Issue": " ".join(issues[row])} for row in sorted(issues)]),
                     hide_index=True)
        st.error("Correct the listed rows in your file or update the column and AMP mappings before continuing.")
        st.stop()


def show_metadata_preview(meta, columns, title, *, expanded):
    with st.expander(title, expanded=expanded):
        preview = meta.head(5).copy()
        ids = build_plot_dataframe(preview, id_col=columns["id_col"])["id"]
        if len(preview.columns):
            preview.index = pd.Index(ids, name="Mapped point ID")
            st.dataframe(preview)
            st.caption(f"Found {len(meta.columns):,} metadata columns and {len(meta):,} data rows. Review the suggestions under Metadata columns.")
        else:
            st.dataframe(ids.to_frame("Point ID"), hide_index=True)


def load_veltri(root):
    X = read_embeddings((root / EMBEDDINGS_PATH).read_bytes())
    meta = read_metadata((root / METADATA_PATH).read_bytes())
    validate_row_alignment(X, meta)
    return X, meta


def reference_manifest(root):
    contents = (root / EMBEDDINGS_PATH).read_bytes()
    manifest = read_manifest((root / MANIFEST_PATH).read_bytes(), contents)
    if manifest.get("shape") != list(read_embeddings(contents).shape):
        raise ValueError("The Veltri manifest shape does not match its reference embedding matrix.")
    return manifest


def table_input(upload, key):
    file_format = Path(upload.name).suffix.lower().lstrip(".")
    has_header = True
    if file_format in ("csv", "tsv"):
        has_header = st.sidebar.checkbox(f"First row of {upload.name} contains column names", value=True, key=f"{key}_header")
    separator = None
    if file_format == "csv":
        delimiters = {"Comma": ",", "Semicolon": ";", "Tab": "\t"}
        delimiter = st.sidebar.selectbox(f"Separator in {upload.name}", list(delimiters), key=f"{key}_separator")
        separator = delimiters[delimiter]
    try:
        frame = read_upload_table(upload.getvalue(), file_format, has_header, separator)
    except pd.errors.ParserError as error:
        raise ValueError(f"Could not read {upload.name}. Check the separator and make sure data rows have the same columns. {error}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"Could not read the text in {upload.name}. Save it as a UTF-8 CSV or TSV and upload it again.") from error
    return frame, file_format, (has_header, separator)


def embedding_input(upload, key, min_rows):
    contents = upload.getvalue()
    suffix = Path(upload.name).suffix.lower()
    if suffix.lstrip(".") in TABLE_FORMATS:
        table, file_format, dialect = table_input(upload, key)
        with st.expander("Embedding file preview", expanded=True):
            st.dataframe(table.head(5), hide_index=True)
        suggestions = suggested_dimensions(table.columns)
        if st.sidebar.checkbox("Select columns to leave out instead", key=f"{key}_exclude"):
            omitted = st.sidebar.multiselect(
                "Columns to keep as metadata", table.columns,
                default=[c for c in table if c not in suggestions] if suggestions else [],
                key=f"{key}_{dialect}_omitted",
                help="All remaining columns will be used as embedding dimensions.")
            chosen = set(table.columns) - set(omitted)
        else:
            chosen = set(st.sidebar.multiselect(
                "Embedding columns", table.columns, default=suggestions,
                key=f"{key}_{dialect}_dimensions",
                help="Choose one numeric column per dimension. Other columns stay available as metadata."))
        dimensions = tuple(column for column in table if column in chosen)
        if len(dimensions) < 2:
            st.info("Choose at least two numeric embedding columns in the sidebar.")
            st.stop()
        X, inline = selected_table_embeddings((key, file_format, dialect), dimensions, min_rows, table)
        return X, inline, None, (dialect, dimensions)

    member = id_member = None
    npy_bytes = contents
    if suffix == ".npz":
        members = npz_members(contents)
        default = next((i for i, name in enumerate(members) if name.casefold() in ("embeddings", "x")), None)
        member = st.sidebar.selectbox("Embedding array", members, index=0 if len(members) == 1 else default,
                                      placeholder="Choose the 2D array", key=f"{key}_array")
        if member is None:
            st.info("Choose the array containing your embedding matrix.")
            st.stop()
        limit = st.get_option("server.maxUploadSize") * 1024**2
        npy_bytes = unpack_member(contents, member, limit)
        others = [name for name in members if name != member]
        if others:
            id_member = st.sidebar.selectbox("Identifier array (optional)", [None, *others], key=f"{key}_ids",
                                             help="Choose a one-dimensional array with one ID per embedding row.")
    X = read_embeddings(npy_bytes, min_rows=min_rows)
    inline = pd.DataFrame(index=pd.RangeIndex(len(X)))
    if id_member is not None:
        inline = array_identifiers(unpack_member(contents, id_member, limit), id_member, len(X))
    with st.expander("Embedding file preview"):
        st.dataframe(pd.DataFrame(X[:5, :8], columns=[f"Dimension {i + 1}" for i in range(min(8, X.shape[1]))]),
                     hide_index=True)
    return X, inline, npy_bytes, (member, id_member)


def metadata_input(inline, upload, key, id_hint):
    if upload is None:
        return inline, id_hint, None
    additional, _, dialect = table_input(upload, key)
    left_key = right_key = None
    if len(inline.columns):
        alignment = st.sidebar.radio("Match metadata by", ["Row order", "Identifier"], key=f"{key}_alignment")
        if alignment == "Identifier":
            left_default = id_hint or default_columns(inline)["id_col"] or inline.columns[0]
            left_options = list(inline.columns)
            left_key = st.sidebar.selectbox("ID in embeddings", left_options, index=left_options.index(left_default))
            right_options = list(additional.columns)
            right_default = left_key if left_key in right_options else default_columns(additional)["id_col"]
            right_key = st.sidebar.selectbox("ID in metadata", right_options,
                                             index=right_options.index(right_default) if right_default else 0)
            id_hint = left_key
    if left_key is None:
        st.sidebar.caption("Matching by row order pairs the first metadata row with the first embedding, and so on.")
    meta = attach_metadata(inline, additional, left_key, right_key)
    return meta, id_hint, (dialect, left_key, right_key)


def upload_manifest(X, npy_bytes, reference):
    upload = st.sidebar.file_uploader(
        "Embedding manifest (.json)" + (" — required for overlay" if reference is not None else " — optional"), type=["json"],
    )
    if upload is None:
        if reference is not None:
            st.info("Overlay needs a matching embedding manifest. To fit an independent map, choose Explore a dataset.")
            st.stop()
        return None
    contents = upload.getvalue()
    manifest = read_manifest(contents)
    if manifest.get("shape") != list(X.shape):
        raise ValueError("The manifest shape must match the selected embedding matrix.")
    if manifest.get("embeddings_sha256"):
        if npy_bytes is None:
            # A tabular export can be checked against the project's float32 NPY manifest.
            array = BytesIO()
            np.save(array, np.ascontiguousarray(X), allow_pickle=False)
            npy_bytes = array.getvalue()
        read_manifest(contents, npy_bytes)
    if reference is not None:
        check_compatibility(reference, manifest, X.shape[1])
    return manifest


def precomputed_dataset(reference, min_rows):
    overlay = reference is not None
    if not overlay:
        sample = PROJECT_ROOT / EXAMPLE_EMBEDDINGS_PATH
        st.sidebar.download_button("Download example embeddings", sample.read_bytes(), file_name=sample.name, mime="text/csv")
    upload = st.sidebar.file_uploader("Upload embeddings", type=["npy", "npz", *TABLE_FORMATS])
    if upload is None:
        st.info("Upload a matrix or a table with one embedding vector per row.")
        st.stop()
    key = hashlib.sha256(upload.getvalue()).hexdigest()
    X, inline, npy_bytes, selection = embedding_input(upload, key, min_rows=min_rows)
    sidecar = st.sidebar.file_uploader("Attach metadata (optional)", type=list(TABLE_FORMATS))
    metadata_key = hashlib.sha256(sidecar.getvalue()).hexdigest() if sidecar is not None else None
    id_hint = inline.columns[0] if Path(upload.name).suffix.lower() == ".npz" and len(inline.columns) else None
    meta, id_hint, alignment = metadata_input(inline, sidecar, f"metadata_{key}_{metadata_key}", id_hint)
    validate_row_alignment(X, meta)
    mapping_key = joblib_hash((selection, alignment, tuple(meta.columns), id_hint))
    columns = column_controls(meta, f"map_{key}_{metadata_key}_{mapping_key}", id_hint)
    name = st.sidebar.text_input("Dataset name", value=Path(upload.name).stem).strip() or "My dataset"
    manifest = upload_manifest(X, npy_bytes, reference)
    metadata_file = (sidecar.name, metadata_key) if sidecar is not None else None
    signature = joblib_hash((overlay, key, selection, metadata_file, alignment, manifest))
    pending = st.session_state.get("projected_upload") != signature
    summary = f"{len(X):,} points × {X.shape[1]:,} embedding dimensions"
    st.sidebar.caption(summary)
    show_metadata_preview(meta, columns, "Point preview", expanded=pending)
    validate_upload_rows(meta, columns)
    df = plot_metadata(meta, columns=columns, name=name, role="New" if overlay else "Dataset")
    if st.sidebar.button("Project dataset", type="primary"):
        st.session_state["projected_upload"] = signature
    elif pending:
        st.info("Check the point IDs and metadata in the preview, then select Project dataset.")
        st.stop()
    sources = ([upload.name] if len(inline.columns) else []) + ([sidecar.name] if sidecar is not None else [])
    return X, meta, df, manifest, upload.name, " + ".join(sources) or "Generated row IDs"


def uploaded_dataset(root, reference=None, *, min_rows=3):
    overlay = reference is not None
    min_rows = 1 if overlay else min_rows
    source = st.sidebar.radio("Upload format", ["Existing embeddings", "Peptide sequences (.csv)"],
                              index=1 if overlay else 0, key="upload_format")
    if source == "Existing embeddings":
        return precomputed_dataset(reference, min_rows)
    uploaded_csv = st.sidebar.file_uploader("Upload sequences and metadata (.csv)", type=["csv"])
    if uploaded_csv is None:
        st.info("Upload a CSV with a peptide sequence column.")
        st.stop()
    file_hash = hashlib.sha256(uploaded_csv.getvalue()).hexdigest()
    meta, _, dialect = table_input(uploaded_csv, f"sequences_{file_hash}")
    columns = column_controls(meta, f"sequences_{file_hash}_{dialect}", expanded=True)
    show_metadata_preview(meta, columns, "Sequence CSV preview", expanded=True)
    name = st.sidebar.text_input("Dataset name", value="My peptides").strip() or "My peptides"
    if columns["seq_col"] is None:
        st.info("Choose a sequence column under Metadata columns to validate these rows.")
        st.stop()
    manifest = reference if overlay else reference_manifest(root)
    checkpoint = root / CHECKPOINT_PATH
    config = checkpoint.with_name("config.yaml")
    sequences = tuple(meta[columns["seq_col"]])
    expected_config = manifest.get("config")
    encoder_config = read_encoder_config(config) if config.is_file() else expected_config
    if encoder_config:
        validate_upload_rows(meta, columns, validate_sequences(sequences, encoder_config["vocab_size"]))
    if len(sequences) < min_rows:
        if min_rows == 4:
            raise ValueError("A holdout demo needs at least four peptides: three to fit and one to transform.")
        raise ValueError("An independent map needs at least three peptides. Choose Project onto Veltri to view one or two peptides.")
    if not checkpoint.is_file() or not config.is_file():
        raise ValueError("PeptideBERT sequence embedding is unavailable on this installation. Ask the app administrator to install the matching checkpoint and configuration, or upload existing embeddings.")
    revisions = tuple((path.stat().st_mtime_ns, path.stat().st_size) for path in (checkpoint, config))
    signature = joblib_hash((sequences, manifest["checkpoint_sha256"], expected_config, revisions))
    if st.sidebar.button("Generate embeddings", type="primary"):
        st.session_state["generate_request"] = signature
    if st.session_state.get("generate_request") != signature:
        st.info(f"Ready to embed {len(meta):,} peptides using PeptideBERT v2.0 solubility. Select Generate embeddings.")
        st.stop()
    with st.spinner("Loading PeptideBERT and generating embeddings…"):
        X = generated_embeddings(sequences, str(checkpoint), str(config), revisions, manifest["checkpoint_sha256"], expected_config)
    X = validate_embeddings(X, min_rows=min_rows)
    validate_row_alignment(X, meta)
    description = "PeptideBERT embeddings generated from " + uploaded_csv.name
    manifest = {**manifest, "shape": list(X.shape), "dataset_sha256": file_hash,
                "embedding_origin": "Generated in PepSpace from uploaded sequences"}
    manifest.pop("embeddings_sha256", None)
    st.sidebar.download_button("Download embeddings + metadata", embedding_archive(X, meta, manifest),
                               file_name="peptidebert_embeddings.zip", mime="application/zip", on_click="ignore")
    df = plot_metadata(meta, columns=columns, name=name, role="New" if overlay else "Dataset")
    return X, meta, df, manifest, description, uploaded_csv.name


def show_upload_guide():
    with st.expander("How to use PepSpace"):
        st.markdown("""
1. **Choose a workflow.** **Explore a dataset** builds a map from Veltri or your own data (at least three points). **Project onto Veltri** places one or more peptides on the Veltri map. **Holdout demo** fits a map on part of a dataset and shows where the remaining points land (at least four points).
2. **Upload your data.** For sequences, save or download a CSV with one peptide per row and a sequence column. IDs, AMP labels, and other measurements are optional. If the preview shows the first peptide as a column name, turn off the header setting. For existing embeddings, upload a numeric CSV, TSV, Parquet, NPY, or NPZ file with one vector per row. Attach metadata in the same row order, or match by ID when both files contain IDs. A Veltri overlay with existing vectors requires a matching embedding manifest, such as the JSON in PepSpace's embedding download.
3. **Review and generate.** Check the preview and use **Metadata columns** to correct suggestions. Use **Map AMP values manually** for custom codes. Blank AMP values are unlabeled. Fix any rows listed by validation, then select **Generate embeddings** or **Project dataset**.
4. **Read the map.** Nearby points have similar embeddings. For an overlay, UMAP learns the map from the reference data, then places your rows into that fixed map. The globe centers and scales the display using the reference rows. Higher-dimensional results are reduced to three display axes, and **Sphere surface** can change distances. Map position describes embedding similarity and does not establish peptide activity.
5. **Inspect and export.** Hover over points, choose **Metadata fields to display**, or select a region in either view. Download selected rows or the entire projection as a CSV with your original columns.

Once the app is open, you can complete these steps in your browser without terminal commands or source-code changes. Replace the synthetic example rows in either template with your own data.
""")
        st.download_button("Download minimal CSV template", "sequence\nACDE\nFGHI\nKLMN\n",
                           file_name="pepspace_minimal.csv", mime="text/csv", on_click="ignore")
        st.download_button("Download detailed CSV template",
                           "sample_id,sequence,is_amp,assay,batch,notes\n"
                           "example-1,ACDE,AMP,example assay,1,synthetic example\n"
                           "example-2,FGHI,Non-AMP,example assay,1,synthetic example\n"
                           "example-3,KLMN,,example assay,2,synthetic example\n",
                           file_name="pepspace_detailed.csv", mime="text/csv", on_click="ignore")


def prepare_workflow(root):
    show_upload_guide()
    st.sidebar.header("Workflow")
    mode = st.sidebar.selectbox("Choose workflow", [EXPLORE, OVERLAY, HOLDOUT])
    try:
        if mode == EXPLORE:
            source = st.sidebar.radio("Dataset", ["Veltri (PeptideBERT)", "Upload my data"])
            if source == "Upload my data":
                X, meta, df, manifest, emb_source, meta_source = uploaded_dataset(root)
            else:
                X, meta = load_veltri(root)
                meta_choice = st.sidebar.radio("Metadata to use for labels/hover", ["Veltri metadata (recommended)", "Raw Veltri CSV (all_veltri.csv)"])
                meta_source = METADATA_PATH if meta_choice == "Veltri metadata (recommended)" else VELTRI_PATH
                if meta_source == VELTRI_PATH:
                    meta = read_metadata((root / meta_source).read_bytes())
                validate_row_alignment(X, meta)
                df = plot_metadata(meta, columns=column_controls(meta, "veltri"))
                manifest = reference_manifest(root) if (root / MANIFEST_PATH).is_file() else None
                emb_source = EMBEDDINGS_PATH
            return Workflow(mode, X, meta, df, emb_source, meta_source, manifest,
                            full_veltri_reference=source == "Veltri (PeptideBERT)")

        holdout_source = st.sidebar.radio("Holdout dataset", ["Veltri (PeptideBERT)", "Upload my data"]) if mode == HOLDOUT else None
        if holdout_source == "Upload my data":
            reference, ref_meta, base_df, manifest, _, _ = uploaded_dataset(root, min_rows=4)
        else:
            reference, ref_meta = load_veltri(root)
            manifest = reference_manifest(root)
            base_df = plot_metadata(ref_meta)
        if mode == HOLDOUT:
            if len(reference) < 4:
                raise ValueError("A holdout demo needs at least four rows: three to fit and one to transform.")
            count = st.sidebar.number_input("Held-out peptides", min_value=1, max_value=len(reference) - 3, value=min(30, len(reference) - 3))
            seed = st.sidebar.number_input("Split seed", min_value=0, max_value=2**31 - 1, value=42)
            ref_rows, query_rows = holdout_indices(base_df, count, seed)
            query = reference[query_rows]
            query_meta = ref_meta.iloc[query_rows].reset_index(drop=True)
            ref_meta = ref_meta.iloc[ref_rows].reset_index(drop=True)
            reference = reference[ref_rows]
            ref_df = base_df.iloc[ref_rows].copy()
            ref_df["role"] = "Reference"
            query_df = base_df.iloc[query_rows].copy()
            query_df["role"] = "Held-out"
            query_df["dataset"] = query_df["dataset"] + " holdout"
            query_manifest = manifest
            st.info(f"Fitting UMAP on {len(reference):,} reference points and transforming {len(query):,} held-out points. Exact duplicate sequences stay in the same split.")
        else:
            query, query_meta, query_df, query_manifest, _, _ = uploaded_dataset(root, reference=manifest)
            ref_df = plot_metadata(ref_meta, role="Reference")
        workflow = combine_workflow(mode, reference, query, ref_meta, query_meta, ref_df, query_df, manifest, query_manifest)
        workflow.full_veltri_reference = mode == OVERLAY
        return workflow
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
        st.error(str(error))
        st.stop()
