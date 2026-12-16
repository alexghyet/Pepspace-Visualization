import time
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from joblib import hash as joblib_hash
from utils.dataset import numeric_metadata_columns
from utils.embedding_runtime import (
    QUALITY_METRIC, dependency_versions, evaluation_neighbors, get_umap_projection,
    get_trustworthiness, memory,
)
from utils.globe_view import create_globe_scatter, parse_globe_selection, render_globe
from utils.linked_selection import LinkedSelection, SELECTION_DRAG_MODES
from utils.local_projections import (
    decode_projection, embedding_origin_fields, local_projection_library, save_local_projection, show_projection_provenance,
)
from utils.projection_settings import (
    STUDY_METHODS, embedding_fingerprint, initial_projection_method, load_study_parameters,
    projection_arguments as make_projection_arguments, projection_defaults,
)
from utils.sphere_projection import SPHERE_LAYOUTS, fit_embeddings_in_sphere, project_embeddings_to_sphere
from utils.workflow_ui import EXPLORE, HOLDOUT, OVERLAY, prepare_workflow
from utils.reference_projection import get_reference_projection, fit_display, apply_display, reference_bundle
from utils.structure_view import show_structure_inspector

PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_COLOR = "#a855f7"


@dataclass
class LayerStyle:
    size: int
    opacity: float
    color: str | None


@st.cache_data(max_entries=12)
def display_coordinates(coordinates, layout):
    if layout == "Inside globe":
        return fit_embeddings_in_sphere(coordinates)
    return project_embeddings_to_sphere(coordinates)


def overlay_projection(slot, data_key, reference, query, dimension, settings):
    """Keep the active overlay views in memory across Streamlit reruns."""
    key = (data_key, dimension, settings)
    start = time.perf_counter()
    saved = st.session_state.get(slot)
    if saved is not None and saved[0] == key:
        (coordinates, fit_time, _, _), transform = saved[1:]
        return (coordinates, fit_time, time.perf_counter() - start, True), transform
    result = get_reference_projection(reference, query, n_components=dimension, **settings)
    transform = fit_display(result[0][:len(reference)]) if dimension >= 3 else None
    st.session_state[slot] = (key, result, transform)
    return result, transform


def fit_live_projection(workflow, fit_fingerprint, query_fingerprint, sphere_layout):
    """Prepare the live projection and its export provenance."""
    X, df = workflow.X, workflow.df
    fit_count = len(workflow.reference)
    projection_settings = st.sidebar.expander("Projection settings")
    sphere_dims = projection_settings.selectbox(
        "Sphere Dimensions (3D plot)", [3, 4, 5, 6, 7, 8],
        help="The 2D plot uses its own UMAP fit. Outputs above 3D use PCA for the globe display.",
    )
    max_neighbors = min(200, fit_count - 1)
    results_dir = PROJECT_ROOT / "optuna_results"
    settings_context = (fit_fingerprint, workflow.overlay, workflow.full_veltri_reference)
    if st.session_state.get("settings_context") != settings_context:
        try:
            initial_method = "UMAP" if workflow.overlay else initial_projection_method(
                results_dir, workflow.reference, veltri=workflow.full_veltri_reference)
        except ValueError as error:
            projection_settings.warning(f"{error} Using UMAP.")
            initial_method = "UMAP"
        st.session_state["setting_method"] = initial_method
        st.session_state["manual_settings"] = {}
        st.session_state["settings_context"] = settings_context

    method = projection_settings.radio("Projection Type", ("UMAP",) if workflow.overlay else STUDY_METHODS, key="setting_method")
    study_settings, sources = {}, {}
    for dimension in (2, sphere_dims):
        try:
            best, sources[dimension] = load_study_parameters(
                results_dir, workflow.reference, method, dimension,
                veltri=workflow.full_veltri_reference, fingerprint=fit_fingerprint)
            study_settings[dimension] = projection_defaults(fit_count, best)
        except ValueError as error:
            projection_settings.warning(f"{dimension}D: {error} Using built-in {method} settings.")
            study_settings[dimension] = projection_defaults(fit_count, {"method": method})
            sources[dimension] = "Untuned defaults"

    manual = st.session_state["manual_settings"]
    form_defaults = manual.get(method, study_settings[sphere_dims])
    form_context = (settings_context, method, sphere_dims, form_defaults)
    if st.session_state.get("settings_form_context") != form_context:
        for name, value in form_defaults.items():
            if name != "method":
                st.session_state[f"setting_{name}"] = value
        st.session_state["settings_form_context"] = form_context

    projection_settings.caption(f"Controls show the {sphere_dims}D settings. Apply edits to use the same values for both fits.")

    with projection_settings.form("projection_settings"):
        n_neighbors_input = st.number_input(
            "n_neighbors", min_value=2, max_value=max_neighbors, step=1,
            key="setting_n_neighbors",
        )
        min_dist_input = st.number_input(
            "min_dist", min_value=0.0, max_value=1.0, step=0.001,
            format="%.8f", key="setting_min_dist",
        )
        st.caption("Reference overlays use UMAP because densMAP cannot transform unseen data." if workflow.overlay else "The next three settings apply to densMAP.")
        dens_lambda_input = st.number_input(
            "dens_lambda", min_value=0.0, step=0.01, format="%.8f", key="setting_dens_lambda", disabled=workflow.overlay,
        )
        dens_frac_input = st.number_input(
            "dens_frac", min_value=0.0, max_value=1.0, step=0.01, key="setting_dens_frac", disabled=workflow.overlay,
        )
        dens_var_shift_input = st.number_input(
            "dens_var_shift", min_value=0.000001, step=0.01, key="setting_dens_var_shift", disabled=workflow.overlay,
        )
        if st.form_submit_button("Apply projection settings"):
            manual[method] = dict(
                n_neighbors=n_neighbors_input, min_dist=min_dist_input, method=method,
                dens_lambda=dens_lambda_input, dens_frac=dens_frac_input,
                dens_var_shift=dens_var_shift_input,
            )

    if method in manual:
        if projection_settings.button("Use study settings"):
            del manual[method]
            st.session_state.pop("settings_form_context", None)
            st.rerun()
        study_settings = {dimension: manual[method] for dimension in study_settings}
        sources = {dimension: "Manual override" for dimension in sources}
    st.session_state["applied_settings"] = study_settings[sphere_dims]
    arguments_by_dimension = {dim: make_projection_arguments(settings) for dim, settings in study_settings.items()}
    for dimension, source in sources.items():
        parameters = arguments_by_dimension[dimension]
        projection_settings.caption(f"{dimension}D · {source} · n_neighbors={parameters['n_neighbors']}, min_dist={parameters['min_dist']:.8g}")
    projection_settings.caption("Unchanged projections are reused across app restarts. New settings require a full fit.")
    calculate_quality = projection_settings.checkbox(
        "Calculate exact quality scores", value=False,
        help="Full-data trustworthiness is expensive on its first calculation. Scores are cached; this does not change the embeddings.",
    )
    st.sidebar.caption("Appearance: open ⋮ → Settings → Theme to choose Light, Dark, or System.")


    try:
        if workflow.overlay:
            data_key = (fit_fingerprint, query_fingerprint)
            with st.spinner("Loading or fitting the 2D projection..."):
                (X_umap_2d, fit_2d, runtime_2d, cached_2d), _ = overlay_projection(
                    "overlay_projection_2d", data_key, workflow.reference, workflow.query, 2, arguments_by_dimension[2],
                )
            with st.spinner(f"Loading or fitting the {sphere_dims}D projection..."):
                (X_umap_nd, fit_nd, runtime_nd, cached_nd), display_transform = overlay_projection(
                    "overlay_projection_globe", data_key, workflow.reference, workflow.query, sphere_dims,
                    arguments_by_dimension[sphere_dims],
                )
            X_sphere = apply_display(X_umap_nd, display_transform, sphere_layout)
        else:
            with st.spinner("Loading or fitting the 2D projection..."):
                X_umap_2d, fit_2d, runtime_2d, cached_2d = get_umap_projection(X, n_components=2, **arguments_by_dimension[2])
            with st.spinner(f"Loading or fitting the {sphere_dims}D projection..."):
                X_umap_nd, fit_nd, runtime_nd, cached_nd = get_umap_projection(
                    X, n_components=sphere_dims, **arguments_by_dimension[sphere_dims],
                )
            display_transform = None
            X_sphere = display_coordinates(X_umap_nd, sphere_layout)
    except (ValueError, RuntimeError) as error:
        st.error(f"Could not project this dataset: {error}")
        st.stop()

    export_context = {
        "schema_version": 2,
        "dataset": {
            "fingerprint": workflow.fingerprint,
            "embeddings_source": workflow.embeddings_source,
            "metadata_source": workflow.metadata_source,
            "embedding_shape": list(X.shape),
            "embedding_dtype": str(X.dtype),
        },
        "library_versions": dict(dependency_versions()),
        "workflow": workflow.mode,
        "embedding_manifest": workflow.manifest,
        "query_manifest": workflow.query_manifest,
        "reference_count": workflow.reference_count,
        "fit_matrix_sha256": fit_fingerprint,
        "parameter_sources": sources,
        "parameters_by_dimension": arguments_by_dimension,
        "source_rows": df[["row_index", "dataset", "role", "source_row_index"]].to_dict(orient="records"),
        "display_transform": {key: value.tolist() if isinstance(value, np.ndarray) else value
                              for key, value in display_transform.items()} if display_transform else None,
    }

    st.subheader("Projection timings")
    st.caption(f"{len(X):,} peptides | {X.shape[1]:,} embedding dimensions | {method}")
    mc1, mc2 = st.columns(2)
    for column, dimensions, fit_time, elapsed, cached in (
        (mc1, 2, fit_2d, runtime_2d, cached_2d),
        (mc2, sphere_dims, fit_nd, runtime_nd, cached_nd),
    ):
        column.metric(f"{dimensions}D {'cache load' if cached else 'fit'}", f"{elapsed:.3f}s")
        column.caption(f"Original fit: {fit_time:.2f}s | {'Saved result reused' if cached else 'Full fit saved'}")

    if workflow.overlay:
        reference_rows = df.iloc[:workflow.reference_count][["dataset", "source_row_index", "id"]].to_dict(orient="records")
        bundle_key = joblib_hash((fit_fingerprint, reference_rows, sphere_dims, sphere_layout, arguments_by_dimension, workflow.manifest))
        if st.button("Prepare fitted reference map download"):
            provenance = {"reference_fingerprint": joblib_hash(workflow.reference),
                          "fit_matrix_sha256": fit_fingerprint, "embedding_manifest": workflow.manifest,
                          "parameters": arguments_by_dimension[sphere_dims], "parameters_by_dimension": arguments_by_dimension,
                          "display_layout": sphere_layout, "reference_rows": reference_rows}
            with st.spinner("Packaging the fitted UMAP models..."):
                st.session_state["map_download"] = (bundle_key, reference_bundle(
                    workflow.reference, (2, sphere_dims), arguments_by_dimension[sphere_dims], provenance,
                    settings_by_dimension=arguments_by_dimension))
        reference_download = st.session_state.get("map_download")
        if reference_download and reference_download[0] == bundle_key:
            st.download_button("Download fitted reference map (.joblib)", reference_download[1], "pepspace_reference.joblib")
        st.caption("The projection cache reuses reference fits across restarts. The download includes both reducers, reference coordinates, provenance, and the globe transform.")

    st.subheader("Embedding Quality")
    if calculate_quality:
        scope = (st.radio("Quality evaluation rows", ["Reference fit rows", "Reference and new rows"])
                 if workflow.overlay else "All fit rows")
        quality_count = fit_count if scope == "Reference fit rows" else len(X)
        quality_X = X[:quality_count]
        with st.spinner("Calculating or loading exact quality scores..."):
            trust_2d = get_trustworthiness(quality_X, X_umap_2d[:quality_count])
            trust_nd = get_trustworthiness(quality_X, X_umap_nd[:quality_count])
            trust_display = (
                trust_nd if sphere_dims == 3 and sphere_layout == "Inside globe"
                else get_trustworthiness(quality_X, X_sphere[:quality_count])
            )
        tc1, tc2, tc3 = st.columns(3)
        tc1.metric("Trustworthiness 2D", f"{trust_2d:.4f}")
        tc2.metric(f"Trustworthiness {sphere_dims}D", f"{trust_nd:.4f}")
        tc3.metric("Trustworthiness displayed 3D", f"{trust_display:.4f}")
        st.caption(
            f"{scope} ({quality_count:,}) · k={evaluation_neighbors(quality_count)} · "
            f"{QUALITY_METRIC} input distances · Euclidean output distances. "
            "The displayed 3D score includes any PCA or surface transformation. "
            "Earlier studies used Euclidean input distances."
        )
        if scope == "Reference and new rows":
            st.caption("This describes the combined map, including transformed queries. Study scores use only fit rows.")
        export_context["quality_evaluation"] = {
            "scope": scope, "rows": quality_count, "input_metric": QUALITY_METRIC, "output_metric": "euclidean",
            "projection_dimensions": sphere_dims, "point_layout": sphere_layout,
            "k": evaluation_neighbors(quality_count), "scores": {"2d": trust_2d, "nd": trust_nd, "display_3d": trust_display},
        }
    else:
        st.caption("To evaluate neighborhood preservation, open Projection settings in the sidebar and enable Calculate exact quality scores.")
    return (X_umap_2d, X_umap_nd, X_sphere), export_context


# --- Page setup ---
st.set_page_config(page_title="UMAP Peptide Embeddings", layout="wide")
st.title("PepSpace - Embedding Visualization")


with st.sidebar:
    local_event = local_projection_library()
opened_now = False
if (isinstance(local_event, dict) and local_event.get("event_id")
        and local_event["event_id"] != st.session_state.get("local_open_event")):
    st.session_state["local_open_event"] = local_event["event_id"]
    try:
        opened = decode_projection(local_event.get("projection"))
    except ValueError as error:
        st.sidebar.error(str(error))
    else:
        st.session_state["local_open_projection"] = (local_event["event_id"], local_event.get("name", "Saved projection"), opened)
        opened_now = True

opened_state = st.session_state.get("local_open_projection")
if opened_state is not None:
    open_id, saved_name, opened_projection = opened_state
    if st.sidebar.button("Return to workflow"):
        del st.session_state["local_open_projection"]
        st.rerun()
    export_context = opened_projection.context.copy()
    meta, df = opened_projection.meta, opened_projection.df
    mode = export_context["workflow"]
    is_overlay = export_context["reference_count"] > 0
    dataset_revision = (export_context["dataset"]["fingerprint"], open_id)
    initial_display = opened_projection.view
    standalone_upload = initial_display.get("standalone_upload", False)
    upload_context = open_id
    st.text(f"Saved projection: {saved_name}")
    show_projection_provenance(export_context)
else:
    opened_projection = None
    workflow = prepare_workflow(PROJECT_ROOT)
    meta, df = workflow.meta, workflow.df
    mode, is_overlay = workflow.mode, workflow.overlay
    dataset_revision = workflow.fingerprint
    fit_fingerprint = embedding_fingerprint(workflow.reference)
    query_fingerprint = joblib_hash(workflow.query) if is_overlay else None
    standalone_upload = mode == EXPLORE and not workflow.full_veltri_reference
    st.caption(f"Embeddings: {workflow.embeddings_source} | Metadata: {workflow.metadata_source}")
    initial_display = {}

has_upload = standalone_upload or mode == OVERLAY
if opened_projection is None:
    upload_context = (mode, query_fingerprint if is_overlay else fit_fingerprint) if has_upload else None
    if upload_context != st.session_state.get("upload_display_context"):
        st.session_state["upload_display_context"] = upload_context
        if has_upload:
            st.session_state["amps_only"] = False
        if mode == OVERLAY:
            st.session_state["show_query_data"] = True
            st.session_state["use_query_color"] = False

view = {"standalone_upload": standalone_upload}


def display_key(field, live_key=None):
    return f"saved_{open_id}_{field}" if opened_projection is not None else live_key


def display_checkbox(container, field, label, default, *, live_key=None, **options):
    view[field] = container.checkbox(label, value=initial_display.get(field, default),
                                     key=display_key(field, live_key), **options)
    return view[field]


def display_slider(field, label, minimum, maximum, default, *, step=None, live_key=None):
    view[field] = st.slider(label, minimum, maximum, initial_display.get(field, default),
                            step=step, key=display_key(field, live_key))
    return view[field]


def display_choice(widget, field, label, options, default, *, live_key=None, **formatting):
    selected = initial_display.get(field, default)
    index = options.index(selected) if selected in options else options.index(default)
    view[field] = widget(label, options, index=index, key=display_key(field, live_key), **formatting)
    return view[field]


def display_layer_style(layer, label, size, opacity, color, color_toggle, *, live_prefix=None):
    size_key = f"{live_prefix}_point_size" if live_prefix else None
    opacity_key = f"{live_prefix}_opacity" if live_prefix else None
    color_key = f"{live_prefix}_color" if live_prefix else None
    size = display_slider(f"{layer}_size", f"{label} point size", 1, 15, size, live_key=size_key)
    opacity = display_slider(f"{layer}_opacity", f"{label} opacity", 0.05, 1.0, opacity,
                             step=0.05, live_key=opacity_key)
    field = f"{layer}_color"
    saved_color = initial_display.get(field)
    toggle_key = f"use_{live_prefix or layer}_color"
    use_color = st.checkbox(color_toggle, value=bool(saved_color),
                            key=display_key(toggle_key, toggle_key if live_prefix else None))
    view[field] = st.color_picker(f"{label} color", saved_color or color,
                                  key=display_key(field, color_key)) if use_color else None
    return LayerStyle(size, opacity, view[field])


if is_overlay:
    st.caption("Reference points stay fixed. New points are placed with the fitted UMAP model. These coordinates describe embedding similarity.")
has_amp_labels = df["is_amp"].notna().any()
confirmed_amp_mask = df["is_amp"].eq(True).to_numpy(dtype=bool, na_value=False)
has_confirmed_amps = bool(confirmed_amp_mask.any())
if not has_amp_labels and not has_upload:
    st.caption("Choose Label, Activity, or Dataset to color these points.")


st.sidebar.header("Explore the plots")
color_options = ["AMP status", "Label", "Activity", "Dataset"]
default_color = "Label" if not has_amp_labels and df["label"].ne("unknown").any() else "AMP status"
if has_upload:
    color_options.insert(0, "Highlight upload")
    default_color = "Highlight upload"
color_by = display_choice(
    st.sidebar.selectbox, "color_by", "Color by", color_options, default_color,
    live_key=f"color_by_{upload_context}" if has_upload else None,
)
highlight_upload = color_by == "Highlight upload"
metadata_color_by = "AMP status" if highlight_upload else color_by
if not has_confirmed_amps and opened_projection is None:
    st.session_state["amps_only"] = False
amps_only = display_checkbox(
    st.sidebar, "amps_only", "AMPs only", False, live_key="amps_only",
    disabled=not has_confirmed_amps,
    help="Show only peptides labeled AMP in both projections." if has_confirmed_amps
    else "This dataset has no peptides labeled AMP.",
)
view.update(show_reference=True, show_new=True)
is_reference = df["role"].eq("Reference").to_numpy()
uploaded_rows = standalone_upload | df["role"].eq("New").to_numpy()
if is_overlay:
    is_holdout = mode == HOLDOUT
    query_role = "Held-out" if is_holdout else "New data"
    query_data = "Held-out data" if is_holdout else "New data"
    display_checkbox(st.sidebar, "show_reference", "Show reference data", True)
    display_checkbox(st.sidebar, "show_new", f"Show {query_data.lower()}", True, live_key="show_query_data")

show_reference, show_new = view["show_reference"], view["show_new"]
visible_mask = np.ones(len(df), dtype=bool)
if is_overlay:
    visible_mask = np.where(is_reference, show_reference, show_new)
if not visible_mask.any():
    st.info("Both layers are hidden. Show a layer to view its points.")
elif amps_only:
    visible_mask &= confirmed_amp_mask
    if not visible_mask.any():
        st.info("No peptides labeled AMP are visible. Uncheck AMPs only or show another layer.")

color_column = {"AMP status": "class_label", "Label": "label", "Activity": "activity", "Dataset": "dataset"}[metadata_color_by]
if metadata_color_by == "AMP status":
    color_map = {"AMP": "blue", "Non-AMP": "red", "Unlabeled": "#94a3b8"}
else:
    color_map = {value: px.colors.qualitative.Safe[index % len(px.colors.qualitative.Safe)]
                 for index, value in enumerate(sorted(df[color_column].unique()))}

with st.sidebar.expander("Display settings"):
    display_choice(st.radio, "sphere_layout", "Point layout", SPHERE_LAYOUTS, SPHERE_LAYOUTS[0])
    display_checkbox(st, "show_globe", "Show globe frame", True)
    display_checkbox(st, "show_axes", "Show axes", True)
    display_checkbox(st, "show_hover_labels", "Show hover labels", True)
    view.update(point_size=3, opacity=1.)
    if not is_overlay:
        display_slider("point_size", "Point size", 1, 10, 3)
        display_slider("opacity", "Opacity", 0.1, 1.0, 0.7, step=0.05)
    numeric_columns = [column for column in numeric_metadata_columns(meta)
                       if column not in ("source_row_index", "row_index", "AMP", "is_amp")]
    bubble_options = [None] + numeric_columns
    bubble_column = display_choice(
        st.selectbox, "bubble_column", "2D bubble size", bubble_options, None,
        format_func=lambda column: "Uniform" if column is None else column,
    )
    field = "metadata_fields"
    metadata_fields = view[field] = st.multiselect(
        "Metadata fields to display", list(meta.columns), disabled=not len(meta.columns), key=display_key(field),
        default=[column for column in initial_display.get(field, []) if column in meta],
        help="Show source fields in 2D hover, globe details, and the selected-peptides table. Downloads include all fields.",
    )

sphere_layout = view["sphere_layout"]
if is_overlay:
    with st.sidebar.expander("Reference style"):
        st.caption("Applies to both plots.")
        reference = display_layer_style("reference", "Reference", 2, .2, "#64748b", "Use a custom reference color")
    with st.sidebar.expander(f"{query_role} style"):
        st.caption("Applies to both plots.")
        query = display_layer_style(
            "new", query_data, 6, 1., UPLOAD_COLOR if has_upload else "#f59e0b",
            f"Use a custom color for {query_data.lower()}", live_prefix="query",
        )
    query_color = query.color or (UPLOAD_COLOR if highlight_upload else None)
    layer_sizes = np.where(is_reference, reference.size, query.size)
    layer_opacities = np.where(is_reference, reference.opacity, query.opacity)
    layer_colors = {"Reference": reference.color, "New": query_color, "Held-out": query_color}

if opened_projection is None:
    coordinates, export_context = fit_live_projection(workflow, fit_fingerprint, query_fingerprint, sphere_layout)
else:
    nd, globe = opened_projection.nd, opened_projection.globe
    if sphere_layout != initial_display["sphere_layout"]:
        transform = export_context.get("display_transform")
        globe = (apply_display(nd, transform, sphere_layout) if transform is not None
                 else display_coordinates(nd, sphere_layout))
    coordinates = (opened_projection.xy, nd, globe)
    quality = export_context.get("quality_evaluation")
    if quality:
        with st.expander("Saved embedding quality"):
            quality_layout = quality.get("point_layout")
            if quality_layout and quality_layout != sphere_layout:
                st.caption(f"The displayed 3D score was calculated with Point layout set to {quality_layout}.")
            st.json(quality)

X_umap_2d, X_umap_nd, X_sphere = coordinates
sphere_dims = X_umap_nd.shape[1]
arguments_by_dimension = {int(dim): params for dim, params in export_context["parameters_by_dimension"].items()}
method = arguments_by_dimension[sphere_dims]["method"]


# Keep selections tied to source rows, independently of any display projection.
plot_revision = joblib_hash((dataset_revision, df, arguments_by_dimension[2]))
selection = LinkedSelection(
    st.session_state, dataset_revision=dataset_revision, plot_revision=plot_revision, row_count=len(df),
)

if opened_now:
    selection.restore(opened_projection.selected_rows, opened_projection.selection_bounds)

# 2D PLOT — always rendered, acts as the selection tool
st.subheader("2D Projection — Selection Tool")
st.caption("Drag a box or lasso to select peptides. Turn on the globe filter to show only selected peptides on the globe.")
selection_mode_column, globe_filter_column = st.columns([3, 2], vertical_alignment="bottom")
select_mode = display_choice(
    selection_mode_column.radio, "select_mode", "Selection Mode", tuple(SELECTION_DRAG_MODES), "box",
    format_func=str.capitalize, horizontal=True,
)
filter_globe_selection = display_checkbox(
    globe_filter_column, "filter_globe_selection", "Filter globe to selection", not is_overlay,
    live_key=f"filter_globe_{is_overlay}",
)
export_context["visible_layers"] = {"reference": show_reference, "new": show_new}
export_context["amps_only"] = amps_only
export_context["filter_globe_to_selection"] = filter_globe_selection

plot_df = df.assign(UMAP1=X_umap_2d[:, 0], UMAP2=X_umap_2d[:, 1], peptide_id=df["id"])
hover_fields = ["peptide_id", "sequence", "class_label", "activity", "dataset", "role", "source_row_index", "structure_id"]
if df["sequence_length"].notna().any():
    hover_fields.append("sequence_length")
if color_by == "Label":
    hover_fields.append("label")
hover_columns = list(dict.fromkeys([*metadata_fields, *([bubble_column] if bubble_column is not None else [])]))
hover_metadata = meta[hover_columns].astype("string").fillna("")
hover_data = hover_metadata.apply(lambda values: values.map(escape)).add_prefix("metadata.")
hover_fields.extend(hover_data.columns)
plot_data = pd.concat([plot_df, hover_data], axis=1)
fig_2d = px.scatter(
    plot_data.loc[visible_mask], x="UMAP1", y="UMAP2", color=color_column,
    symbol="role" if is_overlay else None,
    color_discrete_map=color_map,
    category_orders={"class_label": ["AMP", "Non-AMP", "Unlabeled"]},
    hover_data=hover_fields,
    labels={column: escape(original) for column, original in zip(hover_data, hover_columns)},
    custom_data=["row_index"], title=f"{method} 2D projection",
)
marker_sizes = 2. * layer_sizes if is_overlay else np.full(len(df), 6.)
if bubble_column is not None:
    values = pd.to_numeric(meta[bubble_column], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(values) & (values >= 0)
    if valid.any():
        largest = values[valid].max()
        if largest > 0:
            marker_sizes[valid] += 16 * np.sqrt(values[valid] / largest)
        st.caption(f"2D bubble size: {bubble_column}. Missing, negative, or nonfinite values use the smallest marker.")
custom_legends = set()
reference_traces, query_traces = [], []
for trace in fig_2d.data:
    rows = np.array([int(item[0]) for item in trace.customdata])
    first_row = rows[0]  # A trace contains one role when layers are shown.
    alpha = layer_opacities[rows] if is_overlay else .85 if uploaded_rows[first_row] else .6
    trace.update(marker=dict(size=marker_sizes[rows], opacity=alpha))
    role = df["role"].iat[first_row]
    if uploaded_rows[first_row] or role == "Held-out":
        trace.marker.symbol = "diamond"
    elif is_overlay:
        trace.marker.symbol = "circle"
    override = layer_colors[role] if is_overlay else UPLOAD_COLOR if highlight_upload else None
    if override is not None:
        trace.marker.color = override
        trace.name = {"New": "New data", "Dataset": "Uploaded data", "Held-out": "Held-out"}.get(role, role)
        trace.legendgroup = f"layer:{role}"
        trace.showlegend = role not in custom_legends
        custom_legends.add(role)
    if is_overlay:
        (reference_traces if role == "Reference" else query_traces).append(trace)
if is_overlay:
    fig_2d.data = (*reference_traces, *query_traces)
# Native 3D selections highlight the same source rows in the 2D view.
active_selection = set(selection.rows)
has_visible_selection = any(visible_mask[index] for index in active_selection)
for trace in fig_2d.data:
    trace.selectedpoints = (
        [i for i, values in enumerate(trace.customdata) if int(values[0]) in active_selection]
        if has_visible_selection else None
    )

fig_2d.update_layout(
    dragmode=SELECTION_DRAG_MODES[select_mode],
    xaxis=dict(range=[float(X_umap_2d[:, 0].min()) - 1, float(X_umap_2d[:, 0].max()) + 1]),
    yaxis=dict(range=[float(X_umap_2d[:, 1].min()) - 1, float(X_umap_2d[:, 1].max()) + 1]),
    height=550,
    uirevision=plot_revision,
)

visibility_revision = (show_reference, show_new, amps_only)
chart_revision = joblib_hash((plot_revision, visibility_revision))
event_2d = st.plotly_chart(
    fig_2d,
    width="stretch",
    on_select=selection.record_2d_gesture,
    key=f"umap_2d_plot_{chart_revision}_{selection.epoch}",
)

selected_points_2d = []
if event_2d and hasattr(event_2d, "selection") and event_2d.selection:
    selected_points_2d = event_2d.selection.get("points", [])

rows_2d = (
    int(point["customdata"][0]) for point in selected_points_2d if point.get("customdata")
)
if selection.apply_2d(rows_2d, visible_mask, X_umap_2d):
    st.rerun()

selected_indices = selection.rows
selected_bbox = selection.bounds
hidden_selected = selection.hidden_rows(visible_mask)
n_visible_selected = len(selected_indices) - len(hidden_selected)
projection_export = pd.concat([plot_df, meta.add_prefix("metadata.")], axis=1)
for axis in range(sphere_dims):
    projection_export[f"UMAP_{sphere_dims}D_{axis + 1}"] = X_umap_nd[:, axis]
projection_export[["display_x", "display_y", "display_z"]] = X_sphere

# Keep one block here so showing the summary cannot remount the globe iframe.
with st.container():
    if selected_indices:
        selected_df = df.iloc[selected_indices].copy()
        selection_export = {
            **export_context,
            "n_selected": len(selected_indices),
            "n_visible_selected": n_visible_selected,
            "n_hidden_selected": len(hidden_selected),
            "hidden_selected_row_indices": hidden_selected,
            "selected_ids": selected_df["id"].tolist(),
            "selected_row_indices": selected_indices,
            "selected_metadata": [
                {"row_index": row, "metadata": record}
                for row, record in zip(selected_indices, json.loads(meta.iloc[selected_indices].to_json(
                    orient="records", date_format="iso", double_precision=15)))
            ],
        }
        amp_count = int(selected_df["is_amp"].eq(True).sum())
        non_amp_count = int(selected_df["is_amp"].eq(False).sum())
        unlabeled_count = len(selected_df) - amp_count - non_amp_count

        st.subheader(f"Selected — {len(selected_indices)} peptides")
        st.caption(f"{n_visible_selected:,} visible · {len(hidden_selected):,} hidden")
        if hidden_selected:
            st.caption("Selection downloads include all selected peptides, including hidden rows.")
        st.caption(f"AMPs: {amp_count} | Non-AMPs: {non_amp_count} | Unlabeled: {unlabeled_count}")
        st.download_button("Download selected rows (.csv)", projection_export.iloc[selected_indices].to_csv(index=False),
                           file_name="pepspace_selection.csv", mime="text/csv", on_click="ignore")

        if selected_bbox:
            st.caption("Bounds of the latest 2D selection.")
            st.json(selected_bbox)

        col_save, col_clear = st.columns([1, 1])
        with col_save:
            if st.button("Save 2D Selection"):
                save_path = PROJECT_ROOT / "selections" / f"2d_selection_{time.time_ns()}.json"
                save_path.parent.mkdir(parents=True, exist_ok=True)
                with open(save_path, "w") as f_out:
                    json.dump({
                        **selection_export,
                        "bbox": selected_bbox,
                        "params": arguments_by_dimension[2],
                        "projection_dimensions": 2,
                        "projection_coords": plot_df.iloc[selected_indices][["row_index", "UMAP1", "UMAP2"]].to_dict(orient="records"),
                    }, f_out, indent=2)
                st.success(f"Saved to {save_path}")
        with col_clear:
            if st.button("Clear Selection"):
                selection.clear()
                st.rerun()


# 3D SPHERE PLOT — always rendered, highlights whatever is selected in 2D
st.divider()
st.subheader(f"3D Globe — {sphere_dims}D Projection · ScatterGL")
if has_upload:
    st.caption("In Points mode, diamonds mark uploaded peptides. Colors match the 2D legend.")
elif is_overlay and any(layer_colors.values()):
    st.caption("Point colors match the 2D legend.")
else:
    st.caption("Blue = AMP; red = non-AMP; grey = unlabeled." if color_by == "AMP status" else f"Colors show {color_by.lower()}, matching the 2D legend.")
if sphere_layout == "Inside globe":
    st.caption("Points fit inside the globe by centering and uniform scaling. In 3D, this preserves relative distances and neighbors.")
else:
    st.warning("Surface mode projects points radially onto the sphere and changes distances and potentially neighbors.")
if sphere_dims > 3:
    st.caption(f"The {sphere_dims}D result is displayed using PCA to 3D. This display projection loses some information; the original result is retained.")

if filter_globe_selection and selected_indices and not n_visible_selected and visible_mask.any():
    restore = "Show their layers or uncheck AMPs only" if is_overlay else "Uncheck AMPs only"
    st.info(f"All selected peptides are hidden. {restore} to see them, or turn off Filter globe to selection to view other peptides.")

sphere_df = pd.DataFrame({
    "row_index": np.arange(len(df)),
    "x":        X_sphere[:, 0],
    "y":        X_sphere[:, 1],
    "z":        X_sphere[:, 2],
    "id":       df["id"],
    "sequence": df["sequence"],
    "is_amp":   df["is_amp"],
})
for column in ("dataset", "role", "source_row_index", "activity", "structure_id"):
    sphere_df[column] = df[column]
sphere_df["sequence_length"] = df["sequence_length"]
if metadata_fields:
    sphere_df["hover_metadata"] = hover_metadata[metadata_fields].to_dict(orient="records")
sphere_df["visible"] = visible_mask
sphere_df["color"] = df[color_column].map(color_map)
if color_by == "Label":
    sphere_df["display_label"] = df["label"]
if is_overlay:
    sphere_df["color"] = df["role"].map(layer_colors).fillna(sphere_df["color"])
    sphere_df["point_size"] = layer_sizes
    sphere_df["point_opacity"] = layer_opacities
elif highlight_upload:
    sphere_df["color"] = UPLOAD_COLOR
sphere_df["point_symbol"] = np.where(uploaded_rows, "diamond", "circle")
sphere_df["selected"] = sphere_df.index.isin(selected_indices)

globe_title = f"{method} {sphere_dims}D sphere"
if selected_indices:
    globe_title += f" | {len(selected_indices)} selected peptides"
globe_revision = joblib_hash((plot_revision, sphere_dims, sphere_layout, arguments_by_dimension[sphere_dims]))
selection_revision = joblib_hash((
    globe_revision, *selection.revision, visibility_revision, filter_globe_selection,
))
globe_payload = create_globe_scatter(
    sphere_df, title=globe_title, point_size=view["point_size"],
    opacity=view["opacity"], selected_only=filter_globe_selection,
    show_globe=view["show_globe"], revision=globe_revision, selection_revision=selection_revision,
    show_axes=view["show_axes"], show_hover_labels=view["show_hover_labels"],
    axis_labels=[f"{method} {axis}" if sphere_dims == 3 else f"Display PC {axis}" for axis in (1, 2, 3)],
)
globe_event = render_globe(globe_payload)
globe_indices = parse_globe_selection(globe_event, revision=selection_revision, row_count=len(df))
if globe_indices is not None:
    event_key = (globe_event["revision"], globe_event["event_id"])
    if selection.apply_globe(
        globe_indices, visible_mask, event_key=event_key, clear_all=globe_event.get("clear_all") is True,
    ):
        st.rerun()

# Show selected peptides table below the 3D plot if a selection is active
if selected_indices:
    st.subheader(f"Selected Peptides on Sphere ({sphere_dims}D)")
    selected_sphere = sphere_df.loc[sphere_df["selected"], ["row_index", "id", "sequence", "sequence_length", "is_amp", "activity", "dataset", "role", "source_row_index", "structure_id", "visible", "x", "y", "z"]].copy()
    selected_details = selected_sphere.round({"x": 4, "y": 4, "z": 4}).join(meta[metadata_fields].add_prefix("metadata."))
    st.dataframe(selected_details, width="stretch")

    if st.button("Save 3D Sphere Coordinates"):
        save_path = PROJECT_ROOT / "selections" / f"3d_sphere_{sphere_dims}d_{time.time_ns()}.json"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f_out:
            json.dump({
                **selection_export,
                "sphere_dims": sphere_dims,
                "point_layout": sphere_layout,
                "params": arguments_by_dimension[sphere_dims],
                "sphere_coords": selected_sphere[["row_index", "id", "x", "y", "z"]].to_dict(orient="records"),
                "projection_coords": [
                    {"row_index": index, "coordinates": X_umap_nd[index].tolist()}
                    for index in selected_indices
                ],
            }, f_out, indent=2)
        st.success(f"Saved to {save_path}")


st.download_button("Download all projected rows (.csv)", projection_export.to_csv(index=False),
                   file_name="pepspace_projection.csv", mime="text/csv", on_click="ignore")
show_structure_inspector()

with st.form("save_projection_locally"):
    st.caption("Available in this browser profile on this device. Clearing site data removes saved projections.")
    projection_name = st.text_input("Projection name", max_chars=120)
    origin_updates = {}
    for field, label in embedding_origin_fields(is_overlay).items():
        manifest = export_context.get(field) or {}
        if not (isinstance(manifest, dict) and manifest.get("embedding_origin")):
            origin = st.text_input(f"{label} (optional)", max_chars=240,
                                   help="Enter the lab, system, or run that computed these embeddings, if known.").strip()
            if origin:
                origin_updates[field] = {**manifest, "embedding_origin": origin, "embedding_origin_source": "user supplied"}
    save_requested = st.form_submit_button("Save on this device")
if save_requested:
    save_local_projection(projection_name, {**export_context, **origin_updates}, df, meta, coordinates, view, selection)

# --- Clear cache ---
if st.sidebar.button("Clear Cache"):
    memory.clear(warn=False)
    st.cache_data.clear()
    st.session_state.pop("overlay_projection_2d", None)
    st.session_state.pop("overlay_projection_globe", None)
    st.rerun()
