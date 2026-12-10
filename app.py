import time
import json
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
from utils.projection_settings import (
    embedding_fingerprint, initial_projection_method, load_study_parameters,
    projection_arguments as make_projection_arguments, projection_defaults,
)
from utils.sphere_projection import fit_embeddings_in_sphere, project_embeddings_to_sphere
from utils.workflow_ui import HOLDOUT, prepare_workflow
from utils.reference_projection import get_reference_projection, fit_display, apply_display, reference_bundle
from utils.structure_view import show_structure_inspector

PROJECT_ROOT = Path(__file__).resolve().parent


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


# --- Page setup ---
st.set_page_config(page_title="UMAP Peptide Embeddings", layout="wide")
st.title("PepSpace - Embedding Visualization")
st.sidebar.caption("Appearance: open ⋮ → Settings → Theme to choose Light, Dark, or System.")


workflow = prepare_workflow(PROJECT_ROOT)
X, meta, df = workflow.X, workflow.meta, workflow.df
emb_source, meta_source = workflow.embeddings_source, workflow.metadata_source
dataset_revision = workflow.fingerprint
fit_count = len(workflow.reference)
st.caption(f"Embeddings: {emb_source} | Metadata: {meta_source}")
if workflow.overlay:
    st.caption("Reference points stay fixed. New points are placed with the saved UMAP model. These coordinates describe embedding similarity.")
has_amp_labels = df["is_amp"].notna().any()
confirmed_amp_mask = df["is_amp"].eq(True).to_numpy(dtype=bool, na_value=False)
has_confirmed_amps = bool(confirmed_amp_mask.any())
if not has_amp_labels:
    st.caption("Choose Label, Activity, or Dataset to color these points.")


st.sidebar.header("UMAP Settings")
sphere_dims = st.sidebar.selectbox(
    "Sphere Dimensions (3D plot)", [3, 4, 5, 6, 7, 8],
    help="The 2D plot uses its own UMAP fit. Outputs above 3D use PCA for the globe display.",
)
max_neighbors = min(200, fit_count - 1)
fit_fingerprint = embedding_fingerprint(workflow.reference)
results_dir = PROJECT_ROOT / "optuna_results"
settings_context = (fit_fingerprint, workflow.overlay, workflow.full_veltri_reference)
if st.session_state.get("settings_context") != settings_context:
    try:
        initial_method = "UMAP" if workflow.overlay else initial_projection_method(
            results_dir, workflow.reference, veltri=workflow.full_veltri_reference)
    except ValueError as error:
        st.sidebar.warning(f"{error} Using UMAP.")
        initial_method = "UMAP"
    st.session_state["setting_method"] = initial_method
    st.session_state["manual_settings"] = {}
    st.session_state["settings_context"] = settings_context

method = st.sidebar.radio("Projection Type", ["UMAP"] if workflow.overlay else ["UMAP", "densMAP"], key="setting_method")
study_settings, sources = {}, {}
for dimension in (2, sphere_dims):
    try:
        best, sources[dimension] = load_study_parameters(
            results_dir, workflow.reference, method, dimension,
            veltri=workflow.full_veltri_reference, fingerprint=fit_fingerprint)
        study_settings[dimension] = projection_defaults(fit_count, best)
    except ValueError as error:
        st.sidebar.warning(f"{dimension}D: {error} Using built-in {method} settings.")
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

st.sidebar.caption(f"Controls show the {sphere_dims}D settings. Apply edits to use the same values for both fits.")

with st.sidebar.form("projection_settings"):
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
    if st.sidebar.button("Use study settings"):
        del manual[method]
        st.session_state.pop("settings_form_context", None)
        st.rerun()
    study_settings = {dimension: manual[method] for dimension in study_settings}
    sources = {dimension: "Manual override" for dimension in sources}
st.session_state["applied_settings"] = study_settings[sphere_dims]
arguments_by_dimension = {dim: make_projection_arguments(settings) for dim, settings in study_settings.items()}
for dimension, source in sources.items():
    parameters = arguments_by_dimension[dimension]
    st.sidebar.caption(f"{dimension}D · {source} · n_neighbors={parameters['n_neighbors']}, min_dist={parameters['min_dist']:.8g}")

st.sidebar.header("3D Visualization")
sphere_layout = st.sidebar.radio("Point layout", ["Inside globe", "Sphere surface"])
show_globe = st.sidebar.checkbox("Show globe frame", value=True)
show_axes = st.sidebar.checkbox("Show axes", value=True)
show_hover_labels = st.sidebar.checkbox("Show hover labels", value=True)
point_size, opacity = 3, 1.
if not workflow.overlay:
    point_size = st.sidebar.slider("Point size", 1, 10, 3)
    opacity = st.sidebar.slider("Opacity", 0.1, 1.0, 0.7, 0.05)

st.sidebar.header("Region Selection (2D)")
select_mode = st.sidebar.radio(
    "Selection Mode", ["box", "lasso", "pan"],
    help="Select peptides across both views. Enable Filter globe to selection to restrict the globe to selected rows.",
)
calculate_quality = st.sidebar.checkbox(
    "Calculate exact quality scores", value=False,
    help="Full-data trustworthiness is expensive on its first calculation. Scores are cached; this does not change the embeddings.",
)
st.sidebar.caption("Unchanged projections are reused across app restarts. New settings require a full fit.")

st.sidebar.header("Layers and labels")
if not has_confirmed_amps:
    st.session_state["amps_only"] = False
amps_only = st.sidebar.checkbox(
    "AMPs only", key="amps_only", disabled=not has_confirmed_amps,
    help="Show only peptides labeled AMP in both projections." if has_confirmed_amps
    else "This dataset has no peptides labeled AMP.",
)
show_reference = show_new = True
is_reference = df["role"].eq("Reference").to_numpy()
if workflow.overlay:
    st.sidebar.caption("Layer styles apply to both plots.")
    query_role = "Held-out" if workflow.mode == HOLDOUT else "New data"
    with st.sidebar.expander("Reference layer", expanded=True):
        show_reference = st.checkbox("Show reference data", value=True)
        reference_size = st.slider("Reference point size", 1, 15, 2)
        reference_opacity = st.slider("Reference opacity", 0.05, 1.0, .2, .05)
        reference_color = (st.color_picker("Reference color", "#64748b")
                           if st.checkbox("Use a custom reference color") else None)
    with st.sidebar.expander(f"{query_role} layer", expanded=True):
        show_new = st.checkbox("Show new data", value=True)
        new_size = st.slider("New data point size", 1, 15, 6)
        new_opacity = st.slider("New data opacity", 0.05, 1.0, 1., .05)
        new_color = (st.color_picker("New data color", "#f59e0b")
                     if st.checkbox("Use a custom color for new data") else None)
    layer_sizes = np.where(is_reference, reference_size, new_size)
    layer_opacities = np.where(is_reference, reference_opacity, new_opacity)
    layer_colors = {"Reference": reference_color, "New": new_color, "Held-out": new_color}
filter_globe_selection = st.sidebar.checkbox("Filter globe to selection", value=not workflow.overlay,
                                             key=f"filter_globe_{workflow.overlay}")
visible_mask = np.ones(len(df), dtype=bool)
if workflow.overlay:
    visible_mask = np.where(is_reference, show_reference, show_new)
if not visible_mask.any():
    st.info("Both layers are hidden. Show a layer to view its points.")
elif amps_only:
    visible_mask &= confirmed_amp_mask
    if not visible_mask.any():
        st.info("No peptides labeled AMP are visible. Uncheck AMPs only or show another layer.")
color_by = st.sidebar.selectbox("Color by", ["AMP status", "Label", "Activity", "Dataset"],
                                index=1 if not has_amp_labels and df["label"].ne("unknown").any() else 0)
color_column = {"AMP status": "class_label", "Label": "label", "Activity": "activity", "Dataset": "dataset"}[color_by]
if color_by == "AMP status":
    color_map = {"AMP": "blue", "Non-AMP": "red", "Unlabeled": "#94a3b8"}
else:
    color_map = {value: px.colors.qualitative.Safe[index % len(px.colors.qualitative.Safe)]
                 for index, value in enumerate(sorted(df[color_column].unique()))}
numeric_columns = [column for column in numeric_metadata_columns(meta)
                   if column not in ("source_row_index", "row_index", "AMP", "is_amp")]
bubble_column = st.sidebar.selectbox("2D bubble size", [None] + numeric_columns,
                                     format_func=lambda column: "Uniform" if column is None else column)
metadata_fields = st.sidebar.multiselect(
    "Metadata fields to display", list(meta.columns), disabled=not len(meta.columns),
    help="Show source fields in 2D hover, globe details, and the selected-peptides table. Downloads include all fields.",
)

try:
    if workflow.overlay:
        data_key = (fit_fingerprint, joblib_hash(workflow.query))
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

# Keep selections tied to source rows, independently of any display projection.
plot_revision = joblib_hash((dataset_revision, df, arguments_by_dimension[2]))
if st.session_state.get("selection_dataset_revision") != dataset_revision:
    st.session_state.pop("selected_indices", None)
    st.session_state.pop("selected_bbox", None)
    st.session_state.pop("last_2d_selection", None)
    st.session_state.pop("last_globe_event", None)
    st.session_state["selection_generation"] = 0
    st.session_state["selection_dataset_revision"] = dataset_revision
elif st.session_state.get("plot_revision") != plot_revision:
    st.session_state.pop("selected_bbox", None)
st.session_state["plot_revision"] = plot_revision

export_context = {
    "schema_version": 2,
    "dataset": {
        "fingerprint": dataset_revision,
        "embeddings_source": emb_source,
        "metadata_source": meta_source,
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
    "visible_layers": {"reference": show_reference, "new": show_new},
    "amps_only": amps_only,
    "filter_globe_to_selection": filter_globe_selection,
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
    if st.button("Prepare fitted map download"):
        provenance = {"reference_fingerprint": joblib_hash(workflow.reference),
                      "fit_matrix_sha256": fit_fingerprint, "embedding_manifest": workflow.manifest,
                      "parameters": arguments_by_dimension[sphere_dims], "parameters_by_dimension": arguments_by_dimension,
                      "display_layout": sphere_layout, "reference_rows": reference_rows}
        with st.spinner("Packaging the fitted UMAP models..."):
            st.session_state["map_download"] = (bundle_key, reference_bundle(
                workflow.reference, (2, sphere_dims), arguments_by_dimension[sphere_dims], provenance,
                settings_by_dimension=arguments_by_dimension))
    saved_map = st.session_state.get("map_download")
    if saved_map and saved_map[0] == bundle_key:
        st.download_button("Download fitted map (.joblib)", saved_map[1], "pepspace_reference.joblib")
    st.caption("Fitted maps are saved locally and reused across restarts. The download includes both reducers, reference coordinates, provenance, and the globe transform.")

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
    st.caption("Enable 'Calculate exact quality scores' in the sidebar to evaluate neighborhood preservation.")


# 2D PLOT — always rendered, acts as the selection tool
st.subheader("2D Projection — Selection Tool")
st.caption("Select peptides to inspect and export. Filter globe to selection restricts the globe to selected rows; selection stays active across 3D–8D.")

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
    symbol="role" if workflow.overlay else None,
    color_discrete_map=color_map,
    symbol_map={"Reference": "circle", "New": "diamond", "Held-out": "diamond"},
    category_orders={"class_label": ["AMP", "Non-AMP", "Unlabeled"]},
    hover_data=hover_fields,
    labels={column: escape(original) for column, original in zip(hover_data, hover_columns)},
    custom_data=["row_index"], title=f"{method} 2D projection",
)
marker_sizes = 2. * layer_sizes if workflow.overlay else np.full(len(df), 6.)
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
    alpha = layer_opacities[rows] if workflow.overlay else .6
    trace.update(marker=dict(size=marker_sizes[rows], opacity=alpha))
    if workflow.overlay:
        role = df["role"].iat[rows[0]]
        if layer_colors[role] is not None:
            trace.marker.color = layer_colors[role]
            trace.name = role if role == "Reference" else query_role
            trace.legendgroup = f"layer:{role}"
            trace.showlegend = role not in custom_legends
            custom_legends.add(role)
        (reference_traces if role == "Reference" else query_traces).append(trace)
if workflow.overlay:
    fig_2d.data = (*reference_traces, *query_traces)
# Native 3D selections highlight the same source rows in the 2D view.
active_selection = set(st.session_state.get("selected_indices", []))
has_visible_selection = any(visible_mask[index] for index in active_selection)
for trace in fig_2d.data:
    trace.selectedpoints = (
        [i for i, values in enumerate(trace.customdata) if int(values[0]) in active_selection]
        if has_visible_selection else None
    )

drag_map = {"pan": "pan", "box": "select", "lasso": "lasso"}
fig_2d.update_layout(
    dragmode=drag_map.get(select_mode, "select"),
    xaxis=dict(range=[float(X_umap_2d[:, 0].min()) - 1, float(X_umap_2d[:, 0].max()) + 1]),
    yaxis=dict(range=[float(X_umap_2d[:, 1].min()) - 1, float(X_umap_2d[:, 1].max()) + 1]),
    height=550,
    uirevision=plot_revision,
)

def record_2d_selection():
    # A fresh gesture can select the same rows as an older gesture after a 3D edit.
    st.session_state["selection_2d_event"] = st.session_state.get("selection_2d_event", 0) + 1


visibility_revision = (show_reference, show_new, amps_only)
chart_revision = joblib_hash((plot_revision, visibility_revision))
event_2d = st.plotly_chart(
    fig_2d,
    width="stretch",
    on_select=record_2d_selection,
    key=f"umap_2d_plot_{chart_revision}_{st.session_state.get('selection_epoch', 0)}",
)

# Extract selected indices and persist in session_state so the 3D plot
# can read them even after Streamlit reruns triggered by other widgets
selected_points_2d = []
if event_2d and hasattr(event_2d, "selection") and event_2d.selection:
    selected_points_2d = event_2d.selection.get("points", [])

# Only a new gesture may change the selected rows. Streamlit can register an
# empty chart state when selectedpoints changes its figure specification.
selection_signature = (
    dataset_revision, st.session_state.get("selection_epoch", 0),
    st.session_state.get("selection_2d_event", 0),
)
if st.session_state.get("last_2d_selection") != selection_signature:
    st.session_state["last_2d_selection"] = selection_signature
    visible_indices_2d = {
        int(point["customdata"][0]) for point in selected_points_2d
        if point.get("customdata") and 0 <= int(point["customdata"][0]) < len(df)
        and visible_mask[int(point["customdata"][0])]
    }
    if visible_indices_2d:
        coordinates = X_umap_2d[sorted(visible_indices_2d)]
        x_min, y_min = coordinates.min(axis=0)
        x_max, y_max = coordinates.max(axis=0)
        st.session_state["selected_bbox"] = {
            "x_min": round(float(x_min), 4),
            "x_max": round(float(x_max), 4),
            "y_min": round(float(y_min), 4),
            "y_max": round(float(y_max), 4),
        }
    else:
        st.session_state.pop("selected_bbox", None)
    indices_2d = sorted(visible_indices_2d.union(index for index in active_selection if not visible_mask[index]))
    if indices_2d != st.session_state.get("selected_indices", []):
        st.session_state["selected_indices"] = indices_2d
        st.session_state["selection_generation"] = st.session_state.get("selection_generation", 0) + 1
        st.rerun()

# Read persisted selection (survives reruns from dimension switcher etc.)
selected_indices = st.session_state.get("selected_indices", [])
selected_bbox = st.session_state.get("selected_bbox", None)
hidden_selected = [index for index in selected_indices if not visible_mask[index]]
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
                st.session_state.pop("selected_indices", None)
                st.session_state.pop("selected_bbox", None)
                st.session_state["selection_epoch"] = st.session_state.get("selection_epoch", 0) + 1
                st.rerun()

    elif visible_mask.any() and select_mode in ["box", "lasso"]:
        st.info("Draw a region on the 2D plot above to select peptides.")



# 3D SPHERE PLOT — always rendered, highlights whatever is selected in 2D
st.divider()
st.subheader(f"3D Globe — {sphere_dims}D Projection · ScatterGL")
if workflow.overlay and any(layer_colors.values()):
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
    restore = "Show their layers or uncheck AMPs only" if workflow.overlay else "Uncheck AMPs only"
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
if workflow.overlay:
    sphere_df["color"] = df["role"].map(layer_colors).fillna(sphere_df["color"])
    sphere_df["point_size"] = layer_sizes
    sphere_df["point_opacity"] = layer_opacities
sphere_df["selected"] = sphere_df.index.isin(selected_indices)

globe_title = f"{method} {sphere_dims}D sphere"
if selected_indices:
    globe_title += f" | {len(selected_indices)} selected peptides"
globe_revision = joblib_hash((plot_revision, sphere_dims, sphere_layout, arguments_by_dimension[sphere_dims]))
selection_revision = joblib_hash((
    globe_revision, st.session_state.get("selection_epoch", 0),
    st.session_state.get("selection_generation", 0), visibility_revision, filter_globe_selection,
))
globe_payload = create_globe_scatter(
    sphere_df, title=globe_title, point_size=point_size,
    opacity=opacity, selected_only=filter_globe_selection,
    show_globe=show_globe, revision=globe_revision, selection_revision=selection_revision,
    show_axes=show_axes, show_hover_labels=show_hover_labels,
    axis_labels=[f"{method} {axis}" if sphere_dims == 3 else f"Display PC {axis}" for axis in (1, 2, 3)],
)
globe_event = render_globe(globe_payload)
globe_indices = parse_globe_selection(globe_event, revision=selection_revision, row_count=len(df))
if globe_indices is not None:
    event_key = (globe_event["revision"], globe_event["event_id"])
    if event_key != st.session_state.get("last_globe_event"):
        st.session_state["last_globe_event"] = event_key
        if globe_indices or globe_event.get("clear_all") is not True:
            globe_indices = sorted(set(hidden_selected).union(index for index in globe_indices if visible_mask[index]))
        if globe_indices != selected_indices:
            st.session_state["selected_indices"] = globe_indices
            st.session_state.pop("selected_bbox", None)
            st.session_state["selection_generation"] = st.session_state.get("selection_generation", 0) + 1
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

# --- Clear cache ---
if st.sidebar.button("Clear Cache"):
    memory.clear(warn=False)
    st.cache_data.clear()
    st.session_state.pop("overlay_projection_2d", None)
    st.session_state.pop("overlay_projection_globe", None)
    st.rerun()
