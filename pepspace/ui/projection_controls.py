"""Streamlit controls and diagnostics for live projections."""

import time

import numpy as np
import streamlit as st
from joblib import hash as joblib_hash

from pepspace.projections import reference as reference_projection, runtime
from pepspace.projections.runtime import QUALITY_METRIC, dependency_versions, evaluation_neighbors
from pepspace.projections.settings import (
    STUDY_METHODS, initial_projection_method, load_study_parameters,
    projection_arguments as make_projection_arguments, projection_defaults,
)
from pepspace.projections.sphere import fit_embeddings_in_sphere, project_embeddings_to_sphere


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
    result = reference_projection.get_reference_projection(reference, query, n_components=dimension, **settings)
    transform = reference_projection.fit_display(result[0][:len(reference)]) if dimension >= 3 else None
    st.session_state[slot] = (key, result, transform)
    return result, transform


def fit_live_projection(workflow, fit_fingerprint, query_fingerprint, sphere_layout, results_dir):
    """Prepare the live projection and its export provenance."""
    X, df = workflow.X, workflow.df
    fit_count = len(workflow.reference)
    projection_settings = st.sidebar.expander("Projection settings")
    sphere_dims = projection_settings.selectbox(
        "Sphere Dimensions (3D plot)", [3, 4, 5, 6, 7, 8],
        help="The 2D plot uses its own UMAP fit. Outputs above 3D use PCA for the globe display.",
    )
    max_neighbors = min(200, fit_count - 1)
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
            X_sphere = reference_projection.apply_display(X_umap_nd, display_transform, sphere_layout)
        else:
            with st.spinner("Loading or fitting the 2D projection..."):
                X_umap_2d, fit_2d, runtime_2d, cached_2d = runtime.get_umap_projection(X, n_components=2, **arguments_by_dimension[2])
            with st.spinner(f"Loading or fitting the {sphere_dims}D projection..."):
                X_umap_nd, fit_nd, runtime_nd, cached_nd = runtime.get_umap_projection(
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
                st.session_state["map_download"] = (bundle_key, reference_projection.reference_bundle(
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
            trust_2d = runtime.get_trustworthiness(quality_X, X_umap_2d[:quality_count])
            trust_nd = runtime.get_trustworthiness(quality_X, X_umap_nd[:quality_count])
            trust_display = (
                trust_nd if sphere_dims == 3 and sphere_layout == "Inside globe"
                else runtime.get_trustworthiness(quality_X, X_sphere[:quality_count])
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


def show_saved_projection(opened_projection, sphere_layout):
    export_context = opened_projection.context
    nd, globe = opened_projection.nd, opened_projection.globe
    if sphere_layout != opened_projection.view["sphere_layout"]:
        transform = export_context.get("display_transform")
        globe = (reference_projection.apply_display(nd, transform, sphere_layout) if transform is not None
                 else display_coordinates(nd, sphere_layout))
    coordinates = (opened_projection.xy, nd, globe)
    quality = export_context.get("quality_evaluation")
    if quality:
        with st.expander("Saved embedding quality"):
            quality_layout = quality.get("point_layout")
            if quality_layout and quality_layout != sphere_layout:
                st.caption(f"The displayed 3D score was calculated with Point layout set to {quality_layout}.")
            st.json(quality)
    return coordinates


def show_cache_reset():
    if st.sidebar.button("Clear Cache"):
        runtime.memory.clear(warn=False)
        st.cache_data.clear()
        st.session_state.pop("overlay_projection_2d", None)
        st.session_state.pop("overlay_projection_globe", None)
        st.rerun()
