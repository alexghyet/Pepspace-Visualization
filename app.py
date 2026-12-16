from pathlib import Path

import streamlit as st
from joblib import hash as joblib_hash

from pepspace.components.globe.globe_view import show_projection_globe
from pepspace.components.local_projections.local_projections import (
    open_saved_projection, show_projection_provenance, show_save_projection_form,
)
from pepspace.projections.settings import embedding_fingerprint
from pepspace.ui.display_controls import DisplayControls
from pepspace.ui.exports import projection_export_frame, show_selected_globe_rows, show_selection_summary
from pepspace.ui.linked_selection import LinkedSelection
from pepspace.ui.projection_controls import fit_live_projection, show_cache_reset, show_saved_projection
from pepspace.ui.scatter_view import render_scatter, show_selection_controls
from pepspace.ui.structure_view import show_structure_inspector
from pepspace.ui.workflow_ui import EXPLORE, OVERLAY, prepare_workflow

PROJECT_ROOT = Path(__file__).resolve().parent


def main():
    st.set_page_config(page_title="UMAP Peptide Embeddings", layout="wide")
    st.title("PepSpace - Embedding Visualization")

    opened_state, opened_now = open_saved_projection()
    if opened_state is not None:
        open_id, saved_name, opened_projection = opened_state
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
        open_id = None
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
    controls = DisplayControls(view, initial_display, open_id=open_id)
    display = controls.configure(
        df, meta, mode=mode, is_overlay=is_overlay, has_upload=has_upload, upload_context=upload_context,
    )
    sphere_layout = view["sphere_layout"]
    if opened_projection is None:
        coordinates, export_context = fit_live_projection(
            workflow, fit_fingerprint, query_fingerprint, sphere_layout, PROJECT_ROOT / "optuna_results",
        )
    else:
        coordinates = show_saved_projection(opened_projection, sphere_layout)

    xy, nd, globe = coordinates
    sphere_dims = nd.shape[1]
    arguments = {int(dim): params for dim, params in export_context["parameters_by_dimension"].items()}
    method = arguments[sphere_dims]["method"]
    plot_revision = joblib_hash((dataset_revision, df, arguments[2]))
    selection = LinkedSelection(
        st.session_state, dataset_revision=dataset_revision, plot_revision=plot_revision, row_count=len(df),
    )
    if opened_now:
        selection.restore(opened_projection.selected_rows, opened_projection.selection_bounds)

    select_mode, filter_globe_selection = show_selection_controls(controls, is_overlay=is_overlay)
    export_context["visible_layers"] = {"reference": view["show_reference"], "new": view["show_new"]}
    export_context["amps_only"] = view["amps_only"]
    export_context["filter_globe_to_selection"] = filter_globe_selection
    plot_df, hover_metadata = render_scatter(
        df, meta, xy, selection, display, method=method, select_mode=select_mode, plot_revision=plot_revision,
    )

    selected_indices = selection.rows
    projection_export = projection_export_frame(plot_df, meta, nd, globe)
    selection_export = show_selection_summary(
        PROJECT_ROOT, selection, selected_indices, selection.hidden_rows(display.visible_mask), selection.bounds,
        df, meta, plot_df, projection_export, export_context, arguments[2],
    )
    sphere_df = show_projection_globe(
        df, nd, globe, hover_metadata, selection, display, method=method, plot_revision=plot_revision,
        projection_params=arguments[sphere_dims], filter_globe_selection=filter_globe_selection,
    )
    show_selected_globe_rows(
        PROJECT_ROOT, selected_indices, sphere_df, meta, display.metadata_fields,
        selection_export, nd, sphere_layout, arguments[sphere_dims],
    )
    st.download_button(
        "Download all projected rows (.csv)", projection_export.to_csv(index=False),
        file_name="pepspace_projection.csv", mime="text/csv", on_click="ignore",
    )
    show_structure_inspector()
    show_save_projection_form(export_context, df, meta, coordinates, view, selection, is_overlay=is_overlay)
    show_cache_reset()


if __name__ == "__main__":
    main()
