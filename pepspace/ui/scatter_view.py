"""Render the 2D scatter plot and apply its selection gestures."""

from html import escape

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from joblib import hash as joblib_hash

from pepspace.ui.display_controls import UPLOAD_COLOR
from pepspace.ui.linked_selection import SELECTION_DRAG_MODES


def show_selection_controls(controls, *, is_overlay):
    st.subheader("2D Projection — Selection Tool")
    st.caption("Drag a box or lasso to select peptides. Turn on the globe filter to show only selected peptides on the globe.")
    selection_mode_column, globe_filter_column = st.columns([3, 2], vertical_alignment="bottom")
    select_mode = controls.choice(
        selection_mode_column.radio, "select_mode", "Selection Mode", tuple(SELECTION_DRAG_MODES), "box",
        format_func=str.capitalize, horizontal=True,
    )
    filter_globe_selection = controls.checkbox(
        globe_filter_column, "filter_globe_selection", "Filter globe to selection", not is_overlay,
        live_key=f"filter_globe_{is_overlay}",
    )

    return select_mode, filter_globe_selection


def render_scatter(df, meta, coordinates, selection, display, *, method, select_mode, plot_revision):
    X_umap_2d = coordinates
    is_overlay = display.is_overlay
    visible_mask = display.visible_mask
    bubble_column = display.bubble_column
    uploaded_rows = display.uploaded_rows
    plot_df = df.assign(UMAP1=X_umap_2d[:, 0], UMAP2=X_umap_2d[:, 1], peptide_id=df["id"])
    hover_fields = ["peptide_id", "sequence", "class_label", "activity", "dataset", "role", "source_row_index", "structure_id"]
    if df["sequence_length"].notna().any():
        hover_fields.append("sequence_length")
    if display.color_by == "Label":
        hover_fields.append("label")
    hover_columns = list(dict.fromkeys([*display.metadata_fields, *([bubble_column] if bubble_column is not None else [])]))
    hover_metadata = meta[hover_columns].astype("string").fillna("")
    hover_data = hover_metadata.apply(lambda values: values.map(escape)).add_prefix("metadata.")
    hover_fields.extend(hover_data.columns)
    plot_data = pd.concat([plot_df, hover_data], axis=1)
    fig_2d = px.scatter(
        plot_data.loc[visible_mask], x="UMAP1", y="UMAP2", color=display.color_column,
        symbol="role" if is_overlay else None,
        color_discrete_map=display.color_map,
        category_orders={"class_label": ["AMP", "Non-AMP", "Unlabeled"]},
        hover_data=hover_fields,
        labels={column: escape(original) for column, original in zip(hover_data, hover_columns)},
        custom_data=["row_index"], title=f"{method} 2D projection",
    )
    marker_sizes = 2. * display.layer_sizes if is_overlay else np.full(len(df), 6.)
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
        alpha = display.layer_opacities[rows] if is_overlay else .85 if uploaded_rows[first_row] else .6
        trace.update(marker=dict(size=marker_sizes[rows], opacity=alpha))
        role = df["role"].iat[first_row]
        if uploaded_rows[first_row] or role == "Held-out":
            trace.marker.symbol = "diamond"
        elif is_overlay:
            trace.marker.symbol = "circle"
        override = display.layer_colors[role] if is_overlay else UPLOAD_COLOR if display.highlight_upload else None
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

    chart_revision = joblib_hash((plot_revision, display.visibility_revision))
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

    return plot_df, hover_metadata
