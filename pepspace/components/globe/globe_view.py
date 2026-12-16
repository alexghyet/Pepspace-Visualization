"""Streamlit bridge for the locally bundled ScatterGL peptide explorer."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from joblib import hash as joblib_hash

from pepspace.ui.display_controls import UPLOAD_COLOR


def create_globe_scatter(
    sphere_df, *, title, point_size, opacity, selected_only=True,
    show_globe=True, revision="", selection_revision="",
    show_axes=True, show_hover_labels=True, axis_labels=None,
):
    """Send source identities and unchanged coordinates to the native renderer.

    Keep every peptide here: browser-only visibility changes must not change
    exported coordinates or the mapping between a point and its metadata.
    """
    metadata = []
    for row in sphere_df.itertuples(index=False):
        identifier = str(row.id)
        is_amp = None if row.is_amp is None else bool(row.is_amp)
        class_label = "Unlabeled" if is_amp is None else "AMP" if is_amp else "Non-AMP"
        display_label = getattr(row, "display_label", None)
        metadata.append({
            "row_index": int(row.row_index),
            "id": identifier,
            "sequence": str(row.sequence),
            "sequence_length": getattr(row, "sequence_length", None),
            "hover_metadata": getattr(row, "hover_metadata", {}),
            "is_amp": is_amp,
            "label": f"{identifier} | {display_label or class_label}",
            "display_label": display_label,
            "dataset": str(getattr(row, "dataset", "")),
            "role": str(getattr(row, "role", "")),
            "source_row_index": int(getattr(row, "source_row_index", row.row_index)),
            "activity": str(getattr(row, "activity", "Unknown")),
            "structure_id": str(getattr(row, "structure_id", "")),
            "visible": bool(getattr(row, "visible", True)),
            "color": getattr(row, "color", None),
            "point_symbol": getattr(row, "point_symbol", "circle"),
            "opacity": float(getattr(row, "point_opacity", opacity)),
            "point_size": int(getattr(row, "point_size", point_size)),
        })
    return {
        "points": sphere_df[["x", "y", "z"]].to_numpy(dtype=float).tolist(),
        "metadata": metadata,
        "selected_indices": sphere_df.loc[sphere_df["selected"], "row_index"].astype(int).tolist(),
        "point_size": int(point_size),
        "opacity": float(opacity),
        "selected_only": bool(selected_only),
        "show_globe": bool(show_globe),
        "show_axes": bool(show_axes),
        "show_hover_labels": bool(show_hover_labels),
        "axis_labels": list(axis_labels) if axis_labels is not None else ["X", "Y", "Z"],
        "revision": str(revision),
        "selection_revision": str(selection_revision),
        "title": str(title),
    }


def parse_globe_selection(event, *, revision, row_count):
    """Reject stale or malformed browser events; an empty valid list clears."""
    if not isinstance(event, dict) or event.get("revision") != revision:
        return None
    event_id = event.get("event_id")
    if isinstance(event_id, bool) or not isinstance(event_id, (str, int)) or event_id == "":
        return None
    indices = event.get("selected_indices")
    if not isinstance(indices, list) or any(
        isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < row_count
        for index in indices
    ):
        return None
    return sorted(set(indices))


@st.cache_resource
def _globe_component():
    # ScatterGL and Three.js are checked-in browser assets, served locally.
    source = Path(__file__).with_name("frontend")
    return components.declare_component("pepspace_scattergl", path=str(source))


def render_globe(payload):
    return _globe_component()(payload=payload, key="peptide_scattergl", default=None)


def show_projection_globe(
    df, nd, X_sphere, hover_metadata, selection, display, *,
    method, plot_revision, projection_params, filter_globe_selection,
):
    """Render the globe with source-row identities and return the rows used for exports."""
    sphere_dims = nd.shape[1]
    is_overlay = display.is_overlay
    view = display.view
    sphere_layout = view["sphere_layout"]
    visible_mask = display.visible_mask
    selected_indices = selection.rows
    st.divider()
    st.subheader(f"3D Globe — {sphere_dims}D Projection · ScatterGL")
    if display.has_upload:
        st.caption("In Points mode, diamonds mark uploaded peptides. Colors match the 2D legend.")
    elif is_overlay and any(display.layer_colors.values()):
        st.caption("Point colors match the 2D legend.")
    else:
        st.caption("Blue = AMP; red = non-AMP; grey = unlabeled." if display.color_by == "AMP status" else f"Colors show {display.color_by.lower()}, matching the 2D legend.")
    if sphere_layout == "Inside globe":
        st.caption("Points fit inside the globe by centering and uniform scaling. In 3D, this preserves relative distances and neighbors.")
    else:
        st.warning("Surface mode projects points radially onto the sphere and changes distances and potentially neighbors.")
    if sphere_dims > 3:
        st.caption(f"The {sphere_dims}D result is displayed using PCA to 3D. This display projection loses some information; the original result is retained.")

    if filter_globe_selection and selected_indices and not any(visible_mask[row] for row in selected_indices) and visible_mask.any():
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
    if display.metadata_fields:
        sphere_df["hover_metadata"] = hover_metadata[display.metadata_fields].to_dict(orient="records")
    sphere_df["visible"] = visible_mask
    sphere_df["color"] = df[display.color_column].map(display.color_map)
    if display.color_by == "Label":
        sphere_df["display_label"] = df["label"]
    if is_overlay:
        sphere_df["color"] = df["role"].map(display.layer_colors).fillna(sphere_df["color"])
        sphere_df["point_size"] = display.layer_sizes
        sphere_df["point_opacity"] = display.layer_opacities
    elif display.highlight_upload:
        sphere_df["color"] = UPLOAD_COLOR
    sphere_df["point_symbol"] = np.where(display.uploaded_rows, "diamond", "circle")
    sphere_df["selected"] = sphere_df.index.isin(selected_indices)

    globe_title = f"{method} {sphere_dims}D sphere"
    if selected_indices:
        globe_title += f" | {len(selected_indices)} selected peptides"
    globe_revision = joblib_hash((plot_revision, sphere_dims, sphere_layout, projection_params))
    selection_revision = joblib_hash((
        globe_revision, *selection.revision, display.visibility_revision, filter_globe_selection,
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

    return sphere_df
