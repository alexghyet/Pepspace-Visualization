"""Controls shared between live and saved projection views."""

from dataclasses import dataclass

import numpy as np
import plotly.express as px
import streamlit as st

from pepspace.datasets.dataset import numeric_metadata_columns
from pepspace.projections.sphere import SPHERE_LAYOUTS
from pepspace.ui.workflow_ui import HOLDOUT

UPLOAD_COLOR = "#a855f7"


@dataclass
class LayerStyle:
    size: int
    opacity: float
    color: str | None


@dataclass
class PlotDisplay:
    view: dict
    is_overlay: bool
    has_upload: bool
    color_by: str
    color_column: str
    color_map: dict
    visible_mask: np.ndarray
    uploaded_rows: np.ndarray
    metadata_fields: list
    bubble_column: str | None
    layer_colors: dict | None
    layer_sizes: np.ndarray | None
    layer_opacities: np.ndarray | None

    @property
    def highlight_upload(self):
        return self.color_by == "Highlight upload"

    @property
    def visibility_revision(self):
        return self.view["show_reference"], self.view["show_new"], self.view["amps_only"]


class DisplayControls:
    def __init__(self, view, initial_display, *, open_id=None):
        self.view = view
        self.initial_display = initial_display
        self.open_id = open_id

    def key(self, field, live_key=None):
        return f"saved_{self.open_id}_{field}" if self.open_id is not None else live_key

    def checkbox(self, container, field, label, default, *, live_key=None, **options):
        self.view[field] = container.checkbox(
            label, value=self.initial_display.get(field, default), key=self.key(field, live_key), **options,
        )
        return self.view[field]

    def slider(self, field, label, minimum, maximum, default, *, step=None, live_key=None):
        self.view[field] = st.slider(
            label, minimum, maximum, self.initial_display.get(field, default),
            step=step, key=self.key(field, live_key),
        )
        return self.view[field]

    def choice(self, widget, field, label, options, default, *, live_key=None, **formatting):
        selected = self.initial_display.get(field, default)
        index = options.index(selected) if selected in options else options.index(default)
        self.view[field] = widget(label, options, index=index, key=self.key(field, live_key), **formatting)
        return self.view[field]

    def layer_style(self, layer, label, size, opacity, color, color_toggle, *, live_prefix=None):
        size_key = f"{live_prefix}_point_size" if live_prefix else None
        opacity_key = f"{live_prefix}_opacity" if live_prefix else None
        color_key = f"{live_prefix}_color" if live_prefix else None
        size = self.slider(f"{layer}_size", f"{label} point size", 1, 15, size, live_key=size_key)
        opacity = self.slider(
            f"{layer}_opacity", f"{label} opacity", 0.05, 1.0, opacity, step=0.05, live_key=opacity_key,
        )
        field = f"{layer}_color"
        saved_color = self.initial_display.get(field)
        toggle_key = f"use_{live_prefix or layer}_color"
        use_color = st.checkbox(
            color_toggle, value=bool(saved_color), key=self.key(toggle_key, toggle_key if live_prefix else None),
        )
        self.view[field] = (
            st.color_picker(f"{label} color", saved_color or color, key=self.key(field, color_key))
            if use_color else None
        )
        return LayerStyle(size, opacity, self.view[field])

    def show_settings(self, meta, *, is_overlay):
        with st.sidebar.expander("Display settings"):
            self.choice(st.radio, "sphere_layout", "Point layout", SPHERE_LAYOUTS, SPHERE_LAYOUTS[0])
            self.checkbox(st, "show_globe", "Show globe frame", True)
            self.checkbox(st, "show_axes", "Show axes", True)
            self.checkbox(st, "show_hover_labels", "Show hover labels", True)
            self.view.update(point_size=3, opacity=1.)
            if not is_overlay:
                self.slider("point_size", "Point size", 1, 10, 3)
                self.slider("opacity", "Opacity", 0.1, 1.0, 0.7, step=0.05)
            numeric_columns = [column for column in numeric_metadata_columns(meta)
                               if column not in ("source_row_index", "row_index", "AMP", "is_amp")]
            bubble_options = [None] + numeric_columns
            bubble_column = self.choice(
                st.selectbox, "bubble_column", "2D bubble size", bubble_options, None,
                format_func=lambda column: "Uniform" if column is None else column,
            )
            field = "metadata_fields"
            metadata_fields = self.view[field] = st.multiselect(
                "Metadata fields to display", list(meta.columns), disabled=not len(meta.columns), key=self.key(field),
                default=[column for column in self.initial_display.get(field, []) if column in meta],
                help="Show source fields in 2D hover, globe details, and the selected-peptides table. Downloads include all fields.",
            )

        return bubble_column, metadata_fields


    def configure(self, df, meta, *, mode, is_overlay, has_upload, upload_context):
        view = self.view
        standalone_upload = view["standalone_upload"]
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
        color_by = self.choice(
            st.sidebar.selectbox, "color_by", "Color by", color_options, default_color,
            live_key=f"color_by_{upload_context}" if has_upload else None,
        )
        highlight_upload = color_by == "Highlight upload"
        metadata_color_by = "AMP status" if highlight_upload else color_by
        if not has_confirmed_amps and self.open_id is None:
            st.session_state["amps_only"] = False
        amps_only = self.checkbox(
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
            self.checkbox(st.sidebar, "show_reference", "Show reference data", True)
            self.checkbox(st.sidebar, "show_new", f"Show {query_data.lower()}", True, live_key="show_query_data")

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

        bubble_column, metadata_fields = self.show_settings(meta, is_overlay=is_overlay)

        layer_colors = layer_sizes = layer_opacities = None
        if is_overlay:
            with st.sidebar.expander("Reference style"):
                st.caption("Applies to both plots.")
                reference = self.layer_style("reference", "Reference", 2, .2, "#64748b", "Use a custom reference color")
            with st.sidebar.expander(f"{query_role} style"):
                st.caption("Applies to both plots.")
                query = self.layer_style(
                    "new", query_data, 6, 1., UPLOAD_COLOR if has_upload else "#f59e0b",
                    f"Use a custom color for {query_data.lower()}", live_prefix="query",
                )
            query_color = query.color or (UPLOAD_COLOR if highlight_upload else None)
            layer_sizes = np.where(is_reference, reference.size, query.size)
            layer_opacities = np.where(is_reference, reference.opacity, query.opacity)
            layer_colors = {"Reference": reference.color, "New": query_color, "Held-out": query_color}

        return PlotDisplay(
            view, is_overlay, has_upload, color_by, color_column, color_map, visible_mask,
            uploaded_rows, metadata_fields, bubble_column, layer_colors, layer_sizes, layer_opacities,
        )
