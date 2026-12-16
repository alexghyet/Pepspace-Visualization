"""Display selected rows and write projection and selection exports."""

import json
import time

import pandas as pd
import streamlit as st


def projection_export_frame(plot_df, meta, X_umap_nd, X_sphere):
    sphere_dims = X_umap_nd.shape[1]
    projection_export = pd.concat([plot_df, meta.add_prefix("metadata.")], axis=1)
    for axis in range(sphere_dims):
        projection_export[f"UMAP_{sphere_dims}D_{axis + 1}"] = X_umap_nd[:, axis]
    projection_export[["display_x", "display_y", "display_z"]] = X_sphere
    return projection_export


def _write_selection(project_root, prefix, record):
    save_path = project_root / "selections" / f"{prefix}_{time.time_ns()}.json"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w") as output:
        json.dump(record, output, indent=2)
    st.success(f"Saved to {save_path}")


def show_selection_summary(
    project_root, selection, selected_indices, hidden_selected, selected_bbox,
    df, meta, plot_df, projection_export, export_context, projection_params,
):
    n_visible_selected = len(selected_indices) - len(hidden_selected)
    selection_export = None
    # Keep the widget position stable so showing the summary cannot remount the globe iframe.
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
                    _write_selection(project_root, "2d_selection", {
                        **selection_export,
                        "bbox": selected_bbox,
                        "params": projection_params,
                        "projection_dimensions": 2,
                        "projection_coords": plot_df.iloc[selected_indices][["row_index", "UMAP1", "UMAP2"]].to_dict(orient="records"),
                    })
            with col_clear:
                if st.button("Clear Selection"):
                    selection.clear()
                    st.rerun()
    return selection_export


def show_selected_globe_rows(
    project_root, selected_indices, sphere_df, meta, metadata_fields,
    selection_export, X_umap_nd, sphere_layout, projection_params,
):
    sphere_dims = X_umap_nd.shape[1]
    if selected_indices:
        st.subheader(f"Selected Peptides on Sphere ({sphere_dims}D)")
        selected_columns = [
            "row_index", "id", "sequence", "sequence_length", "is_amp", "activity", "dataset",
            "role", "source_row_index", "structure_id", "visible", "x", "y", "z",
        ]
        selected_sphere = sphere_df.loc[sphere_df["selected"], selected_columns].copy()
        selected_details = selected_sphere.round({"x": 4, "y": 4, "z": 4}).join(meta[metadata_fields].add_prefix("metadata."))
        st.dataframe(selected_details, width="stretch")

        if st.button("Save 3D Sphere Coordinates"):
            _write_selection(project_root, f"3d_sphere_{sphere_dims}d", {
                **selection_export,
                "sphere_dims": sphere_dims,
                "point_layout": sphere_layout,
                "params": projection_params,
                "sphere_coords": selected_sphere[["row_index", "id", "x", "y", "z"]].to_dict(orient="records"),
                "projection_coords": [
                    {"row_index": index, "coordinates": X_umap_nd[index].tolist()}
                    for index in selected_indices
                ],
            })
