"""Exercise uploads, layer toggles, and source-row selection through Streamlit."""

from io import BytesIO
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from pepspace.paths import EMBEDDING_DIRECTORY, EXAMPLE_EMBEDDINGS_PATH, METADATA_PATH, PROJECT_ROOT
from pepspace.projections.reference import fit_display
from tests.fixtures import example_manifest


class Upload(BytesIO):
    def __init__(self, contents, name):
        super().__init__(contents)
        self.name = name


class OverlayUITests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        directory = self.root / EMBEDDING_DIRECTORY
        directory.mkdir(parents=True)
        self.X = np.random.default_rng(7).normal(size=(12, 8)).astype("float32")
        self.meta = pd.DataFrame({"id": ["same"] * 12, "sequence": ["A" * (i + 1) for i in range(12)],
                                  "is_amp": [bool(i % 2) for i in range(12)]})
        np.save(directory / "veltri_embeddings.npy", self.X)
        self.meta.to_csv(directory / "veltri_metadata.csv", index=False)
        self.manifest = example_manifest()
        (directory / "manifest.json").write_text(json.dumps(self.manifest))
        checkpoint = self.root / ".cache/peptidebert/v2.0/sol"
        checkpoint.mkdir(parents=True)
        (checkpoint / "model.pt").write_bytes(b"stub checkpoint")
        (checkpoint / "config.yaml").write_text("vocab_size: 25\n")
        self.uploads, self.downloads, self.payloads, self.figures, self.projections = {}, {}, [], [], []
        self.event = None
        self.plot_events = {}
        real_chart = st.plotly_chart
        real_download = st.download_button

        def download(label, data, *args, **kwargs):
            self.downloads[label] = data
            return real_download(label, data, *args, **kwargs)

        def chart(figure, *args, **kwargs):
            self.figures.append(figure)
            result = real_chart(figure, *args, **kwargs)
            self.chart_identity = (kwargs["key"], figure.to_json())
            if self.chart_identity in self.plot_events:
                return SimpleNamespace(selection={"points": self.plot_events[self.chart_identity]})
            return result

        def globe(payload):
            self.payloads.append(payload)
            return self.event

        def projection(ref, query=None, *, n_components, **settings):
            self.projections.append((ref.copy(), None if query is None else query.copy(), settings))
            coords = ref[:, :n_components].copy()
            if query is not None:
                coords = np.vstack([coords, query[:, :n_components] + .1])
            return coords, 0., 0., True

        for name, replacement in (
            ("streamlit.delta_generator.DeltaGenerator.file_uploader", lambda label, **kwargs: self.uploads.get(label)),
            ("streamlit.plotly_chart", chart), ("streamlit.download_button", download),
            ("pepspace.components.globe.globe_view.render_globe", globe),
            ("pepspace.projections.runtime.get_umap_projection", projection),
            ("pepspace.projections.reference.get_reference_projection", projection),
        ):
            mock = patch(name, side_effect=replacement)
            mock.start()
            self.addCleanup(mock.stop)
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8").replace(
            "PROJECT_ROOT = Path(__file__).resolve().parent", f"PROJECT_ROOT = Path({str(self.root)!r})", 1)
        app_file = self.root / "app.py"
        app_file.write_text(source, encoding="utf-8")
        self.app = AppTest.from_file(str(app_file), default_timeout=30).run()
        self.assert_ok()

    def widget(self, kind, label):
        return next(widget for widget in getattr(self.app, kind) if widget.label == label)

    def assert_ok(self):
        self.assertFalse(self.app.exception, [item.message for item in self.app.exception])
        self.assertFalse(self.app.error, [item.value for item in self.app.error])

    def select_2d(self, indices):
        self.plot_events[self.chart_identity] = [
            {"customdata": row.tolist()}
            for trace in self.figures[-1].data for row in trace.customdata
            if int(row[0]) in indices
        ]
        self.app.session_state["selection_2d_event"] = (
            self.app.session_state.filtered_state.get("selection_2d_event", 0) + 1
        )
        self.app.run()
        self.assert_ok()

    def select_globe(self, indices, event_id, **fields):
        self.event = {"revision": self.payloads[-1]["selection_revision"],
                      "event_id": event_id, "selected_indices": indices, **fields}
        self.app.run()
        self.assert_ok()

    def add_embedding_uploads(self, manifest=True):
        array = BytesIO()
        np.save(array, np.ones((1, 8), dtype="float32"))
        self.uploads["Upload embeddings"] = Upload(array.getvalue(), "new.npy")
        self.uploads["Attach metadata (optional)"] = Upload(b"id,sequence,activity,amount\nsame,WWW,antifungal,2.5\n", "new.csv")
        if manifest:
            self.uploads["Embedding manifest (.json) — required for overlay"] = Upload(
                json.dumps({**self.manifest, "shape": [1, 8]}).encode(), "manifest.json")
        self.widget("selectbox", "Choose workflow").set_value("Project onto Veltri").run()
        self.widget("radio", "Upload format").set_value("Existing embeddings").run()
        if manifest:
            self.widget("button", "Project dataset").click().run()

    def test_exploration_controls_precede_collapsed_settings_and_selection_sits_above_plot(self):
        self.assertTrue(self.widget("checkbox", "Filter globe to selection").value)
        self.widget("selectbox", "Choose workflow").set_value("Holdout demo").run()
        self.assert_ok()

        collapsed_panels = ["Display settings", "Reference style", "Held-out style", "Projection settings"]
        expected_order = [
            "Choose workflow", "Color by", "AMPs only", "Show reference data", "Show held-out data",
            *collapsed_panels,
        ]
        sidebar_labels = [getattr(element, "label", None) for element in self.app.sidebar.children.values()]
        self.assertEqual([label for label in sidebar_labels if label in expected_order], expected_order)
        panels = {panel.label: panel for panel in self.app.sidebar.get("expander")}
        for label in collapsed_panels:
            self.assertFalse(panels[label].proto.expanded, label)

        selection_mode = self.widget("radio", "Selection Mode")
        globe_filter = self.widget("checkbox", "Filter globe to selection")
        projection = next(heading for heading in self.app.main.subheader if heading.value.startswith("2D Projection"))
        chart = self.app.main.get("plotly_chart")[0]
        main = list(self.app.main)
        self.assertLess(main.index(projection), main.index(selection_mode))
        self.assertLess(main.index(selection_mode), main.index(globe_filter))
        self.assertLess(main.index(globe_filter), main.index(chart))
        self.assertFalse(globe_filter.value)

    def test_holdout_layers_preserve_coordinates_and_selection_when_hidden(self):
        self.widget("selectbox", "Choose workflow").set_value("Holdout demo").run()
        self.widget("number_input", "Held-out peptides").set_value(3).run()
        self.assert_ok()
        original = np.asarray(self.payloads[-1]["points"])
        original_xy = {int(item[0]): (x, y) for trace in self.figures[-1].data
                       for item, x, y in zip(trace.customdata, trace.x, trace.y)}
        self.assertEqual(self.widget("radio", "Projection Type").options, ["UMAP"])
        self.event = {"revision": self.payloads[-1]["selection_revision"], "event_id": "new-row", "selected_indices": [10]}
        self.app.run()
        self.assertEqual(self.app.session_state["selected_indices"], [10])
        self.widget("checkbox", "Show reference data").uncheck().run()
        self.assert_ok()
        np.testing.assert_array_equal(self.payloads[-1]["points"], original)
        self.assertEqual(sum(record["visible"] for record in self.payloads[-1]["metadata"]), 3)
        self.assertTrue(all(record["point_symbol"] == "circle" for record in self.payloads[-1]["metadata"]))
        for trace in self.figures[-1].data:
            self.assertEqual(trace.marker.symbol, "diamond")
            for row, x, y in zip(trace.customdata, trace.x, trace.y):
                self.assertEqual((x, y), original_xy[int(row[0])])
        self.widget("checkbox", "Show held-out data").uncheck().run()
        self.assert_ok()
        self.assertEqual(self.app.session_state["selected_indices"], [10])
        self.assertFalse(any(row["visible"] for row in self.payloads[-1]["metadata"]))
        self.widget("checkbox", "Show reference data").check().run()
        self.widget("checkbox", "Show held-out data").check().run()
        np.testing.assert_array_equal(self.payloads[-1]["points"], original)
        self.widget("selectbox", "Sphere Dimensions (3D plot)").set_value(8).run()
        self.assert_ok()
        self.assertEqual(self.app.session_state["selected_indices"], [10])
        for reference, query, settings in self.projections[-2:]:
            self.assertEqual(reference.shape, (9, 8))
            self.assertEqual(query.shape, (3, 8))
            self.assertEqual(settings["method"], "UMAP")

    def test_single_embedding_upload_uses_reference_fit_and_activity_in_both_views(self):
        self.widget("checkbox", "AMPs only").check().run()
        self.add_embedding_uploads()
        self.assert_ok()
        self.assertEqual(len(self.payloads[-1]["points"]), 13)
        new = self.payloads[-1]["metadata"][-1]
        self.assertEqual((new["id"], new["role"], new["source_row_index"]), ("same", "New", 0))
        self.assertIsNone(new["is_amp"])
        self.assertTrue(new["visible"])
        self.assertFalse(self.widget("checkbox", "AMPs only").value)
        self.assertEqual(self.widget("selectbox", "Color by").value, "Highlight upload")
        new_trace = next(trace for trace in self.figures[-1].data if trace.name == "New data")
        self.assertEqual((new_trace.marker.color, new_trace.marker.symbol), ("#a855f7", "diamond"))
        self.assertEqual((new["color"], new["point_symbol"]), ("#a855f7", "diamond"))
        self.assertTrue(all(row["point_symbol"] == "circle" and row["color"] != new["color"]
                            for row in self.payloads[-1]["metadata"][:-1]))
        self.widget("selectbox", "Color by").set_value("Activity").run()
        self.widget("selectbox", "2D bubble size").set_value("amount").run()
        self.assert_ok()
        self.assertEqual(self.payloads[-1]["metadata"][-1]["activity"], "antifungal")
        new_trace = next(trace for trace in self.figures[-1].data if "antifungal" in trace.name)
        self.assertEqual(new_trace.marker.color, self.payloads[-1]["metadata"][-1]["color"])
        self.assertEqual(list(new_trace.marker.opacity), [1.])
        self.check_independent_styles([12])

    def check_independent_styles(self, query_rows):
        self.select_globe([0, *query_rows], "overlay-style-selection")
        original = self.payloads[-1]
        original_chart = self.figures[-1]
        fit_calls = len(self.projections)

        def plot_points(figure):
            return {int(row[0]): (x, y, trace.marker.size[i], trace.marker.opacity[i],
                                 trace.marker.color, trace.marker.symbol)
                    for trace in figure.data
                    for i, (row, x, y) in enumerate(zip(trace.customdata, trace.x, trace.y))}

        original_points = plot_points(original_chart)
        self.assertEqual(original["metadata"][0]["point_size"], 2)
        self.assertEqual(original["metadata"][query_rows[0]]["point_size"], 6)
        self.widget("slider", "Reference point size").set_value(4).run()
        self.widget("slider", "Reference opacity").set_value(.35).run()
        self.widget("checkbox", "Use a custom reference color").check().run()
        self.widget("color_picker", "Reference color").set_value("#123456").run()
        self.assertEqual(plot_points(self.figures[-1])[query_rows[0]], original_points[query_rows[0]])
        self.assertEqual(self.payloads[-1]["metadata"][query_rows[0]], original["metadata"][query_rows[0]])

        self.widget("slider", "New data point size").set_value(11).run()
        self.widget("slider", "New data opacity").set_value(.75).run()
        self.widget("checkbox", "Use a custom color for new data").check().run()
        self.widget("color_picker", "New data color").set_value("#cc4400").run()
        self.assert_ok()

        styled = self.payloads[-1]
        plot = self.figures[-1]
        points = plot_points(plot)
        self.assertEqual(set(points), set(original_points))
        self.assertEqual(styled["points"], original["points"])
        self.assertEqual(styled["revision"], original["revision"])
        self.assertEqual(styled["selection_revision"], original["selection_revision"])
        self.assertEqual(styled["selected_indices"], [0, *query_rows])
        self.assertEqual(plot.layout.xaxis.range, original_chart.layout.xaxis.range)
        self.assertEqual(plot.layout.yaxis.range, original_chart.layout.yaxis.range)
        self.assertEqual({trace.name for trace in plot.data if trace.showlegend}, {"Reference", "New data"})
        for row, metadata in enumerate(styled["metadata"]):
            query = row in query_rows
            size, alpha, color, symbol = (11, .75, "#cc4400", "diamond") if query else (4, .35, "#123456", "circle")
            self.assertEqual(metadata, {**original["metadata"][row], "point_size": size, "opacity": alpha, "color": color})
            expected_size = original_points[row][2] + 2 * (size - original["metadata"][row]["point_size"])
            self.assertEqual(points[row], (*original_points[row][:2], expected_size, alpha, color, symbol))

        self.widget("checkbox", "Show reference data").uncheck().run()
        self.assertEqual(set(plot_points(self.figures[-1])), set(query_rows))
        self.widget("checkbox", "Show new data").uncheck().run()
        self.assertEqual(plot_points(self.figures[-1]), {})
        self.widget("checkbox", "Show reference data").check().run()
        self.assertEqual(set(plot_points(self.figures[-1])), set(range(12)))
        self.widget("checkbox", "Show new data").check().run()
        self.widget("checkbox", "Use a custom color for new data").uncheck().run()
        self.assert_ok()
        self.assertEqual(self.app.session_state["selected_indices"], [0, *query_rows])
        for row in query_rows:
            self.assertEqual(self.payloads[-1]["metadata"][row]["color"], original["metadata"][row]["color"])
        self.assertEqual(len(self.projections), fit_calls)

    def test_sequence_csv_with_multiple_queries_reuses_generation_and_projections(self):
        query = np.random.default_rng(13).normal(size=(3, 8)).astype("float32")
        csv = pd.DataFrame({"id": ["same", "synthetic-2", "synthetic-3"],
                            "sequence": ["ACD", "EFG", "HIK"],
                            "activity": ["assay A", "assay B", "assay A"]})
        self.uploads["Upload sequences and metadata (.csv)"] = Upload(csv.to_csv(index=False).encode(), "queries.csv")
        with (patch("pepspace.ui.workflow_ui.cached_encoder"),
              patch("pepspace.ui.workflow_ui.embed_sequences", return_value=query) as generate,
              patch("pepspace.projections.reference.fit_display", wraps=fit_display) as normalize):
            self.widget("selectbox", "Choose workflow").set_value("Project onto Veltri").run()
            generate.assert_not_called()
            self.widget("button", "Generate embeddings").click().run()
            self.assert_ok()
            np.testing.assert_array_equal(self.projections[-1][1], query)
            self.widget("selectbox", "Color by").set_value("Activity").run()
            self.check_independent_styles([12, 13, 14])
            generate.assert_called_once()
            normalize.assert_called_once()

    def test_amps_only_filters_both_views_and_preserves_hidden_selection(self):
        self.add_embedding_uploads()

        def plotted_rows():
            return {int(row[0]): (x, y) for trace in self.figures[-1].data
                    for row, x, y in zip(trace.customdata, trace.x, trace.y)}

        original = plotted_rows()
        original_globe = np.asarray(self.payloads[-1]["points"])
        self.event = {"revision": self.payloads[-1]["selection_revision"],
                      "event_id": "unlabeled-row", "selected_indices": [12]}
        self.app.run()
        self.assertEqual(self.app.session_state["selected_indices"], [12])

        self.widget("checkbox", "AMPs only").check().run()
        self.assert_ok()
        expected = set(range(1, 12, 2))
        self.assertEqual(plotted_rows(), {row: original[row] for row in expected})
        self.assertEqual({record["row_index"] for record in self.payloads[-1]["metadata"]
                          if record["visible"]}, expected)
        np.testing.assert_array_equal(self.payloads[-1]["points"], original_globe)

        self.widget("checkbox", "Show reference data").uncheck().run()
        self.assert_ok()
        self.assertEqual(plotted_rows(), {})
        self.assertFalse(any(record["visible"] for record in self.payloads[-1]["metadata"]))
        self.assertTrue(any("No peptides labeled AMP" in item.value for item in self.app.info))
        self.widget("checkbox", "Show new data").uncheck().run()
        self.assert_ok()
        self.assertTrue(any("Both layers are hidden" in item.value for item in self.app.info))

        self.widget("checkbox", "Show reference data").check().run()
        self.widget("checkbox", "Show new data").check().run()
        self.widget("checkbox", "AMPs only").uncheck().run()
        self.assert_ok()
        self.assertEqual(plotted_rows(), original)
        self.assertEqual(self.app.session_state["selected_indices"], [12])

    def test_filtered_gestures_and_exports_include_hidden_selection(self):
        self.add_embedding_uploads()
        self.select_globe([0, 12], "original-selection")
        self.widget("checkbox", "AMPs only").check().run()
        self.widget("checkbox", "Filter globe to selection").check().run()
        self.assert_ok()
        self.assertTrue(any("All selected peptides are hidden" in item.value for item in self.app.info))
        self.assertTrue(all(trace.selectedpoints is None for trace in self.figures[-1].data))
        self.assertTrue(any("0 visible · 2 hidden" in item.value for item in self.app.caption))

        self.select_2d([1])
        self.assertEqual(self.app.session_state["selected_indices"], [0, 1, 12])
        selection_table = next(table.value for table in self.app.dataframe if "visible" in table.value)
        self.assertEqual(selection_table["visible"].tolist(), [False, True, False])
        self.assertTrue(any("1 visible · 2 hidden" in item.value for item in self.app.caption))
        self.widget("button", "Save 2D Selection").click().run()
        self.widget("button", "Save 3D Sphere Coordinates").click().run()
        self.assert_ok()
        exports = self.root / "selections"
        for pattern in ("2d_selection_*.json", "3d_sphere_*.json"):
            saved = json.loads(next(exports.glob(pattern)).read_text())
            self.assertTrue(saved["amps_only"])
            self.assertTrue(saved["filter_globe_to_selection"])
            self.assertEqual(saved["visible_layers"], {"reference": True, "new": True})
            self.assertEqual(saved["selected_row_indices"], [0, 1, 12])
            self.assertEqual(saved["hidden_selected_row_indices"], [0, 12])
            self.assertEqual([saved["n_selected"], saved["n_visible_selected"], saved["n_hidden_selected"]], [3, 1, 2])

        self.select_globe([], "empty-gesture")
        self.assertEqual(self.app.session_state["selected_indices"], [0, 12])
        self.widget("checkbox", "Filter globe to selection").uncheck().run()
        self.select_globe([3], "visible-gesture")
        self.assertEqual(self.app.session_state["selected_indices"], [0, 3, 12])
        self.select_2d([])
        self.assertEqual(self.app.session_state["selected_indices"], [0, 12])
        self.select_globe([], "clear-all", clear_all=True)
        self.assertEqual(self.app.session_state["selected_indices"], [])

    def test_amp_filter_is_disabled_and_reset_when_dataset_has_no_confirmed_amps(self):
        self.widget("checkbox", "AMPs only").check().run()
        metadata_path = self.root / METADATA_PATH
        self.meta.assign(is_amp=False).to_csv(metadata_path, index=False)
        self.app.run()
        self.assert_ok()
        widget = self.widget("checkbox", "AMPs only")
        self.assertTrue(widget.disabled)
        self.assertFalse(widget.value)
        self.assertTrue(all(record["visible"] for record in self.payloads[-1]["metadata"]))
        self.assertTrue(all(record["is_amp"] is False for record in self.payloads[-1]["metadata"]))

        self.meta.to_csv(metadata_path, index=False)
        self.app.run()
        self.assert_ok()
        widget = self.widget("checkbox", "AMPs only")
        self.assertFalse(widget.disabled)
        self.assertFalse(widget.value)
        self.assertTrue(all(record["visible"] for record in self.payloads[-1]["metadata"]))

    def test_missing_or_mismatched_manifest_prevents_overlay(self):
        self.add_embedding_uploads(manifest=False)
        before = len(self.projections)
        self.assertTrue(any("manifest" in item.value for item in self.app.info))
        wrong = {**self.manifest, "shape": [1, 8], "pooling": "CLS"}
        self.uploads["Embedding manifest (.json) — required for overlay"] = Upload(json.dumps(wrong).encode(), "wrong.json")
        self.app.run()
        self.assertTrue(any("pooling" in item.value for item in self.app.error))
        self.assertEqual(len(self.projections), before)

    def test_overlay_hash_follows_selected_npz_matrix(self):
        original = BytesIO()
        np.save(original, self.X[:1])
        archive = BytesIO()
        np.savez_compressed(archive, embeddings=self.X[:1], alternate=self.X[1:2])
        manifest = {**self.manifest, "shape": [1, 8],
                    "embeddings_sha256": hashlib.sha256(original.getvalue()).hexdigest()}
        self.uploads["Upload embeddings"] = Upload(archive.getvalue(), "query.npz")
        self.uploads["Embedding manifest (.json) — required for overlay"] = Upload(json.dumps(manifest).encode(), "query.json")
        self.widget("selectbox", "Choose workflow").set_value("Project onto Veltri").run()
        self.widget("radio", "Upload format").set_value("Existing embeddings").run()
        self.widget("button", "Project dataset").click().run()
        self.assert_ok()
        np.testing.assert_array_equal(self.projections[-1][1], self.X[:1])
        before = len(self.projections)
        self.widget("selectbox", "Embedding array").set_value("alternate").run()
        self.assertTrue(any("SHA-256" in error.value for error in self.app.error))
        self.assertEqual(len(self.projections), before)

    def test_raw_sequence_upload_requires_explicit_generation_and_keeps_labels_optional(self):
        self.uploads["Upload sequences and metadata (.csv)"] = Upload(b"AA Sequence\n acde \n", "sequences.csv")
        with patch("pepspace.ui.workflow_ui.generated_embeddings", return_value=np.ones((1, 8), dtype="float32")) as generate:
            self.widget("selectbox", "Choose workflow").set_value("Project onto Veltri").run()
            self.assertEqual(self.widget("selectbox", "Sequence column").value, "AA Sequence")
            self.assertEqual(self.app.dataframe[0].value["AA Sequence"].tolist(), [" acde "])
            generate.assert_not_called()
            self.widget("button", "Generate embeddings").click().run()
            self.assert_ok()
            self.assertTrue(generate.called)
            self.assertEqual(generate.call_args.args[0], (" acde ",))
            self.assertEqual(generate.call_args.args[-2], self.manifest["checkpoint_sha256"])
            new = self.payloads[-1]["metadata"][-1]
            self.assertEqual((new["id"], new["sequence"], new["sequence_length"], new["is_amp"]), ("0", " acde ", 4, None))

    def test_format_mapping_metadata_display_and_downloads_preserve_source_rows(self):
        table = pd.DataFrame({"Record ID": ["001", "002", "003", "004"], "Chain": ["ACDE", "FGH", "IK", "LMN"],
                              "AMP classification": ["Confirmed", "Inactive", "Pending", ""],
                              "assay pH": ["6.20", "7.1", "7.4", "8"], "notes": ["<&>", "replicate", "NA", ""]})
        self.uploads["Upload sequences and metadata (.csv)"] = Upload(table.to_csv(index=False, sep=";").encode(), "assays.csv")
        baseline = len(self.projections)
        with (patch("pepspace.ui.workflow_ui.cached_encoder"),
              patch("pepspace.ui.workflow_ui.embed_sequences", return_value=self.X[:4]) as generate):
            self.widget("selectbox", "Choose workflow").set_value("Project onto Veltri").run()
            self.widget("selectbox", "Separator in assays.csv").set_value("Semicolon").run()
            self.assertEqual(self.widget("selectbox", "ID column").value, "Record ID")
            self.assertEqual(self.widget("selectbox", "AMP status column").value, "AMP classification")
            self.assertIsNone(self.widget("selectbox", "Sequence column").value)
            self.widget("selectbox", "Sequence column").set_value("Chain").run()
            self.assertTrue(any("1 valid · 3 invalid" in mark.value for mark in self.app.markdown))
            self.widget("multiselect", "Values for AMP").set_value(["confirmed"]).run()
            self.widget("multiselect", "Values for non-AMP").set_value(["inactive", "confirmed"]).run()
            self.widget("multiselect", "Values for unlabeled").set_value(["pending"]).run()
            self.assertTrue(any("only one group" in warning.value for warning in self.app.warning))
            self.assertTrue(any("3 valid · 1 invalid" in mark.value for mark in self.app.markdown))
            self.assertEqual(len(self.projections), baseline)
            generate.assert_not_called()

            self.widget("multiselect", "Values for non-AMP").set_value(["inactive"]).run()
            self.widget("button", "Generate embeddings").click().run()
            self.assert_ok()
            uploaded = self.payloads[-1]["metadata"][12:]
            self.assertEqual([row["id"] for row in uploaded], table["Record ID"].tolist())
            self.assertEqual([row["is_amp"] for row in uploaded], [True, False, None, None])
            self.assertEqual([row["sequence_length"] for row in uploaded], [4, 3, 2, 3])
            self.assertEqual(generate.call_args.args[0], tuple(table["Chain"]))

            fit_count = len(self.projections)
            original_points = self.payloads[-1]["points"]
            self.widget("multiselect", "Metadata fields to display").set_value(["notes"]).run()
            self.select_globe([12, 14], "custom-fields")
            self.assertEqual(self.payloads[-1]["metadata"][12]["hover_metadata"], {"notes": "<&>"})
            custom_trace = next(trace for trace in self.figures[-1].data if any(row[0] == 12 for row in trace.customdata))
            self.assertIn("notes=", custom_trace.hovertemplate)
            self.assertTrue(any(row[0] == 12 and "&lt;&amp;&gt;" in row for row in custom_trace.customdata))
            selected_table = next(item.value for item in self.app.dataframe if "visible" in item.value)
            self.assertEqual(selected_table["metadata.notes"].tolist(), ["<&>", "NA"])
            self.assertNotIn("metadata.assay pH", selected_table)

            self.widget("selectbox", "ID column").select_index(0).run()
            self.assertEqual(self.app.session_state["selected_indices"], [12, 14])
            self.assertEqual(self.payloads[-1]["metadata"][12]["id"], "0")
            self.assertEqual(self.payloads[-1]["points"], original_points)
            self.assertEqual(len(self.projections), fit_count)
            generate.assert_called_once()

            for label, start in (("Download selected rows (.csv)", [0, 2]), ("Download all projected rows (.csv)", list(range(4)))):
                exported = pd.read_csv(BytesIO(self.downloads[label].encode()), dtype=str, keep_default_na=False)
                query = exported.loc[exported["role"].eq("New")].reset_index(drop=True)
                pd.testing.assert_frame_equal(query[table.add_prefix("metadata.").columns],
                                              table.iloc[start].reset_index(drop=True).add_prefix("metadata."))
            self.widget("button", "Save 2D Selection").click().run()
            selection = json.loads(next((self.root / "selections").glob("2d_selection_*.json")).read_text())
            self.assertEqual(selection["selected_metadata"][0], {
                "row_index": 12, "metadata": {**dict.fromkeys(self.meta), **table.iloc[0].to_dict()},
            })

    def test_invalid_sequences_are_reported_together_without_inference_or_row_dropping(self):
        contents = b"amino-acid sequence\nACDE\n\nAC*\nAX\nA B\n" + b"A" * 513 + b"\n"
        self.uploads["Upload sequences and metadata (.csv)"] = Upload(contents, "invalid.csv")
        baseline = len(self.projections)
        with patch("pepspace.ui.workflow_ui.generated_embeddings") as generate:
            self.widget("selectbox", "Choose workflow").set_value("Project onto Veltri").run()
            self.assertEqual(self.widget("selectbox", "Sequence column").value, "amino-acid sequence")
            self.assertTrue(any("1 valid · 5 invalid" in mark.value for mark in self.app.markdown))
            invalid = next(item.value for item in self.app.dataframe if "Issue" in item.value)
            self.assertEqual(invalid["Data row"].tolist(), [2, 3, 4, 5, 6])
            self.assertTrue(all(text in issue for text, issue in zip(
                ["nonempty", "'*'", "vocabulary: X", "whitespace", "exceeds 512"], invalid["Issue"],
            )))
            self.assertFalse(any(button.label == "Generate embeddings" for button in self.app.button))
            generate.assert_not_called()
            self.assertEqual(len(self.projections), baseline)

    def test_generated_embeddings_must_match_the_uploaded_row_count(self):
        self.uploads["Upload sequences and metadata (.csv)"] = Upload(b"SEQ\nACD\nEFG\n", "mismatch.csv")
        baseline = len(self.projections)
        with patch("pepspace.ui.workflow_ui.generated_embeddings", return_value=self.X[:1]):
            self.widget("selectbox", "Choose workflow").set_value("Project onto Veltri").run()
            self.widget("button", "Generate embeddings").click().run()
        self.assertTrue(any("Row mismatch" in error.value for error in self.app.error))
        self.assertEqual(len(self.projections), baseline)

    def test_guide_templates_are_available_on_start(self):
        self.assertTrue(any(expander.label == "How to use PepSpace" for expander in self.app.expander))
        minimal = pd.read_csv(BytesIO(self.downloads["Download minimal CSV template"].encode()))
        detailed = pd.read_csv(BytesIO(self.downloads["Download detailed CSV template"].encode()))
        self.assertEqual(minimal.columns.tolist(), ["sequence"])
        self.assertEqual(minimal["sequence"].tolist(), detailed["sequence"].tolist())
        self.assertIn("is_amp", detailed.columns)
        self.assertGreaterEqual(len(minimal), 3)

    def test_independent_upload_and_custom_holdout_work_without_a_manifest(self):
        array = BytesIO()
        np.save(array, self.X[:8])
        self.uploads["Upload embeddings"] = Upload(array.getvalue(), "custom.npy")
        self.uploads["Attach metadata (optional)"] = Upload(self.meta.iloc[:8].to_csv(index=False).encode(), "custom.csv")
        self.widget("radio", "Dataset").set_value("Upload my data").run()
        self.widget("button", "Project dataset").click().run()
        self.assert_ok()
        self.assertEqual(len(self.payloads[-1]["points"]), 8)
        self.assertIsNone(self.projections[-1][1])
        self.widget("selectbox", "Choose workflow").set_value("Holdout demo").run()
        self.widget("radio", "Holdout dataset").set_value("Upload my data").run()
        self.widget("button", "Project dataset").click().run()
        self.assert_ok()
        self.widget("number_input", "Held-out peptides").set_value(2).run()
        self.assert_ok()
        self.assertEqual(self.projections[-1][0].shape, (6, 8))
        self.assertEqual(self.projections[-1][1].shape, (2, 8))

    def test_pair_row_mismatch_stops_before_projection(self):
        self.add_embedding_uploads()
        before = len(self.projections)
        self.uploads["Attach metadata (optional)"] = Upload(b"sequence\nAAA\nCCC\n", "wrong.csv")
        self.app.run()
        self.assertTrue(any("Row mismatch" in error.value for error in self.app.error))
        self.assertEqual(len(self.projections), before)

    def test_sample_maps_numeric_ids_and_labels_only_after_confirmation(self):
        sample = PROJECT_ROOT / EXAMPLE_EMBEDDINGS_PATH
        self.uploads["Upload embeddings"] = Upload(sample.read_bytes(), sample.name)
        table = pd.read_csv(sample)
        dimensions = [f"emb_{i}" for i in range(1, 9)]
        before = len(self.projections)
        self.widget("radio", "Dataset").set_value("Upload my data").run()
        self.assertEqual(self.widget("multiselect", "Embedding columns").value, dimensions)
        self.assertEqual(self.widget("selectbox", "ID column").value, "specimen_no")
        self.assertEqual(self.widget("selectbox", "Label column").value, "cohort")
        self.assertIsNone(self.widget("selectbox", "Sequence column").value)
        self.assertEqual(len(self.projections), before)
        self.widget("button", "Project dataset").click().run()
        self.assert_ok()
        self.assertEqual(self.widget("selectbox", "Color by").value, "Highlight upload")
        traces = self.figures[-1].data
        self.assertEqual([trace.name for trace in traces if trace.showlegend], ["Uploaded data"])
        self.assertTrue(all(trace.marker.color == "#a855f7" and trace.marker.symbol == "diamond" for trace in traces))
        self.assertTrue(all(row["color"] == "#a855f7" and row["point_symbol"] == "diamond"
                            for row in self.payloads[-1]["metadata"]))
        self.widget("selectbox", "Color by").set_value("Label").run()
        self.assert_ok()
        np.testing.assert_array_equal(self.projections[-1][0], table[dimensions].to_numpy(dtype=np.float32))
        self.assertEqual([row["id"] for row in self.payloads[-1]["metadata"]], table.specimen_no.astype(str).tolist())
        self.assertEqual([row["display_label"] for row in self.payloads[-1]["metadata"]], table.cohort.tolist())
        self.assertEqual({trace.name for trace in self.figures[-1].data}, set(table.cohort))
        before = len(self.projections)
        self.widget("multiselect", "Embedding columns").set_value(dimensions[:-1]).run()
        self.assertEqual(len(self.projections), before)
        self.widget("button", "Project dataset").click().run()
        self.assert_ok()
        self.assertEqual(self.projections[-1][0].shape, (len(table), 7))
        self.assertEqual(self.widget("selectbox", "Color by").value, "Highlight upload")

    def test_npz_with_shuffled_tsv_matches_distinct_keys_and_blocks_ambiguous_ids(self):
        ids = ["0004", "0002", "0001", "0003"]
        array = BytesIO()
        np.savez_compressed(array, vectors=self.X[:4], catalog=ids)
        self.uploads["Upload embeddings"] = Upload(array.getvalue(), "vectors.npz")
        self.uploads["Attach metadata (optional)"] = Upload(
            b"activity\tsample_id\nfour\t0004\none\t0001\nthree\t0003\ntwo\t0002\n", "details.tsv")
        self.widget("radio", "Dataset").set_value("Upload my data").run()
        self.widget("selectbox", "Embedding array").set_value("vectors").run()
        self.widget("selectbox", "Identifier array (optional)").set_value("catalog").run()
        self.widget("radio", "Match metadata by").set_value("Identifier").run()
        self.assertEqual(self.widget("selectbox", "ID in metadata").value, "sample_id")
        self.widget("button", "Project dataset").click().run()
        self.assert_ok()
        np.testing.assert_array_equal(self.projections[-1][0], self.X[:4])
        records = self.payloads[-1]["metadata"]
        self.assertEqual([row["id"] for row in records], ids)
        self.assertEqual([row["activity"] for row in records], ["four", "two", "one", "three"])
        before = len(self.projections)
        self.uploads["Attach metadata (optional)"] = Upload(
            b"activity\tsample_id\nfour\t0004\none\t0001\nthree\t0003\nextra\t0004\n", "details.tsv")
        self.app.run()
        self.widget("radio", "Match metadata by").set_value("Identifier").run()
        self.assertTrue(any("Duplicate identifiers" in error.value for error in self.app.error))
        self.assertEqual(len(self.projections), before)

    def test_standalone_numpy_matrix_generates_row_ids_without_metadata(self):
        buffer = BytesIO()
        np.save(buffer, self.X)
        self.uploads["Upload embeddings"] = Upload(buffer.getvalue(), "model_output.npy")
        self.widget("radio", "Dataset").set_value("Upload my data").run()
        self.widget("button", "Project dataset").click().run()
        self.assert_ok()
        np.testing.assert_array_equal(self.projections[-1][0], self.X)
        self.assertEqual([row["id"] for row in self.payloads[-1]["metadata"]], [str(i) for i in range(len(self.X))])


if __name__ == "__main__":
    unittest.main()
