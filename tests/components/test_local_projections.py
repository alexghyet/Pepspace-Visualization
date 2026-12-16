"""Verify a completed map reopens through the app without its source inputs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from pepspace.components.local_projections.local_projections import decode_projection, encode_projection
from pepspace.paths import PROJECT_ROOT
from pepspace.projections.reference import apply_display
from pepspace.projections.sphere import fit_embeddings_in_sphere, project_embeddings_to_sphere
from pepspace.datasets.workflow import plot_metadata
from pepspace.ui.workflow_ui import EXPLORE, HOLDOUT


def snapshot(method, *, overlay=False, sphere_layout="Sphere surface"):
    meta = pd.DataFrame({"id": ["001", "001", "003"], "sequence": ["AAAA", "", "WWW"],
                         "amp": [True, None, False], "amount": [1e-18, None, 1.5]})
    df = plot_metadata(meta)
    if overlay:
        df["role"] = ["Reference", "Reference", "Held-out"]
        df["source_row_index"] = [2, 0, 1]
    xy = (np.arange(6, dtype=np.float64).reshape(3, 2) + np.finfo(float).eps) / 3
    nd = np.array([[1, 2, 4, 8], [1, 4, 4, 8], [2, 3, 7, 8]], dtype=np.float32)
    if overlay:
        transform = dict(mean=[1, 3, 4, 8], components=[[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]], scale=.9)
        globe = apply_display(nd, transform, sphere_layout)
    else:
        transform = None
        globe = fit_embeddings_in_sphere(nd) if sphere_layout == "Inside globe" else project_embeddings_to_sphere(nd)
    context = dict(
        workflow=HOLDOUT if overlay else EXPLORE, reference_count=2 if overlay else 0,
        dataset={"fingerprint": "example", "embeddings_source": "input.npy"},
        embedding_manifest={"embedding_origin": "Lab cluster run 42", "model": "PeptideBERT"} if overlay else None,
        query_manifest=None, display_transform=transform, library_versions={"umap-learn": "test"},
        parameter_sources={2: "Test", 4: "Test"},
        parameters_by_dimension={2: {"method": method, "seed": 1}, 4: {"method": method, "seed": 2}},
    )
    view = dict(sphere_layout=sphere_layout, show_reference=False, color_by="Activity", show_axes=False,
                bubble_column="amount", metadata_fields=["id"], filter_globe_selection=False)
    selection = SimpleNamespace(rows=[1, 2], bounds={"x_min": 0.1})
    return encode_projection(context, df, meta, (xy, nd, globe), view, selection), (xy, nd, globe)


class LocalProjectionTests(unittest.TestCase):
    def test_round_trip_retains_exact_coordinates_labels_and_provenance(self):
        for method in ("UMAP", "densMAP"):
            encoded, coordinates = snapshot(method)
            restored = decode_projection(encoded)
            for original, result in zip(coordinates, (restored.xy, restored.nd, restored.globe)):
                np.testing.assert_array_equal(result, original)
                self.assertEqual(result.dtype, original.dtype)
            self.assertEqual(restored.df["id"].tolist(), ["001", "001", "003"])
            self.assertEqual(restored.df["is_amp"].tolist(), [True, None, False])
            self.assertEqual(restored.meta["id"].tolist(), ["001", "001", "003"])
            self.assertEqual(restored.meta["amount"].iat[0], 1e-18)
            self.assertEqual(restored.context["parameters_by_dimension"]["4"], {"method": method, "seed": 2})
            self.assertIsNone(restored.context["embedding_manifest"])

    def test_incompatible_or_unaligned_data_is_rejected(self):
        encoded, _ = snapshot("UMAP")
        for update in ({"version": 2}, {"selected_rows": [3]}, {"coordinates": [[[1, 2]], [], []]}):
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, "damaged or uses an unsupported format"):
                decode_projection(json.dumps({**json.loads(encoded), **update}))

    def test_embedding_only_map_preserves_metadata_row_count(self):
        encoded, coordinates = snapshot("UMAP")
        restored = decode_projection(encoded)
        empty_metadata = pd.DataFrame(index=range(len(restored.df)))
        selection = SimpleNamespace(rows=[], bounds=None)
        encoded = encode_projection(restored.context, restored.df, empty_metadata, coordinates, restored.view, selection)
        self.assertEqual(decode_projection(encoded).meta.shape, (3, 0))

    def test_saved_standalone_projection_switches_to_sphere_surface(self):
        encoded, (_, _, inside) = snapshot("densMAP", sphere_layout="Inside globe")
        event = {"event_id": "open-id", "name": "Saved Veltri", "projection": encoded}
        app_path = PROJECT_ROOT / "app.py"
        with (patch("pepspace.components.local_projections.local_projections.local_projection_library", return_value=event),
              patch("pepspace.projections.runtime.get_umap_projection") as fit,
              patch("pepspace.components.globe.globe_view.render_globe", return_value=None) as plot_globe):
            app = AppTest.from_file(str(app_path)).run()
            layout = next(radio for radio in app.radio if radio.label == "Point layout")
            self.assertEqual(layout.value, "Inside globe")
            np.testing.assert_array_equal(plot_globe.call_args.args[0]["points"], inside)

            layout.set_value("Sphere surface").run()
            self.assertFalse(app.exception, [item.message for item in app.exception])
            payload = plot_globe.call_args.args[0]
            np.testing.assert_allclose(np.linalg.norm(payload["points"], axis=1), 1)
            self.assertEqual(payload["selected_indices"], [1, 2])

            next(radio for radio in app.radio if radio.label == "Point layout").set_value("Inside globe").run()
            np.testing.assert_array_equal(plot_globe.call_args.args[0]["points"], inside)
            fit.assert_not_called()

    def test_open_uses_existing_views_without_upload_or_fit(self):
        encoded, (_, _, globe) = snapshot("UMAP", overlay=True)
        event = {"event_id": "open-id", "name": "Holdout run", "projection": encoded}
        app_source = (PROJECT_ROOT / "app.py").read_text(encoding="utf8")
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        app_path = Path(directory.name) / "app.py"
        app_path.write_text(app_source, encoding="utf8")
        with (patch("pepspace.components.local_projections.local_projections.local_projection_library", return_value=event),
              patch("pepspace.components.local_projections.local_projections._component") as component,
              patch("pepspace.ui.workflow_ui.prepare_workflow") as prepare,
              patch("pepspace.projections.runtime.get_umap_projection") as fit,
              patch("pepspace.projections.reference.get_reference_projection") as fit_reference,
              patch("pepspace.components.globe.globe_view.render_globe", return_value=None) as plot_globe):
            app = AppTest.from_file(str(app_path)).run()
            self.assertFalse(app.exception, [item.message for item in app.exception])
            self.assertFalse(app.error)
            payload = plot_globe.call_args.args[0]
            np.testing.assert_array_equal(payload["points"], globe)
            self.assertEqual(payload["selected_indices"], [1, 2])
            self.assertEqual([row["visible"] for row in payload["metadata"]], [False, False, True])
            self.assertEqual([row["source_row_index"] for row in payload["metadata"]], [2, 0, 1])
            self.assertFalse(payload["show_axes"])
            self.assertTrue(payload["show_hover_labels"])
            self.assertEqual(next(radio.value for radio in app.radio if radio.label == "Selection Mode"), "box")
            self.assertEqual(next(slider.value for slider in app.slider if slider.label == "Reference point size"), 2)
            self.assertTrue(any("Lab cluster run 42" in item.value for item in app.text))
            self.assertTrue(any("Projection method (4D): UMAP" in item.value for item in app.text))
            next(box for box in app.checkbox if box.label == "Show reference data").check().run()
            self.assertFalse(app.exception, [item.message for item in app.exception])
            self.assertTrue(all(row["visible"] for row in plot_globe.call_args.args[0]["metadata"]))
            next(box for box in app.checkbox if box.label == "AMPs only").check().run()
            next(box for box in app.checkbox if box.label == "Filter globe to selection").check().run()
            next(button for button in app.button if button.label == "Save 2D Selection").click().run()
            export_path = next((app_path.parent / "selections").glob("2d_selection_*.json"))
            exported = json.loads(export_path.read_text(encoding="utf8"))
            self.assertEqual(exported["visible_layers"], {"reference": True, "new": True})
            self.assertTrue(exported["amps_only"])
            self.assertTrue(exported["filter_globe_to_selection"])
            self.assertEqual(exported["selected_row_indices"], [1, 2])
            self.assertEqual(exported["hidden_selected_row_indices"], [1, 2])

            layout = next(radio for radio in app.radio if radio.label == "Point layout")
            self.assertEqual(layout.value, "Sphere surface")
            layout.set_value("Inside globe").run()
            self.assertFalse(app.exception, [item.message for item in app.exception])
            inside = [[0, 0, -.9], [0, 0, .9], [2.7, .9, 0]]
            np.testing.assert_allclose(plot_globe.call_args.args[0]["points"], inside)

            next(slider for slider in app.slider if slider.label == "Held-out data point size").set_value(8).run()
            next(text for text in app.text_input if text.label == "Projection name").set_value("Updated")
            next(button for button in app.button if button.label == "Save on this device").click().run()
            self.assertFalse(app.exception, [item.message for item in app.exception])
            record = component.return_value.call_args.kwargs["record"]
            resaved = decode_projection(record["projection"])
            self.assertEqual(record["name"], "Updated")
            self.assertEqual(resaved.view["sphere_layout"], "Inside globe")
            np.testing.assert_allclose(resaved.globe, inside)
            self.assertEqual(resaved.view["new_size"], 8)
            self.assertEqual(resaved.view["reference_size"], 2)
            self.assertIsNone(resaved.view["new_color"])
            self.assertTrue(resaved.view["amps_only"])
            self.assertEqual(resaved.selected_rows, [1, 2])
            prepare.assert_not_called()
            fit.assert_not_called()
            fit_reference.assert_not_called()
