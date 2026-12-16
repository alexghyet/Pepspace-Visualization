"""Browser bridge and data format for reopening a completed projection."""

from base64 import b64decode, b64encode
from dataclasses import dataclass
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.components.v1 import declare_component

from utils.linked_selection import SELECTION_DRAG_MODES
from utils.projection_settings import STUDY_METHODS
from utils.sphere_projection import SPHERE_LAYOUTS


@st.cache_resource
def _component():
    return declare_component("local_projections", path=str(Path(__file__).with_name("local_projections_frontend")))


def local_projection_library():
    return _component()(mode="library", key="local_projection_library", default=None)


def save_local_projection(name, context, df, meta, coordinates, view, selection):
    name = name.strip()
    if not name:
        st.error("Enter a name for this projection.")
        return
    try:
        snapshot = encode_projection(context, df, meta, coordinates, view, selection)
    except (TypeError, ValueError):
        st.error("This projection contains data that could not be saved.")
        return
    methods = ", ".join(f"{dimension}D {params['method']}" for dimension, params in context["parameters_by_dimension"].items())
    _component()(mode="save", key="local_projection_write", record={
        "id": uuid4().hex, "name": name, "projection": snapshot,
        "summary": f"{methods} · {len(df):,} peptides",
    })


def encode_projection(context, df, meta, coordinates, view, selection):
    def table(frame):
        # Keep the full precision of measurement columns and represent missing values as null.
        values = frame.astype(object)
        present = values.notna() & ~values.isin([np.inf, -np.inf])
        return values.where(present, None).to_dict(orient="split")

    return json.dumps({
        "version": 1, "context": context,
        "rows": table(df), "metadata": table(meta),
        "coordinates": [{"dtype": array.dtype.str, "shape": list(array.shape),
                         "data": b64encode(array.tobytes()).decode("ascii")} for array in coordinates],
        "view": view, "selected_rows": selection.rows, "selection_bounds": selection.bounds,
    }, allow_nan=False, default=str)


@dataclass
class SavedProjection:
    context: dict
    df: pd.DataFrame
    meta: pd.DataFrame
    xy: np.ndarray
    nd: np.ndarray
    globe: np.ndarray
    view: dict
    selected_rows: list
    selection_bounds: dict | None


def _decode_coordinates(record):
    dtype = np.dtype(record["dtype"])
    if dtype.kind != "f" or dtype.itemsize not in (4, 8):
        raise ValueError("Invalid coordinate format.")
    return np.frombuffer(b64decode(record["data"], validate=True), dtype=dtype).reshape(record["shape"])


def decode_projection(snapshot):
    """Read the versioned snapshot as data and check its row and coordinate mapping."""
    try:
        data = json.loads(snapshot)
        if data["version"] != 1:
            raise ValueError("This saved projection uses an unsupported format.")
        df, meta = (pd.DataFrame(**data[field]) for field in ("rows", "metadata"))
        xy, nd, globe = map(_decode_coordinates, data["coordinates"])
        context, view = data["context"], data["view"]
        row_count = len(df)
        columns = {"row_index", "id", "sequence", "sequence_length", "is_amp", "label", "class_label",
                   "activity", "structure_id", "dataset", "role", "source_row_index"}
        if not columns.issubset(df) or not row_count or len(meta) != row_count or not df["row_index"].equals(pd.Series(range(row_count))):
            raise ValueError("Invalid peptide row mapping.")
        if (xy.shape != (row_count, 2) or nd.ndim != 2 or nd.shape[0] != row_count
                or not 3 <= nd.shape[1] <= 8 or globe.shape != (row_count, 3)
                or any(not np.isfinite(array).all() for array in (xy, nd, globe))):
            raise ValueError("Invalid saved coordinates.")
        if any(context["parameters_by_dimension"][str(dim)]["method"] not in STUDY_METHODS
               for dim in (2, nd.shape[1])):
            raise ValueError("Invalid projection method.")
        if not isinstance(view, dict) or not isinstance(context["dataset"], dict):
            raise ValueError("Invalid projection metadata.")
        if (view["sphere_layout"] not in SPHERE_LAYOUTS
                or view.get("select_mode", "box") not in SELECTION_DRAG_MODES):
            raise ValueError("Invalid display settings.")
        if not isinstance(context["dataset"]["fingerprint"], str):
            raise ValueError("Invalid dataset fingerprint.")
        if not 0 <= context["reference_count"] < row_count or not isinstance(context["workflow"], str):
            raise ValueError("Invalid reference rows.")
        rows, bounds = data["selected_rows"], data["selection_bounds"]
        if not isinstance(rows, list) or any(type(row) is not int or not 0 <= row < row_count for row in rows):
            raise ValueError("Invalid selected rows.")
        if bounds is not None and not isinstance(bounds, dict):
            raise ValueError("Invalid selection bounds.")
        df["is_amp"] = df["is_amp"].astype(object).where(df["is_amp"].notna(), None)
        df["sequence_length"] = pd.array(df["sequence_length"], dtype="Int64").astype(object)
        df["sequence_length"] = df["sequence_length"].where(df["sequence_length"].notna(), None)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError, ValueError) as error:
        raise ValueError("This saved projection is damaged or uses an unsupported format.") from error
    return SavedProjection(context, df, meta, xy, nd, globe, view, sorted(set(rows)), bounds)


def embedding_origin_fields(is_overlay):
    if is_overlay:
        return {"embedding_manifest": "Reference embedding origin", "query_manifest": "Query embedding origin"}
    return {"embedding_manifest": "Embedding origin"}


def show_projection_provenance(context):
    with st.expander("How this projection was made", expanded=True):
        st.text(f"Data source: {context['dataset'].get('embeddings_source', 'Unknown')}")
        for field, label in embedding_origin_fields(context["reference_count"] > 0).items():
            manifest = context.get(field)
            manifest = manifest if isinstance(manifest, dict) else {}
            origin = manifest.get("embedding_origin") or "Compute location or run unknown"
            details = " · ".join(str(manifest[key]) for key in ("model", "task", "device") if manifest.get(key))
            st.text(f"{label}: {origin}" + (f" ({details})" if details else ""))
        for dimension, params in context["parameters_by_dimension"].items():
            st.text(f"Projection method ({dimension}D): {params['method']}")
        st.json({key: context[key] for key in ("embedding_manifest", "query_manifest", "parameters_by_dimension",
                                              "parameter_sources", "library_versions", "display_transform")}, expanded=False)
