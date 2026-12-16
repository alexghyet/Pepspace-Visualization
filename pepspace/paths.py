"""Project root and default paths relative to it."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EMBEDDING_DIRECTORY = "data/embeddings/veltri_peptidebert_sol_v2"
EMBEDDINGS_PATH = f"{EMBEDDING_DIRECTORY}/veltri_embeddings.npy"
METADATA_PATH = f"{EMBEDDING_DIRECTORY}/veltri_metadata.csv"
MANIFEST_PATH = f"{EMBEDDING_DIRECTORY}/manifest.json"
CHECKPOINT_PATH = ".cache/peptidebert/v2.0/sol/model.pt"
VELTRI_PATH = "data/raw/veltri/all_veltri.csv"
EXAMPLE_EMBEDDINGS_PATH = "data/examples/sample_embeddings.csv"
