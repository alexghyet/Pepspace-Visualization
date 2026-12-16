def example_manifest():
    return dict(model="ChakradharG/PeptideBERT", task="sol", checkpoint_sha256="a" * 64,
                pooling="residue mean", encoding="no special tokens", truncation=False, shape=[12, 8])
