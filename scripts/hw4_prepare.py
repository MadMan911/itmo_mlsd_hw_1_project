"""Export only passage vectors for serving; query caches and qrels are excluded."""

import argparse
import json
from pathlib import Path

import numpy as np

from app.corpus import sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root
    corpus = root / "data/processed/hw3_v1/chunks.jsonl"
    manifest = json.loads((root / "reports/hw3/data_manifest.json").read_text())
    with np.load(root / "models/hw3_embeddings.npz", allow_pickle=False) as cache:
        if str(cache["corpus_sha256"]) != manifest["corpus_sha256"]:
            raise ValueError("Passage cache does not match frozen corpus")
        passages = cache["passages"]
    if sha256(corpus.read_bytes()) != manifest["corpus_sha256"]:
        raise ValueError("Corpus does not match historical snapshot")
    out = root / "data/processed/hw4_full"
    out.mkdir(parents=True, exist_ok=False)
    (out / "chunks.jsonl").write_bytes(corpus.read_bytes())
    np.savez_compressed(out / "passages.npz", passages=passages)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "corpus_sha256": manifest["corpus_sha256"],
                "passages": len(passages),
                "embeddings_sha256": sha256((out / "passages.npz").read_bytes()),
                "encoder_revision": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
                "contents": "passage embeddings only; no questions or labels",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Serving index prepared: {out}")


if __name__ == "__main__":
    main()
