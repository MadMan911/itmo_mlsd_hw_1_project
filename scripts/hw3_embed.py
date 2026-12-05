"""Download pinned public models or encode HW3 inputs on CPU, without fitting labels."""

from __future__ import annotations

import argparse
import os

from scripts.hw3_common import CACHE
from scripts.hw3_data import CORPUS, QUESTIONS, ROOT, read_jsonl

from app.corpus import sha256

REVISIONS = {
    "intfloat/multilingual-e5-small": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    "mlx-community/Qwen2.5-1.5B-Instruct-4bit": "8b403126fc14f14cfc99bb4cfa72ecbc129ea677",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download

        for (repo, revision), name in zip(REVISIONS.items(), ["e5", "qwen"], strict=True):
            snapshot_download(
                repo,
                revision=revision,
                local_dir=ROOT / "models" / name,
                allow_patterns=[
                    "*.json",
                    "*.safetensors",
                    "tokenizer*",
                    "vocab*",
                    "merges*",
                    "sentencepiece*",
                    "1_Pooling/*",
                ],
            )
        return
    if CACHE.exists():
        raise FileExistsError("Embedding cache is immutable; remove only for an intentional rerun")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(2)
    encoder = SentenceTransformer(str(ROOT / "models/e5"), device="cpu")
    encoder.max_seq_length = 512
    passages, questions = read_jsonl(CORPUS), read_jsonl(QUESTIONS)
    p = encoder.encode(
        ["passage: " + c["text"] for c in passages],
        batch_size=8,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    q = encoder.encode(
        ["query: " + r["question"] for r in questions],
        batch_size=8,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    np.savez_compressed(
        CACHE,
        passages=p,
        queries=q,
        question_ids=[r["question_id"] for r in questions],
        corpus_sha256=sha256(CORPUS.read_bytes()),
        questions_sha256=sha256(QUESTIONS.read_bytes()),
    )
    print(f"Encoded {len(p)} passages, {len(q)} questions; dimension {p.shape[1]}")


if __name__ == "__main__":
    main()
