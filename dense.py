"""Build a compact sentence index on CPU with masked mean pooling."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from assets import CACHE, REVISION, model_folder

MAX_TOKENS = 256
DIM = 384


def encode(texts: list[str], offline: bool, threads: int) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    folder = model_folder(offline)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True)
    model.eval()
    vectors = np.empty((len(texts), DIM), dtype=np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.inference_mode():
        for start in range(0, len(order), 16):
            indices = order[start:start + 16]
            tokens = tokenizer([texts[i] for i in indices], max_length=MAX_TOKENS,
                               padding=True, truncation=True, return_tensors="pt")
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            vectors[indices] = torch.nn.functional.normalize(mean, p=2, dim=1).numpy()
            if start % 320 == 0:
                print(f"Encoded {start + len(indices)} of {len(texts)} texts", flush=True)
    return vectors


def embedding_matrix(texts: list[str], offline: bool, threads: int, rebuild: bool) -> np.ndarray:
    key = [REVISION, MAX_TOKENS, "masked_mean_l2_v1", texts]
    digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    filename = CACHE / f"vectors-{digest}.npy"
    if filename.exists() and not rebuild:
        vectors = np.load(filename, allow_pickle=False)
    else:
        vectors = encode(texts, offline, threads)
        with filename.with_suffix(".tmp").open("wb") as stream:
            np.save(stream, vectors, allow_pickle=False)
        filename.with_suffix(".tmp").replace(filename)
    if (vectors.shape != (len(texts), DIM) or
            not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)):
        raise ValueError("Invalid cached embeddings. Try --rebuild.")
    return vectors
