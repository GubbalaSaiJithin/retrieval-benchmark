"""Fetch pinned public data/model files, then use them offline."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

CACHE = Path(".cache")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DATA_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
DATA_SHA = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
MODEL_SHA = {
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
}


def get_file(url: str, dest: Path, checksum: str, offline: bool):
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == checksum:
        return
    if offline:
        raise ValueError(f"{dest} missing or corrupt. Run without --offline to download.")
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {dest.name} ...", flush=True)
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=(15, 120))
            response.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    if hashlib.sha256(response.content).hexdigest() != checksum:
        raise ValueError(f"Unexpected checksum for {dest}. No changes written.")
    temp = dest.with_suffix(dest.suffix + ".tmp")
    temp.write_bytes(response.content)
    temp.replace(dest)


def read_texts(archive: ZipFile, key: str) -> dict[str, str]:
    texts = {}
    with archive.open(f"scifact/{key}.jsonl") as stream:
        for line in stream:
            record = json.loads(line)
            id_ = record["_id"]
            text = (record.get("title", "") + " " + record["text"]).strip()
            if id_ in texts or not text:
                raise ValueError(f"Duplicate ID or missing text in {key}: {id_}")
            texts[id_] = text
    return texts


def load_data(offline: bool):
    path = CACHE / "scifact.zip"
    get_file(DATA_URL, path, DATA_SHA, offline)
    with ZipFile(path) as archive:
        corpus = read_texts(archive, "corpus")
        queries = read_texts(archive, "queries")
        with archive.open("scifact/qrels/test.tsv") as qrels:
            truth = {}
            rows = csv.DictReader(io.TextIOWrapper(qrels, encoding="utf-8"), delimiter="\t")
            for row in rows:
                qid, docid = row["query-id"], row["corpus-id"]
                if docid not in corpus or qid not in queries or row["score"] != "1":
                    raise ValueError(f"Unexpected test judgment: {row}")
                truth.setdefault(qid, set()).add(docid)
    test = {qid: queries[qid] for qid in sorted(truth, key=int)}
    return dict(sorted(corpus.items())), test, truth


def model_folder(offline: bool) -> Path:
    base = f"https://huggingface.co/{MODEL}/resolve/{REVISION}"
    folder = CACHE / "minilm"
    for filename, sha in MODEL_SHA.items():
        get_file(f"{base}/{filename}", folder / filename, sha, offline)
    return folder
