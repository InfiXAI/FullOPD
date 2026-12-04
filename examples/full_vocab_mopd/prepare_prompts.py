"""Build a small math/code prompt JSONL from GSM8K and MBPP."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("work_dir", type=Path)
root = parser.parse_args().work_dir

sources = [
    ("math", "openai/gsm8k", "main/train-00000-of-00001.parquet", "question"),
    ("code", "google-research-datasets/mbpp", "full/train-00000-of-00001.parquet", "text"),
]

groups = []
for teacher, repo, filename, field in sources:
    path = hf_hub_download(repo, filename, repo_type="dataset", cache_dir=root / "data")
    rows = pq.read_table(path, columns=[field]).to_pylist()[:8]
    groups.append([
        {"prompt": [{"role": "user", "content": r[field]}], "metadata": {"teacher": teacher}}
        for r in rows
    ])

with (root / "prompts.jsonl").open("w") as f:
    for pair in zip(*groups):
        for item in pair:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
