"""Offline operator step. Run once with the deployment retriever environment."""
import argparse
import json
from pathlib import Path


def convert(index_dir):
    from datasets import load_dataset, load_from_disk

    source = index_dir / "wiki-18.jsonl"
    output = index_dir / "wiki-18.arrow"
    output.mkdir(exist_ok=False)
    dataset = load_dataset("json", data_files=str(source), split="train", num_proc=1)
    if "contents" not in dataset.column_names or not len(dataset):
        raise ValueError("invalid source corpus")
    dataset.save_to_disk(str(output))
    stored = load_from_disk(str(output), keep_in_memory=False)
    if len(dataset) != len(stored):
        raise ValueError("Arrow corpus size mismatch")
    for start in range(0, len(stored), 4096):
        if stored[start:start+4096] != dataset[start:start+4096]:
            raise ValueError(f"corpus order or content changed near row {start}")
    # Missing receipt always fails closed, including an interrupted conversion.
    with (output / "source.json").open("x") as fp:
        json.dump({"source": source.name, "rows": len(dataset), "order": "original"}, fp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index_dir", type=Path)
    convert(parser.parse_args().index_dir)
