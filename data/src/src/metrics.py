import json
from pathlib import Path
import numpy as np
from sklearn.metrics import cohen_kappa_score


def compute_inter_annotator_agreement(annotator_a: list[int], annotator_b: list[int]) -> float:
    """Computes Cohen's Kappa for pairwise RLHF preference annotations."""
    if len(annotator_a) != len(annotator_b):
        raise ValueError("Annotator label lists must have equal length.")
    return float(cohen_kappa_score(annotator_a, annotator_b))


def format_dpo_dataset(raw_pairs: list[dict], output_path: Path) -> int:
    """Filters low-margin pairs and exports clean DPO JSONL records."""
    exported = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for item in raw_pairs:
            if item.get("score_margin", 0) < 1:
                continue
            record = {
                "prompt": item["prompt"].strip(),
                "chosen": item["chosen"].strip(),
                "rejected": item["rejected"].strip(),
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            exported += 1
    return exported


if __name__ == "__main__":
    ann_1 = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1]
    ann_2 = [1, 0, 1, 0, 0, 1, 0, 0, 1, 1]
    kappa = compute_inter_annotator_agreement(ann_1, ann_2)
    print(f"Inter-Annotator Cohen's Kappa: {np.round(kappa, 4)}")
