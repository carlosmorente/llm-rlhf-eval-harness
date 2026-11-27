from pathlib import Path
from src.metrics import compute_inter_annotator_agreement, format_dpo_dataset


def test_cohen_kappa_perfect_agreement():
    labels = [1, 0, 1, 1, 0]
    assert compute_inter_annotator_agreement(labels, labels) == 1.0


def test_format_dpo_dataset(tmp_path: Path):
    samples = [
        {"prompt": "Q1", "chosen": "Good", "rejected": "Bad", "score_margin": 2},
        {"prompt": "Q2", "chosen": "Tie1", "rejected": "Tie2", "score_margin": 0},
    ]
    out_file = tmp_path / "dpo.jsonl"
    count = format_dpo_dataset(samples, out_file)
    assert count == 1
    assert out_file.exists()
