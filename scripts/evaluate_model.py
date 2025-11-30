"""
Evaluate the job–resume matching model on a labeled dataset.
"""
import csv
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.metrics import classification_report, f1_score

from app.services.embeddings import embed_pair
from app.services.matcher import cosine_similarity

DATA_PATH = Path("data/pairs_sample.csv")


def load_pairs(path: Path) -> List[Tuple[str, str, int]]:
    pairs: List[Tuple[str, str, int]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            resume = row["resume_text"].strip()
            jd = row["job_description"].strip()
            label = int(row["label"])
            pairs.append((resume, jd, label))
    return pairs


def main(threshold: float = 0.7) -> None:
    if not DATA_PATH.exists():
        raise SystemExit(f"Dataset not found at {DATA_PATH}.")

    pairs = load_pairs(DATA_PATH)
    y_true: List[int] = []
    y_score: List[float] = []

    print(f"Loaded {len(pairs)} labeled pairs from {DATA_PATH}")

    for resume_text, job_description, label in pairs:
        resume_vec, jd_vec = embed_pair(resume_text, job_description)
        sim = cosine_similarity(resume_vec, jd_vec)
        y_true.append(label)
        y_score.append(sim)

    y_true_arr = np.array(y_true)
    y_score_arr = np.array(y_score)
    y_pred = (y_score_arr >= threshold).astype(int)

    print("\n== Evaluation with threshold =", threshold, "==")
    print(classification_report(y_true_arr, y_pred, digits=3))
    f1 = f1_score(y_true_arr, y_pred)
    print(f"F1-score: {f1:.4f}")


if __name__ == "__main__":
    main()
