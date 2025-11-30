"""
Template for fine-tuning sentence embeddings on your own job–resume dataset.
"""
import csv
from pathlib import Path
from typing import List

from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

BASE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DATA_PATH = Path("data/pairs_sample.csv")
OUTPUT_DIR = Path("models/job-match-transformer")
BATCH_SIZE = 16
EPOCHS = 1


def load_input_examples(path: Path) -> List[InputExample]:
    examples: List[InputExample] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            resume = row["resume_text"].strip()
            jd = row["job_description"].strip()
            label = float(row["label"])
            examples.append(InputExample(texts=[resume, jd], label=label))
    return examples


def main() -> None:
    if not DATA_PATH.exists():
        raise SystemExit(f"Dataset not found at {DATA_PATH}.")

    print(f"Loading base model: {BASE_MODEL_NAME}")
    model = SentenceTransformer(BASE_MODEL_NAME)
    examples = load_input_examples(DATA_PATH)
    print(f"Loaded {len(examples)} training pairs.")

    train_dataloader = DataLoader(examples, shuffle=True, batch_size=BATCH_SIZE)
    train_loss = losses.CosineSimilarityLoss(model=model)

    print("Starting fine-tuning...")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=EPOCHS,
        warmup_steps=100,
        show_progress_bar=True,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(OUTPUT_DIR))
    print(f"Fine-tuned model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
