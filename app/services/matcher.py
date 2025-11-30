from typing import Any, Dict

import numpy as np

from app.services.embeddings import embed_pair


def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    v1 = np.array(vec1, dtype=float)
    v2 = np.array(vec2, dtype=float)

    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / denom)


def compute_match(resume_text: str, job_description: str) -> Dict[str, Any]:
    """Compute semantic similarity between resume and job description."""
    resume_vec, job_vec = embed_pair(resume_text, job_description)
    similarity = cosine_similarity(resume_vec, job_vec)

    if similarity >= 0.8:
        label = "STRONG_MATCH"
        explanation = (
            "High semantic similarity between resume and job description. "
            "Candidate is likely a strong fit for this position."
        )
    elif similarity >= 0.6:
        label = "MEDIUM_MATCH"
        explanation = (
            "Moderate semantic similarity. Candidate could fit this role "
            "if some requirements are flexible."
        )
    else:
        label = "WEAK_MATCH"
        explanation = (
            "Low semantic similarity. The resume does not closely align "
            "with the job description."
        )

    return {
        "score": round(float(similarity), 4),
        "label": label,
        "explanation": explanation,
        "top_skills": [],
    }
