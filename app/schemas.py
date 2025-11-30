from pydantic import BaseModel, Field
from typing import List, Optional


class MatchRequest(BaseModel):
    resume_text: str = Field(..., description="Plain text of the candidate resume")
    job_description: str = Field(..., description="Plain text of the job description")


class MatchResponse(BaseModel):
    score: float
    label: str
    explanation: str
    top_skills: List[str] = []


class IndexResumeRequest(BaseModel):
    id: str
    resume_text: str
    candidate_name: Optional[str] = None
    skills: Optional[list[str]] = None


class SearchCandidatesRequest(BaseModel):
    job_description: str
    top_k: int = 5


class SearchResult(BaseModel):
    id: str
    score: float
    candidate_name: Optional[str] = None
    skills: Optional[list[str]] = None


class SearchResponse(BaseModel):
    results: list[SearchResult]
