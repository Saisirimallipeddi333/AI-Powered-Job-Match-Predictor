from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.schemas import (
    MatchRequest,
    MatchResponse,
    IndexResumeRequest,
    SearchCandidatesRequest,
    SearchResponse,
    SearchResult,
)
from app.services.matcher import compute_match
from app.services.embeddings import embed_text
from app.services.vector_store import upsert_vector, search_similar


app = FastAPI(
    title="AI Job Match Predictor",
    version="0.1.0",
    description="FastAPI microservice for AI-powered resume–job matching.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/", include_in_schema=False)
async def root() -> FileResponse:
    return FileResponse("app/static/index.html")


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/api/match", response_model=MatchResponse)
async def match_endpoint(payload: MatchRequest) -> MatchResponse:
    result = compute_match(payload.resume_text, payload.job_description)
    return MatchResponse(**result)


@app.post("/api/index/resume")
async def index_resume(payload: IndexResumeRequest):
    vector = embed_text(payload.resume_text)
    metadata = {
        "candidate_name": payload.candidate_name,
        "skills": payload.skills or [],
        "type": "resume",
    }
    upsert_vector(payload.id, vector, metadata, namespace="resumes")
    return {"status": "ok"}


@app.post("/api/search/candidates", response_model=SearchResponse)
async def search_candidates(payload: SearchCandidatesRequest) -> SearchResponse:
    vector = embed_text(payload.job_description)
    matches = search_similar(vector, namespace="resumes", top_k=payload.top_k)

    results: list[SearchResult] = []
    for m in matches:
        meta = m.metadata or {}
        results.append(
            SearchResult(
                id=m.id,
                score=float(m.score),
                candidate_name=meta.get("candidate_name"),
                skills=meta.get("skills"),
            )
        )

    return SearchResponse(results=results)
