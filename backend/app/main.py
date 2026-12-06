from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.core.config import settings
import app.db.models  # noqa: F401
from app.db.session import Base, engine, ensure_schema_migrations


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    ensure_schema_migrations(engine)
    yield


app = FastAPI(
    title=settings.app_name,
    version="2.0.0",
    description="Industry-Grade GitHub Repository RAG with AST Parsing, Code Graph, BM25+RRF, and Ablation Eval",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "service": "github-repo-rag", "version": "2.0.0"}


app.include_router(api_router, prefix=settings.api_v1_prefix)
