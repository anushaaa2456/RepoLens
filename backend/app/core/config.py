import os
from pathlib import Path
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ON_VERCEL = bool(os.environ.get("VERCEL"))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "RepoLens — GitHub Repo RAG"
    api_v1_prefix: str = "/api/v1"
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    # Production safety: disabled automatically on Vercel or when ALLOW_LOCAL_PATHS=false
    allow_local_paths: bool = not _ON_VERCEL

    database_url: str = (
        os.environ.get("DATABASE_URL")
        or os.environ.get("POSTGRES_URL")
        or ("sqlite:////tmp/repolens.db" if _ON_VERCEL else "sqlite:///./data/repolens.db")
    )
    chroma_persist_dir: Path = (
        Path("/tmp/repolens_chroma") if _ON_VERCEL else Path("./chroma_db")
    )
    repos_dir: Path = Path("/tmp/repolens_repos") if _ON_VERCEL else Path("./data/repos")

    # Security & robustness caps
    max_file_bytes: int = 300_000
    max_repo_files: int = 1500
    max_repo_total_bytes: int = 25 * 1024 * 1024
    chunk_size: int = 1200
    chunk_overlap: int = 180

    # Optional GitHub REST token (increases API rate limit from 60/hr to 5000/hr)
    github_token: str = ""

    # Free-tier LLM & Tavily configuration
    llm_provider: str = "auto"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    tavily_api_key: str = ""

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value):
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value


settings = Settings()
