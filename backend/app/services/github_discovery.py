from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from app.core.config import settings

GITHUB_URL_RE = re.compile(r"^https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$")

IGNORED_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    "dist",
    "build",
    "target",
    "out",
    "coverage",
    "chroma_db",
    ".idea",
    ".vscode",
}

IGNORED_FILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "uv.lock",
    "poetry.lock",
    "cargo.lock",
    "composer.lock",
}

BINARY_OR_ARCHIVE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".svg", ".pdf",
    ".zip", ".tar", ".gz", ".bz2", ".7z", ".rar", ".whl", ".exe",
    ".dll", ".so", ".dylib", ".bin", ".onnx", ".pt", ".safetensors",
    ".woff", ".woff2", ".ttf", ".eot", ".mp3", ".mp4", ".db", ".sqlite",
}

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".sql": "sql",
    ".md": "markdown",
    ".mdx": "markdown",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".sh": "shell",
    ".txt": "text",
}

IMPORTANT_FILENAMES: dict[str, str] = {
    "dockerfile": "dockerfile",
    "makefile": "makefile",
    ".env.example": "env",
    "pyproject.toml": "toml",
    "package.json": "json",
    "requirements.txt": "text",
}


@dataclass(frozen=True)
class GitHubRepoMetadata:
    owner: str
    repo_name: str
    canonical_url: str
    default_branch: str
    commit_sha: str
    description: str
    stars: int
    forks: int
    license_name: str
    updated_at: str
    languages: dict[str, int]
    tree_paths: list[str]


@dataclass(frozen=True)
class EligibleFile:
    rel_path: str
    abs_path: Path
    language: str
    file_category: str
    content: str
    content_hash: str
    line_count: int


def parse_github_url(url: str) -> tuple[str, str, str]:
    """Validate public GitHub repository URL and return (owner, repo, canonical_https_url)."""
    cleaned = url.strip().rstrip("/")
    match = GITHUB_URL_RE.match(cleaned)
    if not match:
        parsed = urlparse(cleaned)
        raise ValueError(
            f"Invalid GitHub URL '{url}'. Expected https://github.com/owner/repo"
            + (f" (got host '{parsed.netloc}')" if parsed.netloc else "")
        )
    owner, repo = match.group(1), match.group(2)
    return owner, repo, f"https://github.com/{owner}/{repo}"


def _github_get_json(url: str, retries: int = 2) -> dict[str, Any] | None:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "RepoLens-RAG/1.0",
    }
    if settings.github_token.strip():
        headers["Authorization"] = f"Bearer {settings.github_token.strip()}"

    for attempt in range(retries + 1):
        try:
            resp = httpx.get(url, headers=headers, timeout=12.0, follow_redirects=True)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (403, 429):
                remaining = resp.headers.get("X-RateLimit-Remaining")
                if remaining == "0":
                    return None
            if resp.status_code == 404:
                raise ValueError(f"GitHub repository or resource not found (404): {url}")
        except httpx.HTTPError:
            pass
        if attempt < retries:
            time.sleep(0.6 * (attempt + 1))
    return None


def fetch_github_metadata(repo_url: str, branch_override: str | None = None) -> GitHubRepoMetadata:
    """Fetch repository metadata, commit SHA, languages, and recursive tree via GitHub REST/Trees API."""
    owner, repo, canonical_url = parse_github_url(repo_url)
    api_base = f"https://api.github.com/repos/{owner}/{repo}"

    repo_json = _github_get_json(api_base)
    if repo_json is not None and repo_json.get("private"):
        raise ValueError("Only public GitHub repositories are supported.")

    default_branch = (
        branch_override.strip()
        if branch_override and branch_override.strip()
        else str((repo_json or {}).get("default_branch") or "main")
    )
    description = str((repo_json or {}).get("description") or "")
    stars = int((repo_json or {}).get("stargazers_count") or 0)
    forks = int((repo_json or {}).get("forks_count") or 0)
    lic = (repo_json or {}).get("license") or {}
    license_name = str(lic.get("spdx_id") or lic.get("name") or "Unknown")
    updated_at = str((repo_json or {}).get("updated_at") or "")

    commit_json = _github_get_json(f"{api_base}/commits/{default_branch}")
    commit_sha = str((commit_json or {}).get("sha") or "")

    lang_json = _github_get_json(f"{api_base}/languages") or {}
    languages = {str(k).lower(): int(v) for k, v in lang_json.items() if isinstance(v, int)}

    tree_paths: list[str] = []
    if commit_sha:
        tree_json = _github_get_json(f"{api_base}/git/trees/{commit_sha}?recursive=1")
        if tree_json and isinstance(tree_json.get("tree"), list):
            tree_paths = [
                str(item["path"])
                for item in tree_json["tree"]
                if item.get("type") == "blob" and item.get("path")
            ]

    return GitHubRepoMetadata(
        owner=owner,
        repo_name=f"{owner}/{repo}",
        canonical_url=canonical_url,
        default_branch=default_branch,
        commit_sha=commit_sha,
        description=description,
        stars=stars,
        forks=forks,
        license_name=license_name,
        updated_at=updated_at,
        languages=languages,
        tree_paths=tree_paths,
    )


def download_github_repo_via_api(
    *,
    meta: GitHubRepoMetadata,
    target_dir: Path,
) -> str:
    """
    Serverless-safe fallback when `git` CLI is unavailable (e.g. Vercel Functions):
    downloads eligible files from the Git Trees API via raw.githubusercontent.com.
    """
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    ref = meta.commit_sha or meta.default_branch
    paths = meta.tree_paths
    if not paths:
        # Fetch tree explicitly if metadata call didn't populate it
        tree_json = _github_get_json(
            f"https://api.github.com/repos/{meta.repo_name}/git/trees/{ref}?recursive=1"
        )
        if tree_json and isinstance(tree_json.get("tree"), list):
            paths = [
                str(item["path"])
                for item in tree_json["tree"]
                if item.get("type") == "blob" and item.get("path")
            ]

    if not paths:
        raise RuntimeError(
            f"Could not list files for '{meta.repo_name}' via GitHub API (rate limit or empty repo)."
        )

    eligible_paths: list[str] = []
    for rel in paths:
        p = Path(rel)
        if any(part in IGNORED_DIRS for part in p.parts):
            continue
        if p.name.lower() in IGNORED_FILES:
            continue
        if _detect_language(p) is None:
            continue
        eligible_paths.append(rel)
        if len(eligible_paths) >= settings.max_repo_files:
            break

    if not eligible_paths:
        raise ValueError(f"No supported source or documentation files found in '{meta.repo_name}'.")

    headers = {"User-Agent": "RepoLens-RAG/1.0"}
    if settings.github_token.strip():
        headers["Authorization"] = f"Bearer {settings.github_token.strip()}"

    downloaded = 0
    with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as client:
        for rel in eligible_paths:
            raw_url = f"https://raw.githubusercontent.com/{meta.repo_name}/{ref}/{rel}"
            try:
                resp = client.get(raw_url)
                if resp.status_code != 200:
                    continue
                if len(resp.content) > settings.max_file_bytes:
                    continue
                dest = target_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(resp.content)
                downloaded += 1
            except httpx.HTTPError:
                continue

    if downloaded == 0:
        raise RuntimeError(f"Failed to download files from '{meta.repo_name}' via GitHub raw API.")
    return ref


def clone_or_update_github_repo(
    *,
    canonical_url: str,
    target_dir: Path,
    branch: str,
    meta: GitHubRepoMetadata | None = None,
) -> str:
    """Shallow-clone a public GitHub repository, falling back to GitHub raw API if git is absent."""
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    try:
        cmd = ["git", "clone", "--depth", "1", "--branch", branch, f"{canonical_url}.git", str(target_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode != 0:
            fallback_cmd = ["git", "clone", "--depth", "1", f"{canonical_url}.git", str(target_dir)]
            proc = subprocess.run(fallback_cmd, capture_output=True, text=True, timeout=120, check=False)
            if proc.returncode == 0:
                return detect_git_commit_sha(target_dir)
            if meta is not None:
                return download_github_repo_via_api(meta=meta, target_dir=target_dir)
            err = (proc.stderr or proc.stdout or "git clone failed").strip()
            raise RuntimeError(f"Failed to clone '{canonical_url}': {err}")
        return detect_git_commit_sha(target_dir)
    except FileNotFoundError:
        if meta is not None:
            return download_github_repo_via_api(meta=meta, target_dir=target_dir)
        raise RuntimeError("`git` binary not found and no GitHub API metadata available.")


def detect_git_commit_sha(repo_dir: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        sha = res.stdout.strip()
        return sha if len(sha) >= 7 else "local"
    except Exception:
        return "local"


def detect_git_branch(repo_dir: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        b = res.stdout.strip()
        return b if b and b != "HEAD" else "main"
    except Exception:
        return "main"


def classify_file(rel_path: str) -> str:
    """Classify a repository file into one of 8 architectural categories."""
    lower = rel_path.lower()
    name = Path(lower).name

    if (
        name.startswith("test_")
        or name.endswith(("_test.py", ".test.ts", ".test.tsx", ".test.js", ".spec.ts", ".spec.js"))
        or any(seg in lower.split("/") for seg in ("tests", "test", "__tests__", "spec"))
    ):
        return "testing"

    if name in {"readme.md", "readme.rst", "changelog.md", "contributing.md"} or lower.endswith((".md", ".mdx")) or "/docs/" in f"/{lower}":
        return "documentation"

    if (
        name in {"dockerfile", "docker-compose.yml", "docker-compose.yaml", "makefile"}
        or lower.startswith(".github/")
        or any(seg in lower.split("/") for seg in ("infra", "terraform", "k8s", "helm", "deploy", "docker"))
    ):
        return "infrastructure"

    if (
        name in {"pyproject.toml", "package.json", "requirements.txt", ".env.example", "tsconfig.json", "vite.config.ts", "alembic.ini"}
        or lower.endswith((".toml", ".yaml", ".yml", ".ini", ".env.example"))
        or "config" in lower
        or "settings" in lower
    ):
        return "configuration"

    if name in {"main.py", "app.py", "server.py", "index.ts", "index.tsx", "index.js", "manage.py", "cli.py"}:
        return "entry_point"

    if any(seg in lower.split("/") for seg in ("api", "routes", "routers", "controllers", "endpoints", "middleware")):
        return "api_layer"

    if any(seg in lower.split("/") for seg in ("db", "models", "repositories", "schemas", "migrations", "alembic", "dal")) or lower.endswith(".sql"):
        return "data_layer"

    return "business_logic"


def _detect_language(path: Path) -> str | None:
    lower_name = path.name.lower()
    if lower_name in IMPORTANT_FILENAMES:
        return IMPORTANT_FILENAMES[lower_name]
    if lower_name.endswith(".min.js") or lower_name.endswith(".min.css"):
        return None
    if path.suffix.lower() in BINARY_OR_ARCHIVE_EXTENSIONS:
        return None
    return SUPPORTED_EXTENSIONS.get(path.suffix.lower())


def collect_eligible_files(root_dir: Path) -> tuple[list[EligibleFile], dict[str, int]]:
    """
    Walk repository directory enforcing inclusion/exclusion rules, binary detection,
    file size limits, and total repository caps.
    """
    if not root_dir.exists() or not root_dir.is_dir():
        raise ValueError(f"Repository path does not exist or is not a directory: {root_dir}")

    eligible: list[EligibleFile] = []
    excluded_counts = {
        "ignored_or_unsupported": 0,
        "binary_or_minified": 0,
        "oversized_skipped": 0,
    }
    total_bytes = 0

    for path in sorted(root_dir.rglob("*")):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue
        lower_name = path.name.lower()
        if lower_name in IGNORED_FILES:
            excluded_counts["ignored_or_unsupported"] += 1
            continue
        if lower_name.endswith((".min.js", ".min.css")) or path.suffix.lower() in BINARY_OR_ARCHIVE_EXTENSIONS:
            excluded_counts["binary_or_minified"] += 1
            continue

        language = _detect_language(path)
        if language is None:
            excluded_counts["ignored_or_unsupported"] += 1
            continue

        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size == 0:
            continue
        if size > settings.max_file_bytes:
            excluded_counts["oversized_skipped"] += 1
            continue
        if total_bytes + size > settings.max_repo_total_bytes or len(eligible) >= settings.max_repo_files:
            excluded_counts["oversized_skipped"] += 1
            continue

        try:
            raw_bytes = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw_bytes[:2048]:
            excluded_counts["binary_or_minified"] += 1
            continue

        text = raw_bytes.decode("utf-8", errors="ignore")
        if not text.strip():
            continue

        total_bytes += size
        rel_path = path.relative_to(root_dir).as_posix()
        content_hash = hashlib.sha256(f"{rel_path}\n{text}".encode("utf-8")).hexdigest()
        eligible.append(
            EligibleFile(
                rel_path=rel_path,
                abs_path=path,
                language=language,
                file_category=classify_file(rel_path),
                content=text,
                content_hash=content_hash,
                line_count=text.count("\n") + 1,
            )
        )

    if not eligible:
        raise ValueError(f"No supported source code or documentation files found under '{root_dir}'.")

    return eligible, excluded_counts
