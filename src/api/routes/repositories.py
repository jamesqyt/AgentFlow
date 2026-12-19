"""Asynchronous public GitHub repository imports."""
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, field_validator
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import OperationalError

from src.database.connection import get_sync_db
from src.database.models import Repository, RepositorySnapshot
from src.repository.git_provider import canonical_url, validate_revision
from src.worker.repository_tasks import import_repository

router = APIRouter(prefix="/api/v1/repositories", tags=["repositories"])


class Revision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: str | None = None
    _validate = field_validator("revision")(validate_revision)


class ImportRequest(Revision):
    url: str
    _canonical = field_validator("url")(canonical_url)


class RepositoryInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    url: str
    revision: str | None
    commit_sha: str | None
    status: str
    error: str | None
    updated_at: datetime


class SnapshotInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    commit_sha: str
    files: int
    created_at: datetime


def lookup(db, key, *, lock=False):
    try:
        repo = db.get(Repository, key, with_for_update={"nowait": True} if lock else None)
    except OperationalError as exc:
        if getattr(exc.orig, "pgcode", None) == "55P03":
            raise HTTPException(409, "Import already in progress") from None
        raise
    if repo is None:
        raise HTTPException(404, "Repository not found")
    return repo


def schedule(key: UUID, request: Revision | None, url: str | None = None):
    job = uuid4()
    with get_sync_db() as db:
        if url:
            existing = db.scalar(select(Repository.id).where(Repository.url == url))
            if existing is None:
                db.execute(insert(Repository).values(id=key, url=url, status="NEW", job_id=job)
                           .on_conflict_do_nothing(index_elements=["url"]))
                existing = db.scalar(select(Repository.id).where(Repository.url == url))
            key = existing
        repo = lookup(db, key, lock=True)
        if (repo.status == "IMPORTING" and
                datetime.now(timezone.utc) - repo.updated_at < timedelta(minutes=5)):
            raise HTTPException(409, "Import already in progress")
        if request is not None:
            repo.revision = request.revision
        repo.status, repo.job_id, repo.error = "IMPORTING", job, None
        db.flush()
        info = RepositoryInfo.model_validate(repo)

    # Publish only after the worker can see the committed row.
    try:
        import_repository.apply_async(args=[str(key), str(job)], retry=False)
    except Exception:
        with get_sync_db() as db:
            repo = lookup(db, key, lock=True)
            if repo.job_id == job and repo.status == "IMPORTING":
                repo.status, repo.error = "FAILED", "Queue unavailable"
        raise HTTPException(503, "Import could not be queued") from None
    return info


@router.post("", status_code=202)
def create_repository(request: ImportRequest) -> RepositoryInfo:
    """Import a public GitHub URL. Omit revision to follow its default branch."""
    return schedule(uuid4(), request, request.url)


@router.post("/{repository_id}/sync", status_code=202)
def sync_repository(repository_id: UUID, request: Revision | None = None) -> RepositoryInfo:
    """No body repeats the previous selection. An empty object follows the default branch."""
    return schedule(repository_id, request)


@router.get("")
def list_repositories(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)) -> list[RepositoryInfo]:
    with get_sync_db() as db:
        return list(db.scalars(select(Repository).order_by(Repository.updated_at.desc(), Repository.id)
                               .offset(offset).limit(limit)))


@router.get("/{repository_id}")
def get_repository(repository_id: UUID) -> RepositoryInfo:
    with get_sync_db() as db:
        return lookup(db, repository_id)


@router.get("/{repository_id}/branches")
def list_branches(repository_id: UUID) -> dict[str, list[str]]:
    with get_sync_db() as db:
        repo = lookup(db, repository_id)
        return {"branches": repo.branches, "tags": repo.tags}


@router.get("/{repository_id}/revisions")
def list_revisions(repository_id: UUID) -> list[SnapshotInfo]:
    with get_sync_db() as db:
        lookup(db, repository_id)
        return list(db.scalars(select(RepositorySnapshot).where(RepositorySnapshot.repository_id == repository_id)
                               .order_by(RepositorySnapshot.created_at.desc())))
