"""Serialise updates to a repository, preserving the last successful snapshot."""
import os
from uuid import UUID

from src.database.connection import get_sync_db
from src.database.models import Repository, RepositorySnapshot
from src.rag.indexer import prepare_index
from src.repository.git_provider import GitRepository, RepositoryError
from src.worker.celery_app import celery_app
from src.worker.document_tasks import enqueue_index


@celery_app.task
def import_repository(repository_id: str, job_id: str) -> None:
    key = UUID(repository_id)
    with get_sync_db() as db:
        # The row lock also guards the shared bare repository against redelivery.
        repo = db.get(Repository, key, with_for_update=True)
        if not repo or repo.job_id != UUID(job_id) or repo.status != "IMPORTING":
            return
        try:
            snapshot = GitRepository(key).sync(repo.url, repo.revision)
        except (RepositoryError, OSError, ValueError) as exc:
            repo.error = str(exc) if isinstance(exc, RepositoryError) else "Cannot import repository"
            repo.status = "FAILED"
            return
        if not db.get(RepositorySnapshot, (key, snapshot.sha)):
            db.add(RepositorySnapshot(repository_id=key, commit_sha=snapshot.sha, files=snapshot.files))
        repo.commit_sha = snapshot.sha
        repo.branches = snapshot.branches
        repo.tags = snapshot.tags
        repo.status = "READY"
        repo.error = None

        # 导入仓库后自动创建索引。
        created = False
        if os.getenv("RAG_AUTO_INDEX", "true").strip().lower() in {"true", "1", "yes"}:
            db.flush()
            index, created = prepare_index(db, key, snapshot.sha)
    if created:
        enqueue_index(index.id)
