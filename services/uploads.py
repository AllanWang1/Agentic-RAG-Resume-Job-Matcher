"""Stage inputs until the local Inngest workflow finishes."""
import os
from pathlib import Path
from uuid import UUID, uuid4


def upload_path(upload_id):
    root = Path(os.getenv("RAG_DATA_DIR", ".rag")) / "uploads"
    return root / str(UUID(upload_id))


def stage(content):
    upload_id = str(uuid4())
    path = upload_path(upload_id)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("xb") as file:
        file.write(content)
    return upload_id


def remove(upload_id):
    upload_path(upload_id).unlink(missing_ok=True)
