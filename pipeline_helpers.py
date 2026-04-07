import gc
import hashlib
import json
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import database_creation
import vectorisation


# ---------- Dataclasses ----------
@dataclass(frozen=True)
class ModulePaths:
    module_root: Path
    resources: Path
    database: Path
    prompts: Path
    chroma: Path
    manifest: Path


@dataclass(frozen=True)
class FileChangeSet:
    files_to_save: List[object]
    unchanged_files: List[str]
    skipped_unsupported: List[str]


@dataclass(frozen=True)
class PipelineRunRequest:
    module_name: str
    replace_existing: bool = False
    run_processing: bool = True
    run_vectorisation: bool = True
    processing_mode: str = "incremental"


# ---------- Helpers ----------
def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = re.sub(r"-+", "-", value).strip("-")
    return value or "module"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def ensure_module_dirs(module_name: str, workspace_root: Path) -> dict:
    module_slug = slugify(module_name)
    module_root = workspace_root / module_slug
    paths = {
        "module_root": module_root,
        "resources": module_root / "resources",
        "database": module_root / "saved_data" / "database",
        "prompts": module_root / "prompts" / "module",
        "chroma": module_root / "chroma_db",
        "manifest": module_root / "manifest.json",
    }
    for key, path in paths.items():
        if key != "manifest":
            path.mkdir(parents=True, exist_ok=True)
    return paths


def clear_directory(path: Path) -> None:
    if not path.exists():
        return
    for item in path.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink(missing_ok=True)


def list_files(path: Path) -> List[str]:
    if not path.exists():
        return []
    return sorted(p.name for p in path.iterdir() if p.is_file())


def count_files(path: Path, suffix: str | None = None) -> int:
    if not path.exists():
        return 0
    if suffix is None:
        return sum(1 for p in path.iterdir() if p.is_file())
    return sum(1 for p in path.iterdir() if p.is_file() and p.name.endswith(suffix))


def compute_file_hash(file_path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def compute_uploaded_file_hash(uploaded_file) -> str:
    sha256 = hashlib.sha256()
    sha256.update(uploaded_file.getbuffer())
    return sha256.hexdigest()


def get_current_resource_hashes(resources_dir: Path) -> Dict[str, str]:
    hashes = {}
    if not resources_dir.exists():
        return hashes

    for path in resources_dir.iterdir():
        if path.is_file():
            hashes[path.name] = compute_file_hash(path)

    return hashes


def get_saved_module_name(workspace_root: Path) -> str | None:
    """
    Recover the module name from an existing workspace if available.
    Priority:
    1. manifest.json
    2. prompts/module/module_name.txt
    """
    if not workspace_root.exists():
        return None

    workspace_dirs = [p for p in workspace_root.iterdir() if p.is_dir()]
    if not workspace_dirs:
        return None

    workspace_dirs = sorted(workspace_dirs, key=lambda p: p.stat().st_mtime, reverse=True)

    for workspace in workspace_dirs:
        manifest_path = workspace / "manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                saved_name = manifest.get("module_name", "").strip()
                if saved_name:
                    return saved_name
            except Exception:
                pass

        module_name_txt = workspace / "prompts" / "module" / "module_name.txt"
        if module_name_txt.exists():
            saved_name = module_name_txt.read_text(encoding="utf-8").strip()
            if saved_name:
                return saved_name

    return None


def sanitise_module_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r"\s+", " ", name)
    return name


def split_uploaded_files_by_change(uploaded_files, existing_hashes: Dict[str, str], allowed_extensions: set[str]):
    files_to_save = []
    unchanged_files = []
    skipped_unsupported = []

    for uploaded in uploaded_files or []:
        suffix = uploaded.name.rsplit(".", 1)[-1].lower() if "." in uploaded.name else ""
        if suffix not in allowed_extensions:
            skipped_unsupported.append(uploaded.name)
            continue

        uploaded_hash = compute_uploaded_file_hash(uploaded)
        existing_hash = existing_hashes.get(uploaded.name)

        if existing_hash == uploaded_hash:
            unchanged_files.append(uploaded.name)
        else:
            files_to_save.append(uploaded)

    return files_to_save, unchanged_files, skipped_unsupported


def save_uploaded_files(
    uploaded_files,
    resources_dir: Path,
    replace_existing: bool,
    allowed_extensions: set[str],
) -> Tuple[int, List[str], List[str]]:
    if replace_existing:
        clear_directory(resources_dir)

    saved = 0
    skipped = []
    saved_names = []

    for uploaded in uploaded_files or []:
        suffix = uploaded.name.rsplit(".", 1)[-1].lower() if "." in uploaded.name else ""
        if suffix not in allowed_extensions:
            skipped.append(uploaded.name)
            continue

        destination = resources_dir / uploaded.name
        with open(destination, "wb") as f:
            f.write(uploaded.getbuffer())
        saved += 1
        saved_names.append(uploaded.name)

    return saved, skipped, saved_names


def remove_selected_files(resources_dir: Path, files_to_remove: List[str]) -> List[str]:
    removed = []
    for file_name in files_to_remove:
        target = resources_dir / file_name
        if target.exists() and target.is_file():
            target.unlink()
            removed.append(file_name)
    return removed


def load_processed_documents(folder: Path):
    docs = []
    for fn in sorted(os.listdir(folder)):
        if fn.lower().endswith(".txt"):
            docs.extend(vectorisation.extract_metadata_and_text(str(folder / fn)))
    return docs


def remove_tree_safely(path: Path) -> None:
    if not path.exists():
        return

    def onerror(func, target, exc_info):
        try:
            os.chmod(target, 0o700)
            func(target)
        except Exception:
            pass

    shutil.rmtree(path, onerror=onerror)


def build_vector_db(processed_dir: Path, chroma_dir: Path) -> int:
    docs = load_processed_documents(processed_dir)
    if not docs:
        raise ValueError("No processed documents were found. Check the material preparation step.")

    chunks = vectorisation.chunk_documents(docs)

    parent_dir = chroma_dir.parent
    parent_dir.mkdir(parents=True, exist_ok=True)

    temp_dir = parent_dir / f"{chroma_dir.name}_tmp_{uuid.uuid4().hex}"
    old_dir = parent_dir / f"{chroma_dir.name}_old_{uuid.uuid4().hex}"

    if temp_dir.exists():
        remove_tree_safely(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    vectorisation.build_chroma_vectorstore(chunks, str(temp_dir))

    gc.collect()
    time.sleep(0.5)

    if chroma_dir.exists():
        if old_dir.exists():
            remove_tree_safely(old_dir)
        chroma_dir.rename(old_dir)

    temp_dir.rename(chroma_dir)

    if old_dir.exists():
        time.sleep(0.5)
        remove_tree_safely(old_dir)

    return len(chunks)


def process_all_resources(paths: dict) -> None:
    clear_directory(paths["database"])
    database_creation.process_files(str(paths["resources"]), str(paths["database"]))


def update_processed_database_incrementally(paths: dict, added_files: List[str], removed_files: List[str]) -> None:
    if removed_files:
        database_creation.remove_processed_files_for_sources(
            removed_files,
            str(paths["database"])
        )

    if added_files:
        database_creation.process_selected_files(
            str(paths["resources"]),
            str(paths["database"]),
            added_files
        )


# ---------- class-based layer ----------
class ModuleWorkspaceManager:
    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root

    def ensure_module_dirs(self, module_name: str) -> ModulePaths:
        paths = ensure_module_dirs(module_name, self.workspace_root)
        return ModulePaths(
            module_root=paths["module_root"],
            resources=paths["resources"],
            database=paths["database"],
            prompts=paths["prompts"],
            chroma=paths["chroma"],
            manifest=paths["manifest"],
        )

    def get_saved_module_name(self) -> Optional[str]:
        return get_saved_module_name(self.workspace_root)

    def list_resources(self, paths: ModulePaths) -> List[str]:
        return list_files(paths.resources)

    def count_resources(self, paths: ModulePaths, suffix: str | None = None) -> int:
        return count_files(paths.resources, suffix=suffix)

    def get_current_resource_hashes(self, resources_dir: Path) -> Dict[str, str]:
        return get_current_resource_hashes(resources_dir)


class ResourceChangeDetector:
    def __init__(self, allowed_extensions: set[str]) -> None:
        self.allowed_extensions = allowed_extensions

    def split_uploaded_files_by_change(self, uploaded_files, existing_hashes: Dict[str, str]) -> FileChangeSet:
        files_to_save, unchanged_files, skipped_unsupported = split_uploaded_files_by_change(
            uploaded_files,
            existing_hashes,
            self.allowed_extensions,
        )
        return FileChangeSet(
            files_to_save=files_to_save,
            unchanged_files=unchanged_files,
            skipped_unsupported=skipped_unsupported,
        )


class ResourceRepository:
    def __init__(self, allowed_extensions: set[str]) -> None:
        self.allowed_extensions = allowed_extensions

    def save_uploaded_files(
        self,
        uploaded_files,
        resources_dir: Path,
        replace_existing: bool = False,
    ) -> Tuple[int, List[str], List[str]]:
        return save_uploaded_files(
            uploaded_files,
            resources_dir,
            replace_existing,
            self.allowed_extensions,
        )

    def remove_selected_files(self, resources_dir: Path, files_to_remove: List[str]) -> List[str]:
        return remove_selected_files(resources_dir, files_to_remove)

    def clear_directory(self, path: Path) -> None:
        clear_directory(path)


class ProcessingService:
    def process_all_resources(self, paths: ModulePaths | dict) -> None:
        process_all_resources(_coerce_paths_to_dict(paths))

    def update_processed_database_incrementally(
        self,
        paths: ModulePaths | dict,
        added_files: List[str],
        removed_files: List[str],
    ) -> None:
        update_processed_database_incrementally(
            _coerce_paths_to_dict(paths),
            added_files,
            removed_files,
        )


class VectorStoreBuilder:
    def load_processed_documents(self, folder: Path):
        return load_processed_documents(folder)

    def build_vector_db(self, processed_dir: Path, chroma_dir: Path) -> int:
        return build_vector_db(processed_dir, chroma_dir)


class PipelineCoordinator:
    """
    Transitional coordinator:
    wraps the existing functional pipeline so lecturer_interface.py
    can be migrated gradually.
    """
    def __init__(
        self,
        workspace_root: Path,
        allowed_extensions: Optional[set[str]] = None,
    ) -> None:
        self.workspace_manager = ModuleWorkspaceManager(workspace_root)
        self.allowed_extensions = allowed_extensions or {"pdf", "docx", "pptx", "txt", "py", "ipynb"}
        self.change_detector = ResourceChangeDetector(self.allowed_extensions)
        self.resource_repo = ResourceRepository(self.allowed_extensions)
        self.processing_service = ProcessingService()
        self.vector_builder = VectorStoreBuilder()

    def build_module(self, request: PipelineRunRequest) -> Dict[str, object]:
        paths = self.workspace_manager.ensure_module_dirs(request.module_name)

        if request.run_processing:
            self.processing_service.process_all_resources(paths)

        chunk_count = None
        if request.run_vectorisation:
            chunk_count = self.vector_builder.build_vector_db(paths.database, paths.chroma)

        return {
            "module_name": request.module_name,
            "module_slug": slugify(request.module_name),
            "paths": paths,
            "status": "success",
            "processed_files": list_files(paths.database),
            "resource_files": list_files(paths.resources),
            "chunk_count": chunk_count,
        }


def _coerce_paths_to_dict(paths: ModulePaths | dict) -> dict:
    if isinstance(paths, dict):
        return paths
    return {
        "module_root": paths.module_root,
        "resources": paths.resources,
        "database": paths.database,
        "prompts": paths.prompts,
        "chroma": paths.chroma,
        "manifest": paths.manifest,
    }