"""Resolve complete model bundles through a separate Hugging Face cache."""

# Standard library imports
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

# Local demo root path
from config import ROOT


# Check whether models are resolved from local files.
def local_mode():
    return os.getenv("OCR_MODEL_SOURCE", "hub").lower() == "local"


# Validate and return a model source configuration.
def source_config(key, required):
    # Require hub mode for remote source configuration.
    if os.getenv("OCR_MODEL_SOURCE", "hub").lower() != "hub":
        raise ValueError("Set OCR_MODEL_SOURCE to hub or local.")
    source = json.loads((ROOT / "model_sources.json").read_text(encoding="utf-8"))[key]
    # Collect unfilled required configuration fields.
    mapping = source.get("files", {})
    missing = [field for field in ("repo_id", "revision") if source.get(field) in (None, "", "TO_BE_FILLED")]
    missing += [f"files.{name}" for name in required if mapping.get(name) in (None, "", "TO_BE_FILLED")]
    archive = source.get("archive")
    if archive == "TO_BE_FILLED":
        missing.append("archive")
    if missing:
        raise ValueError(f"Fill in model_sources.json → {key}: {', '.join(missing)}")
    # Ensure the Hugging Face client is installed.
    if find_spec("huggingface_hub") is None:
        raise RuntimeError("Install huggingface_hub in the Streamlit environment.")
    # Reject unsafe remote artifact paths.
    for name in [*(mapping[k] for k in required), *([archive] if archive else [])]:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or any(c in name for c in "\\:*?[]"):
            raise ValueError(f"Invalid artifact path in model_sources.json → {key}: {name}")
    return source


# Report whether a model source is usable.
def source_status(key, local_dir, required):
    # Check required files for local mode.
    if local_mode():
        missing = [name for name in required if not (local_dir / name).is_file()]
        return (False, f"Missing local {key} files: {', '.join(missing)}") if missing else (True, "Available · local")
    # Validate remote configuration and report hub availability.
    try:
        source_config(key, required)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        return False, str(error)
    return True, "Available · Hub download on first load"


# Resolve and validate the Hugging Face cache root.
def cache_root():
    path = Path(os.getenv("OCR_MODEL_CACHE") or Path.home() / ".cache" / "khmer-ocr-demo").expanduser().resolve()
    # Keep the cache outside the demo directory.
    if path == ROOT or ROOT in path.parents:
        raise ValueError("OCR_MODEL_CACHE must be outside OCR_Demo.")
    return path


# Resolve a model bundle from local files or the Hugging Face cache.
def resolve_model(key, local_dir, required):
    # Use local files directly when configured.
    if local_mode():
        ready, message = source_status(key, local_dir, required)
        if not ready:
            raise FileNotFoundError(message)
        return local_dir

    # Prepare pinned download options and cache paths.
    source = source_config(key, required)
    from filelock import FileLock
    from huggingface_hub import snapshot_download

    mapping = {name: source["files"][name] for name in required}
    archive = source.get("archive")
    root = cache_root()
    remote_files = [archive] if archive else list(mapping.values())
    options = dict(repo_id=source["repo_id"], revision=source["revision"],
                   allow_patterns=remote_files, cache_dir=root / "hub")
    offline = os.getenv("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}
    # Reuse a complete cached snapshot when online.
    snapshot = None
    if not offline and re.fullmatch(r"[0-9a-f]{40}", source["revision"]):
        try:
            cached = Path(snapshot_download(**options, local_files_only=True))
        except Exception:
            pass
        else:
            if all((cached / name).is_file() for name in remote_files):
                snapshot = cached
    # Download the snapshot, falling back to offline cache.
    try:
        if snapshot is None:
            snapshot = Path(snapshot_download(**options, local_files_only=offline))
    except Exception as error:
        if offline:
            raise RuntimeError(f"{key}: no usable offline cache for {source['repo_id']} at {source['revision']}.") from error
        try:
            snapshot = Path(snapshot_download(**options, local_files_only=True))
        except Exception:
            raise RuntimeError(f"{key}: could not download {source['repo_id']} at {source['revision']}: {error}") from error
    # Verify every required remote file exists.
    missing = [name for name in remote_files if not (snapshot / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{key}: missing from {source['repo_id']} at {snapshot.name}: {', '.join(missing)}")
    # Return direct snapshot paths when no bundle mapping is needed.
    if not archive and all(name == remote for name, remote in mapping.items()):
        return snapshot

    # Materialize an immutable bundle under a content-addressed cache key.
    identity = sha256(json.dumps([source["repo_id"], snapshot.name, archive, mapping], sort_keys=True).encode()).hexdigest()
    bundles = root / "bundles" / key
    bundles.mkdir(parents=True, exist_ok=True)
    target = bundles / identity
    # Build the bundle once while holding a file lock.
    with FileLock(str(target) + ".lock"):
        if not target.exists():
            with TemporaryDirectory(dir=bundles) as temporary:
                staged = Path(temporary) / "bundle"
                staged.mkdir()
                # Extract mapped files from the archive when present.
                if archive:
                    with ZipFile(snapshot / archive) as bundle:
                        for name, remote in mapping.items():
                            if bundle.namelist().count(remote) != 1:
                                raise FileNotFoundError(f"{key}: missing or ambiguous {remote} in {archive}")
                            with bundle.open(remote) as src, (staged / name).open("wb") as dst:
                                shutil.copyfileobj(src, dst)
                # Otherwise link or copy individual snapshot files.
                else:
                    for name, remote in mapping.items():
                        origin = (snapshot / remote).resolve()
                        dest = staged / name
                        try:
                            os.link(origin, dest)
                        except OSError:
                            shutil.copyfile(origin, dest)
                staged.rename(target)
    # Confirm the materialized bundle is complete.
    if any(not (target / name).is_file() for name in required):
        raise FileNotFoundError(f"{key}: incomplete materialized cache at {target}")
    return target
