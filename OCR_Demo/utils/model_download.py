"""Resolve complete model bundles through a separate Hugging Face cache."""

from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from config import ROOT


def local_mode():
    return os.getenv("OCR_MODEL_SOURCE", "hub").lower() == "local"


def source_config(key, required):
    if os.getenv("OCR_MODEL_SOURCE", "hub").lower() != "hub":
        raise ValueError("Set OCR_MODEL_SOURCE to hub or local.")
    source = json.loads((ROOT / "model_sources.json").read_text(encoding="utf-8"))[key]
    mapping = source.get("files", {})
    missing = [field for field in ("repo_id", "revision") if source.get(field) in (None, "", "TO_BE_FILLED")]
    missing += [f"files.{name}" for name in required if mapping.get(name) in (None, "", "TO_BE_FILLED")]
    archive = source.get("archive")
    if archive == "TO_BE_FILLED":
        missing.append("archive")
    if missing:
        raise ValueError(f"Fill in model_sources.json → {key}: {', '.join(missing)}")
    if find_spec("huggingface_hub") is None:
        raise RuntimeError("Install huggingface_hub in the Streamlit environment.")
    for name in [*(mapping[k] for k in required), *([archive] if archive else [])]:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or any(c in name for c in "\\:*?[]"):
            raise ValueError(f"Invalid artifact path in model_sources.json → {key}: {name}")
    return source


def source_status(key, local_dir, required):
    if local_mode():
        missing = [name for name in required if not (local_dir / name).is_file()]
        return (False, f"Missing local {key} files: {', '.join(missing)}") if missing else (True, "Available · local")
    try:
        source_config(key, required)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        return False, str(error)
    return True, "Available · Hub download on first load"


def cache_root():
    path = Path(os.getenv("OCR_MODEL_CACHE") or Path.home() / ".cache" / "khmer-ocr-demo").expanduser().resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError("OCR_MODEL_CACHE must be outside OCR_Demo.")
    return path


def resolve_model(key, local_dir, required):
    if local_mode():
        ready, message = source_status(key, local_dir, required)
        if not ready:
            raise FileNotFoundError(message)
        return local_dir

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
    snapshot = None
    if not offline and re.fullmatch(r"[0-9a-f]{40}", source["revision"]):
        try:
            cached = Path(snapshot_download(**options, local_files_only=True))
        except Exception:
            pass
        else:
            if all((cached / name).is_file() for name in remote_files):
                snapshot = cached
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
    missing = [name for name in remote_files if not (snapshot / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{key}: missing from {source['repo_id']} at {snapshot.name}: {', '.join(missing)}")
    if not archive and all(name == remote for name, remote in mapping.items()):
        return snapshot

    identity = sha256(json.dumps([source["repo_id"], snapshot.name, archive, mapping], sort_keys=True).encode()).hexdigest()
    bundles = root / "bundles" / key
    bundles.mkdir(parents=True, exist_ok=True)
    target = bundles / identity
    with FileLock(str(target) + ".lock"):
        if not target.exists():
            with TemporaryDirectory(dir=bundles) as temporary:
                staged = Path(temporary) / "bundle"
                staged.mkdir()
                if archive:
                    with ZipFile(snapshot / archive) as bundle:
                        for name, remote in mapping.items():
                            if bundle.namelist().count(remote) != 1:
                                raise FileNotFoundError(f"{key}: missing or ambiguous {remote} in {archive}")
                            with bundle.open(remote) as src, (staged / name).open("wb") as dst:
                                shutil.copyfileobj(src, dst)
                else:
                    for name, remote in mapping.items():
                        origin = (snapshot / remote).resolve()
                        dest = staged / name
                        try:
                            os.link(origin, dest)
                        except OSError:
                            shutil.copyfile(origin, dest)
                staged.rename(target)
    if any(not (target / name).is_file() for name in required):
        raise FileNotFoundError(f"{key}: incomplete materialized cache at {target}")
    return target
