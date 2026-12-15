"""Utilities for detecting and preparing file uploads."""

from __future__ import annotations

import io
import mimetypes
import os
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Tuple, Union

FileInput = Union[str, Path, BinaryIO, io.IOBase]
MultipartFileTuple = Tuple[str, Tuple[str, bytes, str]]

_FILE_FIELDS = {"images", "audio", "documents", "signals"}
_SINGLE_FILE_FIELDS = {"video"}
_MULTIPART_NAMES = {
    "images": "image",
    "audio": "audio",
    "documents": "document",
    "signals": "signal",
    "video": "video",
}


def _is_file(value: Any) -> bool:
    if isinstance(value, (Path, io.IOBase)):
        return True
    if isinstance(value, str) and not value.startswith(("http://", "https://", "{", "[")):
        try:
            p = Path(value)
            if p.is_file():
                return True
        except OSError:
            return False
    return False


def _guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


def _read_file(value: Any) -> Tuple[str, bytes, str]:
    """Read file bytes up front so handles are never leaked and retries can resend the full payload."""
    if isinstance(value, (str, Path)):
        p = Path(value)
        return (p.name, p.read_bytes(), _guess_mime(p))

    name_attr = getattr(value, "name", None)
    if isinstance(name_attr, (str, os.PathLike)):
        p = Path(name_attr)
        filename = p.name
        mime = _guess_mime(p)
    else:
        filename = "upload"
        mime = "application/octet-stream"

    raw = value.read()
    data = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
    return (filename, data, mime)


def extract_files(body: Dict[str, Any]) -> Tuple[Dict[str, Any], List[MultipartFileTuple]]:
    """Separate file objects/paths from JSON params.

    Returns (json_body, files) where files is a list of
    (field_name, (filename, bytes, content_type)) tuples ready for httpx multipart upload.
    """
    files: List[MultipartFileTuple] = []
    json_body: Dict[str, Any] = {}

    for key, value in body.items():
        if value is None:
            continue

        if key in _FILE_FIELDS and isinstance(value, (list, tuple)):
            remaining = []
            for item in value:
                if _is_file(item):
                    files.append((_MULTIPART_NAMES[key], _read_file(item)))
                else:
                    remaining.append(item)
            if remaining:
                json_body[key] = remaining
        elif key in _SINGLE_FILE_FIELDS and _is_file(value):
            files.append((_MULTIPART_NAMES[key], _read_file(value)))
        else:
            json_body[key] = value

    return json_body, files


def has_files(body: Dict[str, Any]) -> bool:
    """Check if any param values are file objects or paths."""
    for key, value in body.items():
        if value is None:
            continue
        if key in _FILE_FIELDS and isinstance(value, (list, tuple)):
            for item in value:
                if _is_file(item):
                    return True
        if key in _SINGLE_FILE_FIELDS and _is_file(value):
            return True
    return False
