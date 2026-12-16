"""Download the 13 EvoSR raw files and verify Dryad SHA256 before saving.

Standard library only. File names and SHA256 digests come from the Dryad API.
Bytes come from the public Zenodo mirror. Raw files are written to data/raw/
and never overwritten. A manifest is saved to manifest.json in the repo root.
"""

import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

API_URL = "https://datadryad.org/api/v2/versions/97192/files"
MIRROR_URL = "https://zenodo.org/records/4384753/files/{filename}?download=1"
EXPECTED_FILES = 13
RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"
USER_AGENT = "EvoSR-fetch/1.0 (+research data download)"
TIMEOUT_SECONDS = 120
MAX_ATTEMPTS = 5
BACKOFF_SECONDS = 5
MAX_WAIT_SECONDS = 120


def http_get(url: str, retry_429: bool = False) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    backoff = BACKOFF_SECONDS
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            retryable = retry_429 and exc.code in (429, 500, 502, 503, 504)
            if not retryable or attempt == MAX_ATTEMPTS:
                raise
            wait = backoff
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if retry_after and retry_after.strip().isdigit():
                    wait = int(retry_after.strip())
            wait = min(wait, MAX_WAIT_SECONDS)
            print(
                f"HTTP {exc.code} for {url}; retry {attempt}/{MAX_ATTEMPTS} in {wait}s",
                file=sys.stderr,
            )
            time.sleep(wait)
            backoff = min(backoff * 2, MAX_WAIT_SECONDS)
    raise RuntimeError("retry loop ended without result or error")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_digest(digest) -> str:
    """Return lowercase hex SHA256 from Dryad digest formats."""
    if isinstance(digest, dict):
        for key in ("sha256", "SHA256"):
            if key in digest:
                digest = digest[key]
                break
        else:
            raise ValueError(f"unsupported digest format: {digest!r}")
    if not isinstance(digest, str) or not digest.strip():
        raise ValueError(f"unsupported digest format: {digest!r}")
    value = digest.strip().lower()
    if value.startswith("sha256:"):
        value = value[len("sha256:"):]
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"invalid SHA256 digest: {digest!r}")
    return value


def safe_relative_path(raw_path: str) -> PurePosixPath:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"invalid file path: {raw_path!r}")
    posix = PurePosixPath(raw_path.replace("\\", "/"))
    if posix.is_absolute() or ".." in posix.parts or ":" in raw_path:
        raise ValueError(f"unsafe file path: {raw_path!r}")
    if not posix.parts:
        raise ValueError(f"empty file path: {raw_path!r}")
    return posix


def file_digest(entry: dict) -> str:
    if "digest" in entry:
        return normalize_digest(entry["digest"])
    if "checksum" in entry:
        return normalize_digest(entry["checksum"])
    raise ValueError(f"no digest for file: {entry.get('path')!r}")


def mirror_url_for(rel: PurePosixPath) -> str:
    filename = urllib.parse.quote(rel.name, safe="")
    return MIRROR_URL.format(filename=filename)


def load_file_entries() -> list:
    payload = json.loads(http_get(API_URL).decode("utf-8"))
    try:
        entries = payload["_embedded"]["stash:files"]
    except (KeyError, TypeError) as exc:
        raise ValueError("API response has no _embedded['stash:files']") from exc
    if not isinstance(entries, list):
        raise ValueError("_embedded['stash:files'] is not a list")
    if len(entries) != EXPECTED_FILES:
        raise ValueError(f"expected {EXPECTED_FILES} files, API returned {len(entries)}")
    return entries


def main() -> int:
    try:
        entries = load_file_entries()
    except Exception as exc:
        print(f"ERROR: cannot load file list: {exc}", file=sys.stderr)
        return 1

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest_files = []
    errors = []

    for entry in entries:
        try:
            rel = safe_relative_path(entry["path"])
            expected = file_digest(entry)
        except Exception as exc:
            errors.append(f"{entry.get('path')!r}: {exc}")
            continue

        target = RAW_DIR.joinpath(*rel.parts)
        url = mirror_url_for(rel)
        record = {
            "path": rel.as_posix(),
            "sha256": expected,
            "sha256_source": API_URL,
            "bytes_source": url,
        }

        # Never overwrite an existing raw file.
        if target.exists():
            if not target.is_file():
                errors.append(f"{rel}: target exists and is not a file")
                continue
            actual = sha256_hex(target.read_bytes())
            if actual != expected:
                errors.append(
                    f"{rel}: existing file hash {actual} does not match expected {expected}; not overwritten"
                )
                continue
            record["status"] = "existing_verified"
            record["size_bytes"] = target.stat().st_size
            manifest_files.append(record)
            print(f"SKIP (verified existing): {rel.as_posix()}")
            continue

        try:
            data = http_get(url, retry_429=True)
        except Exception as exc:
            errors.append(f"{rel}: download failed from {url}: {exc}")
            continue

        actual = sha256_hex(data)
        if actual != expected:
            errors.append(
                f"{rel}: downloaded hash {actual} does not match Dryad expected {expected}; not saved"
            )
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Exclusive create ('xb') guarantees no overwrite.
            with open(target, "xb") as fh:
                fh.write(data)
        except FileExistsError:
            errors.append(f"{rel}: file appeared during download; not overwritten")
            continue
        except Exception as exc:
            errors.append(f"{rel}: save failed: {exc}")
            continue

        record["status"] = "downloaded_verified"
        record["size_bytes"] = len(data)
        manifest_files.append(record)
        print(f"OK: {rel.as_posix()} from {url} ({len(data)} bytes, Dryad sha256 verified)")

    if errors:
        for msg in errors:
            print(f"ERROR: {msg}", file=sys.stderr)
        print(f"FAILED: {len(errors)} error(s); manifest not written.", file=sys.stderr)
        return 1

    if len(manifest_files) != EXPECTED_FILES:
        print(
            f"ERROR: manifest has {len(manifest_files)} files, expected {EXPECTED_FILES}",
            file=sys.stderr,
        )
        return 1

    manifest = {
        "metadata_and_digest_source": API_URL,
        "bytes_source_template": MIRROR_URL,
        "version_id": 97192,
        "file_count": len(manifest_files),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": manifest_files,
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Manifest written: {MANIFEST_PATH}")
    print(f"Done: {len(manifest_files)} files verified in {RAW_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
