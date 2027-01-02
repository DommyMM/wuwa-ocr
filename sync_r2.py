"""
Mirror the R2 bucket into local r2-backup/ with original upload mtimes

Downloads only keys missing locally and stamps each file with its original upload time
Date-based backfills can then select screenshots by patch window without relisting R2
Only the newest database backup is kept here, and imports/ is skipped, since R2 holds both for a deliberate fetch

Usage:
  py sync_r2.py                         # dry run, reports downloads and mtime drift
  py sync_r2.py --run                   # download missing keys, stamp drifted mtimes
  py sync_r2.py --run --recheck-legacy  # re-close the original-time table after
                                        # another migration-style copy job
  py sync_r2.py --run --backups 3       # keep the 3 newest database backups
  py sync_r2.py --fetch 20261215        # list keys containing the text, --run downloads them to r2-fetched/
"""
import argparse
import sys
import os
import re
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

BACKEND_DIR = Path(__file__).parent
WORKSPACE   = BACKEND_DIR.parent
R2_BACKUP   = WORKSPACE / "r2-backup"
# Outside the mirror, so a later sync never removes a version fetched on purpose
R2_FETCHED  = WORKSPACE / "r2-fetched"

# Original upload times for objects the source-image migration copied, since the copy reset their LastModified
# Local copy of each object's `legacy-last-modified` metadata, so losing it costs one full sweep, never a wrong value
# `coveredThrough` is the newest LastModified the table covers, so newer objects trust LastModified with no HEAD
# A canonical key at or below that boundary but missing from the table is an anomaly, not a cache miss
ORIGINAL_MTIMES = WORKSPACE / "r2-original-mtimes.json"

WORKERS = 128
# NTFS rounds the float utime writes, so a second of slack keeps steady-state runs at zero writes
MTIME_TOLERANCE = 1.0

# Only 64-hex image keys can carry migration metadata, so anything else (db-backups/, reports/) trusts LastModified
CANONICAL_KEY_RE = re.compile(r"^[a-f0-9]{64}\.(?:jpg|png)$")

BACKUP_PREFIX  = "db-backups/"
SKIPPED_PREFIX = "imports/"
# Also matches the temporary names an interrupted download leaves behind
BACKUP_FILE_RE = re.compile(r"^db-backups/backup_\d{8}_\d{6}\.")

ENV_CANDIDATES = [
    WORKSPACE / "wuwabuilds" / ".env",
    BACKEND_DIR / ".env",
]


def load_env(path: Path) -> dict:
    env = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def find_env_file() -> Path:
    for path in ENV_CANDIDATES:
        if path.exists():
            return path
    checked = ", ".join(str(path) for path in ENV_CANDIDATES)
    raise FileNotFoundError(f"No .env file found. Checked: {checked}")


def parse_iso(raw: str) -> datetime:
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


def mirrored_keys(keys, backups: int) -> set[str]:
    """Keys the mirror holds: everything but imports/ and all database backups except the newest `backups`"""
    # Backup names carry their UTC time, so name order is age order
    newest = set(sorted(key for key in keys if key.startswith(BACKUP_PREFIX))[-backups:])
    return {key for key in keys if key in newest or not key.startswith((BACKUP_PREFIX, SKIPPED_PREFIX))}


def stale_backups(local, mirrored: set[str]) -> list[str]:
    """Local backups and unfinished backup downloads the mirror no longer holds"""
    return sorted(key for key in local if BACKUP_FILE_RE.match(key) and key not in mirrored)


def download(s3, bucket: str, keys: list[str], root: Path, mtime_of) -> None:
    """Download keys under root in parallel, stamping each with mtime_of(key)"""
    print(f"\nDownloading with {WORKERS} parallel workers ...\n")
    failed = 0

    def fetch(key: str) -> str | None:
        try:
            destination = root / key
            destination.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, key, str(destination))
            stamp = mtime_of(key)
            os.utime(destination, (stamp, stamp))
            return None
        except Exception as e:
            return str(e)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(fetch, key): key for key in keys}
        for done, fut in enumerate(as_completed(futures), 1):
            err = fut.result()
            failed += err is not None
            print(f"  [{done}/{len(keys)}] {f'FAILED {futures[fut]}: {err}' if err else futures[fut]}")

    print(f"\n{'-' * 50}")
    print(f"  Downloaded: {len(keys) - failed}  Failed: {failed}")


def walk_local() -> dict[str, float]:
    """Key to current mtime for every file under r2-backup

    On Windows os.scandir carries mtime in the directory entry, so the walk needs no stat call per file
    """
    found: dict[str, float] = {}
    stack = [R2_BACKUP]
    while stack:
        with os.scandir(stack.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    key = Path(entry.path).relative_to(R2_BACKUP).as_posix()
                    found[key] = entry.stat().st_mtime
    return found


def load_table() -> tuple[dict[str, str | None], str | None]:
    """(key to original ISO time or None, coveredThrough or None)

    A None time marks a canonical object checked and found without legacy metadata, so it never trips the anomaly branch
    An unreadable or absent table means a full sweep, since every value comes from object metadata
    """
    if ORIGINAL_MTIMES.exists():
        try:
            raw = json.loads(ORIGINAL_MTIMES.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "times" in raw:
                return raw["times"], raw.get("coveredThrough")
        except (json.JSONDecodeError, OSError):
            pass
    return {}, None


def save_table(times: dict[str, str | None], covered_through: str | None) -> None:
    ORIGINAL_MTIMES.write_text(
        json.dumps(
            {"version": 2, "coveredThrough": covered_through, "times": times},
            separators=(",", ":"),
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def resolve_original_mtimes(s3, bucket: str, objects: list, recheck: bool, dry_run: bool) -> dict[str, float]:
    """Key to original upload timestamp, for keys where it differs from LastModified

    A table entry gives its recorded time, and a None entry falls through to LastModified
    Non-canonical keys and keys newer than the boundary use LastModified with no network call
    Any other canonical key missing from the table is HEADed, and reported as an anomaly under an existing boundary
    """
    times, covered_through = load_table()
    by_key = {obj["Key"]: obj for obj in objects}
    canonical = [obj for obj in objects if CANONICAL_KEY_RE.match(obj["Key"])]
    boundary = parse_iso(covered_through) if covered_through else None
    to_head = [
        obj["Key"] for obj in canonical
        if obj["Key"] not in times
        and (recheck or boundary is None or obj["LastModified"] <= boundary)
    ]
    anomalous = bool(to_head) and boundary is not None and not recheck

    if to_head and dry_run:
        print(f"[DRY RUN] would HEAD {len(to_head)} canonical objects")
        to_head = []

    if to_head:
        if anomalous:
            print(
                f"  ANOMALY: {len(to_head)} canonical objects sit at or below the coverage "
                f"boundary {covered_through} yet are missing from the table (e.g. {to_head[0]}). "
                f"Something wrote a backdated object; checking them directly."
            )
        else:
            print(f"Checking {len(to_head)} canonical objects for original timestamps ...")

        def head(key: str):
            try:
                resp = s3.head_object(Bucket=bucket, Key=key)
                return key, resp.get("Metadata", {}).get("legacy-last-modified") or None, True
            except Exception:
                return key, None, False

        failed = []
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for key, raw, ok in pool.map(head, to_head):
                if ok:
                    times[key] = raw
                else:
                    failed.append(key)
        if failed:
            print(f"  WARNING: {len(failed)} HEAD requests failed, will retry next run (e.g. {failed[0]})")
        # A full sweep re-closes the table so the boundary advances, while an anomaly patch leaves it in place
        if (recheck or boundary is None) and canonical:
            covered_through = max(obj["LastModified"] for obj in canonical).isoformat()

    # Saved only when HEAD requests ran, so a steady-state run leaves the file untouched
    if to_head and not dry_run:
        save_table(times, covered_through)

    resolved: dict[str, float] = {}
    for key, raw in times.items():
        if not raw:
            continue
        try:
            resolved[key] = parse_iso(raw).timestamp()
        except ValueError:
            continue

    trusted = len(by_key) - sum(1 for key in resolved if key in by_key)
    print(
        f"Original mtimes: {len(resolved)} from table | {trusted} from R2 LastModified "
        f"| {len(to_head)} HEAD requests (boundary {covered_through})"
    )
    return resolved


def main():
    parser = argparse.ArgumentParser(description="Mirror the R2 bucket into local r2-backup/")
    parser.add_argument("--run", action="store_true", help="apply, otherwise only report")
    parser.add_argument("--recheck-legacy", action="store_true", help="re-check every original upload time")
    parser.add_argument("--backups", type=int, default=1, help="newest database backups to keep (default 1)")
    parser.add_argument("--fetch", metavar="TEXT", help="download only keys containing TEXT, to r2-fetched/")
    args = parser.parse_args()
    if args.backups < 1:
        parser.error("--backups must be at least 1")
    dry_run = not args.run

    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        print("ERROR: boto3 not installed. Run: pip install boto3")
        sys.exit(1)

    R2_BACKUP.mkdir(exist_ok=True)
    env        = load_env(find_env_file())
    account_id = env["CLOUDFLARE_ACCOUNT_ID"]
    bucket     = env.get("R2_BUCKET_NAME", "wuwabuilds")

    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=env["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=env["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(max_pool_connections=WORKERS),
    )

    print(f"Listing objects in R2 bucket '{bucket}' ...")
    started = time.perf_counter()
    all_objects = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        all_objects.extend(page.get("Contents", []))
    by_key = {obj["Key"]: obj for obj in all_objects}
    print(f"Found {len(by_key)} objects ({time.perf_counter() - started:.1f}s)")

    if args.fetch:
        matches = sorted(key for key in by_key if args.fetch in key)
        print(f"\n{len(matches)} keys contain '{args.fetch}', {sum(by_key[k]['Size'] for k in matches) / 1e6:.0f} MB")
        for key in matches[:20]:
            print(f"  + {key}")
        if len(matches) > 20:
            print(f"  ... and {len(matches) - 20} more")
        if matches and dry_run:
            print(f"Re-run with --run to download them to {R2_FETCHED}")
        elif matches:
            download(s3, bucket, matches, R2_FETCHED, lambda key: by_key[key]["LastModified"].timestamp())
        return

    mirrored = mirrored_keys(by_key, args.backups)
    print(f"Mirroring {len(mirrored)}, leaving {len(by_key) - len(mirrored)} older backups and imports in R2")
    by_key = {key: by_key[key] for key in mirrored}

    local = walk_local()
    to_download = [key for key in by_key if key not in local]
    print(f"Local r2-backup: {len(local)} files | to download: {len(to_download)}")

    original = resolve_original_mtimes(s3, bucket, list(by_key.values()), args.recheck_legacy, dry_run)

    def target_mtime(key: str) -> float:
        return original.get(key, by_key[key]["LastModified"].timestamp())

    # Only drifted stamps are rewritten, so a steady-state run touches no file metadata
    drifted = [
        key for key, mtime in local.items()
        if key in by_key and abs(mtime - target_mtime(key)) > MTIME_TOLERANCE
    ]

    stale = stale_backups(local, mirrored)

    if dry_run:
        print(f"\n[DRY RUN] {len(to_download)} to download, {len(drifted)} mtimes to correct, {len(stale)} old backups to delete.")
        for key in to_download[:20]:
            print(f"  + {key}")
        if len(to_download) > 20:
            print(f"  ... and {len(to_download) - 20} more")
        print("Re-run with --run to apply.")
        return

    for key in drifted:
        stamp = target_mtime(key)
        os.utime(R2_BACKUP / key, (stamp, stamp))
    print(f"Stamped {len(drifted)} drifted mtimes ({len(local) - len(drifted)} already correct)")

    if to_download:
        download(s3, bucket, to_download, R2_BACKUP, target_mtime)
    else:
        print("Already in sync.")

    # An old backup goes only once every kept one is here in full, so a failed download never leaves none
    kept = [key for key in by_key if key.startswith(BACKUP_PREFIX)]
    complete = all(
        (R2_BACKUP / key).is_file() and (R2_BACKUP / key).stat().st_size == by_key[key]["Size"] for key in kept
    )
    if stale and kept and complete:
        for key in stale:
            (R2_BACKUP / key).unlink()
        print(f"Deleted {len(stale)} old backups, kept {', '.join(sorted(kept))}")
    elif stale:
        print(f"Kept {len(stale)} old backups, since the newest is not here in full")


if __name__ == "__main__":
    main()
