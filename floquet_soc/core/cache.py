# -*- coding: utf-8 -*-
"""Parsed-model cache (saves ~20 s of parsing per command / worker).

Location and security (Linux/HPC shared hosts)
----------------------------------------------
* The cache never lives inside the package tree.  Default location is the
  per-user cache directory: ``$FLOQUET_SOC_CACHE`` if set,
  ``$XDG_CACHE_HOME/floquet_soc`` when ``XDG_CACHE_HOME`` is set, otherwise
  ``~/.cache/floquet_soc``.  A shared ``/tmp`` directory is never the default.
* Before reading or writing, the directory is verified: it must not be a
  symlink, must be a directory owned by the current user (POSIX) and must not
  be group/other writable (POSIX).  It is created with mode ``0700`` when it
  does not exist.
* Pickle files are only loaded when they are regular files (never symlinks),
  owned by the current user, not group/other writable, opened with
  ``O_NOFOLLOW`` and carrying the current :data:`CACHE_SCHEMA`.  Any cache
  directory or entry that fails these checks is ignored: the cache is simply
  disabled and the model is built fresh; normal computation is never blocked
  or failed because of an unusable cache.
* Writes are atomic (unique ``mkstemp`` file in the same directory, fsync,
  ``os.replace``, retrying transient sharing errors on Windows) so concurrent
  worker processes never observe a half-written entry; the store is bounded by
  eviction of the oldest entries.
* The key carries a schema version, file sizes/mtimes and SHA-256 content
  hashes of small input files, the config/model fields and the spin source so
  edited inputs or changed switches invalidate the cache.
"""
import hashlib
import json
import os
import pickle
import stat
import tempfile
import time

# bump when the pickled payload layout changes (new/renamed model attributes,
# different spin-operator container, ...)
CACHE_SCHEMA = 3
DEFAULT_MAX_ENTRIES = 8
# content-hash files up to this size (key inputs are hr.dat/chk/eig/spn, which
# are small; the ~180 MB objects are the *value*, never a key input)
_CONTENT_HASH_MAX = 64 * 1024 * 1024
_IS_POSIX = os.name == "posix"


def _content_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _current_uid():
    return os.getuid() if hasattr(os, "getuid") else None


def cache_dir() -> str:
    """Per-user cache root (never a shared temp directory by default).

    Priority: ``$FLOQUET_SOC_CACHE``, then ``$XDG_CACHE_HOME/floquet_soc``,
    then ``~/.cache/floquet_soc``.
    """
    env = os.environ.get("FLOQUET_SOC_CACHE")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        base = os.path.abspath(os.path.expanduser(xdg))
    else:
        home = os.path.expanduser("~")
        if not home or home == "~":
            uid = _current_uid()
            tag = str(uid) if uid is not None else "user"
            return os.path.join(tempfile.gettempdir(),
                                f"floquet_soc-cache-{tag}")
        base = os.path.join(home, ".cache")
    return os.path.join(base, "floquet_soc")


def _max_entries() -> int:
    try:
        return max(1, int(os.environ.get("FLOQUET_SOC_CACHE_MAX",
                                         DEFAULT_MAX_ENTRIES)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_ENTRIES


def _cache_key(cfg):
    from ..version import __version__
    h = hashlib.sha1()
    h.update(f"floquet_soc:{__version__}:schema{CACHE_SCHEMA}".encode())
    h.update(os.path.abspath(cfg.get("_config_dir", "")).encode())
    for name, p in sorted((cfg.get("files") or {}).items()):
        if p is None:
            continue
        if isinstance(p, (str, os.PathLike)):
            if not os.path.exists(p):
                continue
            st = os.stat(p)
            h.update(f"{name}:{st.st_size}:{st.st_mtime_ns}".encode())
            # content hash for small inputs: size+mtime is blind to cp -p /
            # rsync -a / git-preserve-timestamps copies of an *edited* file
            if st.st_size <= _CONTENT_HASH_MAX:
                h.update(f":sha256:{_content_hash(p)}".encode())
        else:
            # config-only switches (e.g. files.wsvec_use_ws_distance=True/False)
            # directly change how the model is built; they are part of the key.
            # NB: booleans must NOT go through os.path.exists above (TypeError).
            h.update(f"{name}:{type(p).__name__}:{p}".encode())
    # analytic-model configs have no data files, so the file-stat hash alone
    # would give the SAME key to every analytic config in one directory;
    # include kind/name/model parameters.
    h.update(f"kind:{cfg.get('kind')}".encode())
    h.update(f"name:{cfg.get('name')}".encode())
    h.update(json.dumps(cfg.get("model"), sort_keys=True,
                        default=str).encode())
    spin = cfg.get("spin") or {}
    # spin.source ("pauli" vs "spn") selects entirely different code paths;
    # switching it must invalidate the cache even if no file changed.
    h.update(f"spin_source:{spin.get('source')}".encode())
    for key in ("file", "chk", "eig"):
        p = spin.get(key)
        if p and os.path.exists(p):
            st = os.stat(p)
            h.update(f"spin:{key}:{st.st_size}:{st.st_mtime_ns}".encode())
            if st.st_size <= _CONTENT_HASH_MAX:
                h.update(f":sha256:{_content_hash(p)}".encode())
    return h.hexdigest()[:24]


def _trusted_directory(directory: str, create: bool = False) -> bool:
    """Return True only for a private directory owned by the current user.

    Unsafe existing paths (symlinks, other owners, group/other writable) are
    refused rather than repaired; the caller then disables the cache.
    """
    try:
        if os.path.lexists(directory):
            if os.path.islink(directory):
                return False
            st = os.stat(directory)
            if not stat.S_ISDIR(st.st_mode):
                return False
            uid = _current_uid()
            if uid is not None and st.st_uid != uid:
                return False
            if _IS_POSIX and (st.st_mode & 0o022):
                return False
            return True
        if not create:
            return False
        os.makedirs(directory, mode=0o700, exist_ok=True)
        if _IS_POSIX:
            # tighten in case the directory already existed as a parent or
            # was created under a permissive umask
            os.chmod(directory, 0o700)
        return _trusted_directory(directory, create=False)
    except OSError:
        return False


def _trusted_file(path: str) -> bool:
    """True for a regular, user-owned, non-group/world-writable file."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return False
    uid = _current_uid()
    if uid is not None and st.st_uid != uid:
        return False
    if _IS_POSIX and (st.st_mode & 0o022):
        return False
    return True


def _read_cache(path: str):
    """Load one cache entry only after validating directory entry safety."""
    if not _trusted_file(path):
        return None
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = None
    try:
        fd = os.open(path, flags)
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            return None
        uid = _current_uid()
        if uid is not None and fst.st_uid != uid:
            return None
        if _IS_POSIX and (fst.st_mode & 0o022):
            return None
        with os.fdopen(fd, "rb") as f:
            fd = None
            obj = pickle.load(f)
        if (not isinstance(obj, dict)
                or obj.get("schema") != CACHE_SCHEMA
                or "model" not in obj or "spin" not in obj):
            return None
        return obj["model"], obj["spin"]
    except Exception:                                     # noqa: BLE001
        return None
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _evict(directory: str, keep: int) -> None:
    """Drop the oldest trusted entries beyond ``keep`` (best effort)."""
    try:
        entries = []
        for f in os.listdir(directory):
            if not f.endswith(".pkl"):
                continue
            p = os.path.join(directory, f)
            if not _trusted_file(p):
                continue
            try:
                entries.append((os.lstat(p).st_mtime, p))
            except OSError:
                pass
        entries.sort(key=lambda item: item[0])
        for _mt, path in (entries[:-keep] if keep < len(entries) else []):
            try:
                os.remove(path)
            except OSError:
                pass
    except OSError:
        pass


def _replace_with_retry(tmp: str, path: str) -> None:
    """``os.replace`` with a short retry for Windows sharing violations.

    On Windows a concurrent replace of the same target can transiently fail
    with access/sharing errors (WinError 5/32/33); Linux rename(2) is atomic
    and does not need this.  The final attempt re-raises.
    """
    delay = 0.005
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except OSError as exc:
            transient = getattr(exc, "winerror", None) in (5, 32, 33)
            if os.name != "nt" or not transient or attempt == 9:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.2)


def _atomic_write(path: str, obj) -> None:
    """Atomically write a private cache entry (multiprocess-safe)."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(prefix=".cache-", suffix=".tmp",
                               dir=directory)
    try:
        with os.fdopen(fd, "wb") as f:
            fd = None
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        if _IS_POSIX:
            os.chmod(tmp, 0o600)
        _replace_with_retry(tmp, path)
    except Exception:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def load_model_spin_cached(cfg):
    """Return ``(model, spin)`` using an on-disk pickle cache when safe.

    If the cache directory is unsafe or unusable, caching is disabled and the
    model/spin are built normally (never failing the computation).
    """
    from .model_factory import build_model
    from .spin_operator import load_spin_for_model

    directory = cache_dir()
    trusted = _trusted_directory(directory, create=True)
    path = None
    if trusted:
        try:
            path = os.path.join(directory, _cache_key(cfg) + ".pkl")
            cached = _read_cache(path)
        except Exception:                                 # noqa: BLE001
            # any cache misbehaviour disables caching, never the solver
            trusted = False
            cached = None
        if cached is not None:
            return cached
    model = build_model(cfg)
    spin = load_spin_for_model(cfg, model)
    if trusted and path is not None:
        try:
            _atomic_write(path, dict(model=model, spin=spin,
                                     schema=CACHE_SCHEMA))
            _evict(directory, _max_entries())
        except Exception:                                 # noqa: BLE001
            pass
    return model, spin
