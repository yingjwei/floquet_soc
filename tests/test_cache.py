# -*- coding: utf-8 -*-
"""Batch G: model cache location, schema version, atomic write, eviction.

Before this batch the cache lived in ``<repo>/outputs/_cache`` (any run
recreated it after a manual delete), the key had no schema version (an old
pickle was silently unpickled into the current classes), writes were not
atomic, and nothing was ever evicted (two identical 182 MB entries were found
on disk).
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import tempfile
import unittest

from unittest import mock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from floquet_soc.core import cache as cache_mod      # noqa: E402


class TestCacheLayout(unittest.TestCase):

    def test_dir_is_outside_the_package(self):
        d = os.path.abspath(cache_mod.cache_dir())
        self.assertFalse(d.startswith(os.path.abspath(HERE)),
                         f"cache must not live inside the source tree: {d}")

    def test_env_override_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = os.environ.get("FLOQUET_SOC_CACHE")
            os.environ["FLOQUET_SOC_CACHE"] = tmp
            try:
                self.assertEqual(os.path.abspath(cache_mod.cache_dir()),
                                 os.path.abspath(tmp))
            finally:
                if old is None:
                    os.environ.pop("FLOQUET_SOC_CACHE", None)
                else:
                    os.environ["FLOQUET_SOC_CACHE"] = old

    def test_key_carries_the_schema_version(self):
        cfg = {"kind": "analytic", "name": "x", "model": {"alpha": 0.1}}
        before = cache_mod._cache_key(cfg)
        old = cache_mod.CACHE_SCHEMA
        try:
            cache_mod.CACHE_SCHEMA = old + 1
            self.assertNotEqual(cache_mod._cache_key(cfg), before,
                                "a schema bump must produce a different key")
        finally:
            cache_mod.CACHE_SCHEMA = old


class TestAtomicWriteAndEviction(unittest.TestCase):

    def test_no_temp_files_left_behind(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "entry.pkl")
            cache_mod._atomic_write(path, {"a": 1})
            self.assertTrue(os.path.exists(path))
            self.assertEqual([f for f in os.listdir(tmp) if ".tmp" in f], [])

    def test_eviction_keeps_newest(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(4):
                p = os.path.join(tmp, f"e{i}.pkl")
                with open(p, "wb") as f:
                    f.write(b"x")
                os.utime(p, (1000 + i, 1000 + i))
            cache_mod._evict(tmp, keep=2)
            left = sorted(os.listdir(tmp))
            self.assertEqual(left, ["e2.pkl", "e3.pkl"],
                             "oldest entries must be dropped first")

    def test_transient_windows_replace_error_is_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "entry.pkl")
            real_replace = os.replace
            attempts = []

            def flaky(src, dst):
                attempts.append(1)
                if len(attempts) == 1:
                    exc = PermissionError(13, "sharing violation")
                    exc.winerror = 5
                    raise exc
                return real_replace(src, dst)

            with mock.patch.object(cache_mod.os, "name", "nt"), \
                    mock.patch.object(cache_mod.os, "replace", flaky):
                cache_mod._atomic_write(path, {"a": 1})
            self.assertEqual(len(attempts), 2)
            with open(path, "rb") as fh:
                self.assertEqual(pickle.load(fh), {"a": 1})
            self.assertEqual([f for f in os.listdir(tmp) if ".tmp" in f], [])

    def test_permanent_replace_error_cleans_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "entry.pkl")

            def failing(src, dst):
                raise OSError(28, "no space left on device")

            with mock.patch.object(cache_mod.os, "replace", failing):
                with self.assertRaises(OSError):
                    cache_mod._atomic_write(path, {"a": 1})
            self.assertFalse(os.path.exists(path))
            self.assertEqual([f for f in os.listdir(tmp) if ".tmp" in f], [])

    def test_eviction_survives_missing_dir(self):
        cache_mod._evict(os.path.join(tempfile.gettempdir(),
                                      "definitely-not-here-xyz"), 2)


class TestCacheSecurity(unittest.TestCase):
    """Per-user cache directory, ownership/permission checks, safe pickle."""

    def _env(self, keys):
        return {k: os.environ.get(k) for k in keys}

    def _restore(self, saved):
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_xdg_cache_home_or_home_dot_cache_default(self):
        saved = self._env(["FLOQUET_SOC_CACHE", "XDG_CACHE_HOME",
                           "HOME", "USERPROFILE"])
        try:
            os.environ.pop("FLOQUET_SOC_CACHE", None)
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["XDG_CACHE_HOME"] = tmp
                self.assertEqual(
                    os.path.abspath(cache_mod.cache_dir()),
                    os.path.abspath(os.path.join(tmp, "floquet_soc")))
            os.environ.pop("XDG_CACHE_HOME", None)
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["HOME"] = tmp
                os.environ["USERPROFILE"] = tmp
                self.assertEqual(
                    os.path.abspath(cache_mod.cache_dir()),
                    os.path.abspath(os.path.join(tmp, ".cache",
                                                 "floquet_soc")))
        finally:
            self._restore(saved)

    def test_unusable_directory_disables_cache_and_builds_fresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            # path exists but is a regular file: cache must be disabled,
            # not raise and not block the computation
            bad = os.path.join(tmp, "not_a_dir")
            with open(bad, "w", encoding="utf-8") as fh:
                fh.write("x")
            built = []

            def fake_build(cfg):
                built.append("model")
                return "MODEL"

            def fake_spin(cfg, model):
                built.append("spin")
                return "SPIN"

            with mock.patch.object(cache_mod, "cache_dir", return_value=bad), \
                    mock.patch("floquet_soc.core.model_factory.build_model",
                               fake_build), \
                    mock.patch("floquet_soc.core.spin_operator."
                               "load_spin_for_model", fake_spin):
                got = cache_mod.load_model_spin_cached(
                    {"kind": "analytic", "name": "x", "model": {}})
            self.assertEqual(got, ("MODEL", "SPIN"))
            self.assertEqual(built, ["model", "spin"])
            with open(bad, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "x")

    def _stat_stub(self, mode):
        from types import SimpleNamespace
        uid = os.getuid() if hasattr(os, "getuid") else 0
        st = SimpleNamespace(st_mode=mode, st_uid=uid, st_mtime=1000.0)
        return st

    def _patch_stat(self, target_path, mode):
        """Patch os.stat/os.lstat/os.fstat for one path with a fake mode.

        Lets the POSIX ownership/permission branches be exercised on every
        platform without relying on chmod/symlink privileges.
        """
        real_stat = os.stat
        real_lstat = os.lstat
        real_fstat = os.fstat
        stub = self._stat_stub(mode)
        real_stat_result = None
        try:
            real_stat_result = real_lstat(target_path)
        except OSError:
            pass

        def stat_side(path, *a, **kw):
            if os.path.abspath(os.fspath(path)) == os.path.abspath(target_path):
                return stub
            return real_stat(path, *a, **kw)

        def lstat_side(path, *a, **kw):
            if os.path.abspath(os.fspath(path)) == os.path.abspath(target_path):
                return stub
            return real_lstat(path, *a, **kw)

        def fstat_side(fd):
            real = real_fstat(fd)
            if (real_stat_result is not None
                    and real.st_ino == real_stat_result.st_ino
                    and real.st_dev == real_stat_result.st_dev):
                return stub
            return real
        return stat_side, lstat_side, fstat_side

    def test_unsafe_directory_permissions_rejected(self):
        import stat as stat_mod
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "shared")
            os.mkdir(d)
            # unsafe: group/world writable directory is refused
            st, lst, fst = self._patch_stat(d, stat_mod.S_IFDIR | 0o777)
            with mock.patch.object(cache_mod, "_IS_POSIX", True), \
                    mock.patch.object(cache_mod.os, "stat", st), \
                    mock.patch.object(cache_mod.os, "lstat", lst):
                self.assertFalse(cache_mod._trusted_directory(d))
                self.assertFalse(cache_mod._trusted_directory(d,
                                                             create=True))
                # same ownership/perm rules accept a private 0700 directory
                safe = self._stat_stub(stat_mod.S_IFDIR | 0o700)
                st_safe, _, _ = self._patch_stat(d, stat_mod.S_IFDIR | 0o700)
                with mock.patch.object(cache_mod.os, "stat", st_safe):
                    self.assertTrue(cache_mod._trusted_directory(d))
            if os.name == "posix":
                # real POSIX permission bits follow the same rule
                os.chmod(d, 0o777)
                self.assertFalse(cache_mod._trusted_directory(d))

    def test_symlink_directory_and_file_rejected(self):
        import stat as stat_mod
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "d")
            os.mkdir(d)
            # a symlinked cache directory is refused
            with mock.patch.object(cache_mod.os.path, "islink",
                                   lambda p: os.path.abspath(p)
                                   == os.path.abspath(d)):
                self.assertFalse(cache_mod._trusted_directory(d))
            # a trusted regular entry is loaded, a symlinked entry is not
            real = os.path.join(d, "entry.pkl")
            with open(real, "wb") as fh:
                pickle.dump({"model": "STALE", "spin": "STALE",
                             "schema": cache_mod.CACHE_SCHEMA}, fh)
            st, lst, fst = self._patch_stat(real, stat_mod.S_IFREG | 0o600)
            with mock.patch.object(cache_mod, "_IS_POSIX", True), \
                    mock.patch.object(cache_mod.os, "lstat", lst), \
                    mock.patch.object(cache_mod.os, "fstat", fst):
                self.assertTrue(cache_mod._trusted_file(real))
                self.assertEqual(cache_mod._read_cache(real),
                                 ("STALE", "STALE"))
            # symlink mode on the path: never trusted, never loaded
            st_l, lst_l, fst_l = self._patch_stat(
                real, stat_mod.S_IFLNK | 0o777)
            with mock.patch.object(cache_mod, "_IS_POSIX", True), \
                    mock.patch.object(cache_mod.os, "lstat", lst_l):
                self.assertFalse(cache_mod._trusted_file(real))
                self.assertIsNone(cache_mod._read_cache(real))

    def test_untrusted_directory_pickle_not_loaded(self):
        import stat as stat_mod
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "shared")
            os.mkdir(d)
            cfg = {"kind": "analytic", "name": "x", "model": {}}
            path = os.path.join(d, cache_mod._cache_key(cfg) + ".pkl")
            with open(path, "wb") as fh:
                pickle.dump({"model": "STALE", "spin": "STALE",
                             "schema": cache_mod.CACHE_SCHEMA}, fh)
            st, lst, fst = self._patch_stat(d, stat_mod.S_IFDIR | 0o777)
            with mock.patch.object(cache_mod, "_IS_POSIX", True), \
                    mock.patch.object(cache_mod.os, "stat", st), \
                    mock.patch.object(cache_mod.os, "lstat", lst), \
                    mock.patch.object(cache_mod, "cache_dir", return_value=d), \
                    mock.patch("floquet_soc.core.model_factory.build_model",
                               lambda c: "FRESH"), \
                    mock.patch("floquet_soc.core.spin_operator."
                               "load_spin_for_model", lambda c, m: "SPIN"):
                got = cache_mod.load_model_spin_cached(cfg)
            self.assertEqual(got, ("FRESH", "SPIN"))

    def test_world_writable_cache_entry_rejected(self):
        import stat as stat_mod
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "entry.pkl")
            with open(p, "wb") as fh:
                pickle.dump({"model": "STALE", "spin": "STALE",
                             "schema": cache_mod.CACHE_SCHEMA}, fh)
            st, lst, fst = self._patch_stat(p, stat_mod.S_IFREG | 0o666)
            with mock.patch.object(cache_mod, "_IS_POSIX", True), \
                    mock.patch.object(cache_mod.os, "lstat", lst), \
                    mock.patch.object(cache_mod.os, "fstat", fst):
                self.assertFalse(cache_mod._trusted_file(p))
                self.assertIsNone(cache_mod._read_cache(p))

    def test_concurrent_multiprocess_atomic_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "entry.pkl")
            root = HERE
            code = ("import sys\n"
                    "from floquet_soc.core.cache import _atomic_write\n"
                    "_atomic_write(sys.argv[1], {'i': int(sys.argv[2])})\n")
            env = dict(os.environ)
            env["PYTHONPATH"] = (root + os.pathsep
                                 + env.get("PYTHONPATH", ""))
            procs = [subprocess.Popen([sys.executable, "-c", code, path,
                                       str(i)], env=env)
                     for i in range(4)]
            self.assertTrue(all(p.wait(timeout=120) == 0 for p in procs))
            with open(path, "rb") as fh:
                obj = pickle.load(fh)
            self.assertIn(obj["i"], range(4))
            self.assertEqual(
                [f for f in os.listdir(tmp) if ".tmp" in f], [])


if __name__ == "__main__":
    unittest.main()
