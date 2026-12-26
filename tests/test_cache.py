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

    @unittest.skipUnless(os.name == "posix", "POSIX ownership/permissions")
    def test_unsafe_directory_permissions_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "shared")
            os.mkdir(d)
            os.chmod(d, 0o777)
            self.assertFalse(cache_mod._trusted_directory(d))
            self.assertFalse(cache_mod._trusted_directory(d, create=True))

    @unittest.skipUnless(os.name == "posix", "POSIX symlink semantics")
    def test_symlink_directory_and_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "target")
            os.mkdir(target, 0o700)
            link = os.path.join(tmp, "link")
            os.symlink(target, link)
            self.assertFalse(cache_mod._trusted_directory(link))
            real = os.path.join(target, "entry.pkl")
            with open(real, "wb") as fh:
                pickle.dump({"model": "STALE", "spin": "STALE",
                             "schema": cache_mod.CACHE_SCHEMA}, fh)
            os.chmod(real, 0o600)
            self.assertTrue(cache_mod._trusted_file(real))
            self.assertEqual(cache_mod._read_cache(real),
                             ("STALE", "STALE"))
            # a symlinked pickle inside a trusted directory is never loaded
            os.remove(real)
            outside = os.path.join(tmp, "outside.pkl")
            with open(outside, "wb") as fh:
                pickle.dump({"model": "STALE", "spin": "STALE",
                             "schema": cache_mod.CACHE_SCHEMA}, fh)
            os.symlink(outside, real)
            self.assertFalse(cache_mod._trusted_file(real))
            self.assertIsNone(cache_mod._read_cache(real))

    @unittest.skipUnless(os.name == "posix", "POSIX ownership/permissions")
    def test_untrusted_directory_pickle_not_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "shared")
            os.mkdir(d)
            os.chmod(d, 0o777)
            cfg = {"kind": "analytic", "name": "x", "model": {}}
            path = os.path.join(d, cache_mod._cache_key(cfg) + ".pkl")
            with open(path, "wb") as fh:
                pickle.dump({"model": "STALE", "spin": "STALE",
                             "schema": cache_mod.CACHE_SCHEMA}, fh)
            os.chmod(path, 0o600)
            with mock.patch.object(cache_mod, "cache_dir", return_value=d), \
                    mock.patch("floquet_soc.core.model_factory.build_model",
                               lambda c: "FRESH"), \
                    mock.patch("floquet_soc.core.spin_operator."
                               "load_spin_for_model", lambda c, m: "SPIN"):
                got = cache_mod.load_model_spin_cached(cfg)
            self.assertEqual(got, ("FRESH", "SPIN"))

    @unittest.skipUnless(os.name == "posix", "POSIX file permissions")
    def test_world_writable_cache_entry_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "entry.pkl")
            with open(p, "wb") as fh:
                pickle.dump({"model": "STALE", "spin": "STALE",
                             "schema": cache_mod.CACHE_SCHEMA}, fh)
            os.chmod(p, 0o666)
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
