# -*- coding: utf-8 -*-
"""Parsed-model cache (saves ~20 s of parsing per command / worker)."""
import hashlib
import os
import pickle

HERE = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
CACHE_DIR = os.path.join(HERE, "outputs", "_cache")


def _cache_key(cfg):
    h = hashlib.sha1()
    h.update(os.path.abspath(cfg.get("_config_dir", "")).encode())
    for name, p in sorted((cfg.get("files") or {}).items()):
        if not p or not os.path.exists(p):
            continue
        st = os.stat(p)
        h.update(f"{name}:{st.st_size}:{st.st_mtime_ns}".encode())
    spin = cfg.get("spin") or {}
    for key in ("file", "chk", "eig"):
        p = spin.get(key)
        if p and os.path.exists(p):
            st = os.stat(p)
            h.update(f"spin:{key}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:24]


def load_model_spin_cached(cfg):
    """Return (model, spin) using an on-disk pickle cache when possible."""
    from ..cli import build_model
    from ..core.spin_operator import load_spin_for_model
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = _cache_key(cfg)
    path = os.path.join(CACHE_DIR, key + ".pkl")
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                obj = pickle.load(f)
            return obj["model"], obj["spin"]
        except Exception:                                 # noqa: BLE001
            pass
    model = build_model(cfg)
    spin = load_spin_for_model(cfg, model)
    try:
        with open(path, "wb") as f:
            pickle.dump(dict(model=model, spin=spin), f,
                        protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:                                     # noqa: BLE001
        pass
    return model, spin
