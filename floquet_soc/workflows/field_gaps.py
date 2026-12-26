# -*- coding: utf-8 -*-
"""Tiered light-field band-gap scan with exact Floquet cross-checks.

This workflow addresses the computational pattern needed to decide whether a
Wannier model under a monochromatic drive has small direct gaps / inverted
band edges, without any topological classification (that is left to
downstream codes such as WannierTools):

* **Real-space Fourier components are computed once per drive** (first-order
  van Vleck real-space convolution ``T_eff(R)``), optionally cached on disk,
  and then reused for every k grid and every local refinement.  Evaluating
  millions of k points never recomputes the Peierls/Bessel components.
* **Tiered k-grid**: coarse ``21x21`` (or configurable) -> ``31x31`` ->
  ``41x41`` (or denser), plus **local adaptive refinement** around the
  smallest-direct-gap regions using the same cached Fourier components.
  Grid convergence of the minimum direct gap and of the indirect gap is
  recorded; tolerance defaults to 1 meV (configurable).
* **Exact Floquet cross-checks** are run only at key k points (high-symmetry
  points such as Gamma/Y, static VBM/CBM, the effective-model minimum-gap
  point and a few candidate minima): direct time evolution with zero-field
  state tracking (:func:`track_field_continuation`), a Sambe cross-check
  (:func:`sambe_modes`), photon-resonance diagnostics
  (:func:`photon_resonance_diagnostics`) and the van Vleck vs exact gap
  difference.  A gap comparable to the numerical resolution (default
  ``1 meV``) is reported as not reliably resolved, never as a verified
  topological gap.
* **Polarization comparison**: circular (both handednesses), linear and
  elliptical drives with several ellipticities are scanned at the same
  drive amplitude; band-edge positions and gaps are compared side by side.
* **No manual fixes**: energies are never shifted, deep levels never deleted,
  the Fermi level is never tuned and the occupied-band count is never
  modified to manufacture a phase.  The occupied count is ``num_electrons``
  used directly as the number of occupied spinor bands.

Outputs in ``outdir``:
``gap_report.json`` (static gaps + per-variant gaps, band-edge positions,
grid convergence, refined candidates, exact checks, physics status),
``field_scan.csv`` (summary per variant/grid), ``candidate_points.csv``
(finest-grid points near the minimum direct gap), ``convergence.json``,
``validation.json`` (technical format status separated from physics
reliability) and ``scan_config.json``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone

import numpy as np

from ..drives.peierls import Drive
from ..solvers.effective_hr import effective_real_space
from ..solvers.validity import (ValidityThresholds,
                                photon_resonance_diagnostics)

__all__ = [
    "fractional_grid", "evaluate_fourier_bands", "gap_metrics",
    "effective_hr_cached", "static_hr", "exact_point_check",
    "tiered_grid_scan", "describe_polarizations", "run_field_gap_scan",
]

DEFAULT_GRIDS = (21, 31, 41)
NUMERICAL_RESOLUTION_EV = 1.0e-3


# ------------------------------------------------------------ model / drive
def _model_key(model) -> str:
    """Short fingerprint of the real-space Wannier Hamiltonian."""
    h = hashlib.sha1()
    R = np.asarray(model.Rlist, int)
    H = np.asarray(model.HR, complex)
    deg = np.asarray(model.ndegen, float)
    h.update(np.ascontiguousarray(R, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(deg, dtype=np.float64).tobytes())
    # sample the hopping matrices (full hash is needlessly slow on large HR)
    flat = H.ravel()
    step = max(1, flat.size // 200000)
    h.update(np.ascontiguousarray(flat[::step], dtype=np.complex128).tobytes())
    lat = np.asarray(getattr(model, "lattice", np.eye(3)), float)
    h.update(np.round(lat, 6).tobytes())
    h.update(str(int(model.nw)).encode())
    # Wannier90 use_ws_distance expansion lives in HR_full / Rlist_full, not
    # in HR / Rlist: without them the wsvec-on and wsvec-off models would
    # share one cache key and silently reuse the wrong effective HR.
    Hf = getattr(model, "HR_full", None)
    if Hf is not None:
        Rf = np.asarray(model.Rlist_full, int)
        Hf = np.asarray(Hf, complex)
        h.update(b"wsvec_full")
        h.update(np.ascontiguousarray(Rf, dtype=np.int64).tobytes())
        flat_f = Hf.ravel()
        step_f = max(1, flat_f.size // 400000)
        h.update(np.ascontiguousarray(flat_f[::step_f], dtype=np.complex128).tobytes())
    return h.hexdigest()[:16]


def _drive_key(drive) -> dict:
    d = drive.as_dict()
    return dict(hw=round(float(d["hw"]), 10),
                gamma=round(float(d["gamma"]), 12),
                a_ref=round(float(d["a_ref"]), 8),
                polarization=str(d["polarization"]),
                ratio=round(float(d["ratio"]), 10),
                phi=round(float(d["phi"]), 10),
                sign=int(d["sign"]),
                e1=[round(float(v), 8) for v in d["e1"]],
                e2=[round(float(v), 8) for v in d["e2"]])


def static_hr(model):
    """(R, H/ndegen) of the undriven Wannier Hamiltonian."""
    R = np.asarray(model.Rlist, int)
    H = np.asarray(model.HR, complex)
    deg = np.asarray(model.ndegen, float)
    return R, H / deg[:, None, None]


def effective_hr_cached(model, drive, pmax, *, cache_dir=None,
                        max_bytes=1_500_000_000):
    """First-order van Vleck real-space ``H_eff(R)`` with optional disk cache.

    The expensive Peierls/Bessel Fourier components and the real-space
    convolution are evaluated once per (model, drive, pmax) and reused for
    every k grid.  With ``cache_dir`` the result is stored as
    ``eff_hr_<hash>.npz`` and reloaded when the key matches.
    """
    key = dict(model=_model_key(model), pmax=int(pmax),
               drive=_drive_key(drive))
    key_str = json.dumps(key, sort_keys=True)
    tag = hashlib.sha1(key_str.encode()).hexdigest()[:20]
    cache_path = (os.path.join(cache_dir, f"eff_hr_{tag}.npz")
                  if cache_dir else None)
    if cache_path and os.path.isfile(cache_path):
        try:
            z = np.load(cache_path, allow_pickle=False)
            stored = json.loads(str(z["key_json"]))
            if stored == key:
                return dict(R=np.asarray(z["R"], int),
                            H=np.asarray(z["H"], complex),
                            meta=json.loads(str(z["meta_json"])),
                            key=key, cached=True, cache_path=cache_path)
        except Exception:                                 # noqa: BLE001
            pass
    from ..drives.peierls import peierls_hr_components
    hr = peierls_hr_components(model, drive, pmax=int(pmax))
    R = np.asarray(hr["Rlist"], int)
    deg = hr["ndegen"]
    p_orders = sorted(hr["Hp_R"])
    Hp_R = np.stack([np.asarray(hr["Hp_R"][p], complex) for p in p_orders])
    T_p = (Hp_R / np.asarray(deg, float)[None, :, None, None]
           if deg is not None else Hp_R)
    comps = {int(p): T_p[i] for i, p in enumerate(p_orders)}
    R_out, T_eff = effective_real_space(R, comps, drive.hw,
                                        max_bytes=max_bytes)
    meta = dict(
        drive=drive.as_dict(), pmax=int(pmax),
        gmax=float(hr.get("gmax", 0.0)),
        truncation_residual=float(hr.get("truncation_residual", 0.0)),
        truncation_residual_actual=float(
            hr.get("truncation_residual_actual",
                   hr.get("truncation_residual", 0.0))),
        n_R_out=int(len(R_out)), n_R_in=int(len(R)),
        solver="first-order van Vleck real-space convolution",
        ndegen=1, units="eV")
    if cache_path:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(cache_path, R=np.asarray(R_out, int),
                 H=np.asarray(T_eff, complex),
                 key_json=np.asarray(key_str),
                 meta_json=np.asarray(json.dumps(meta)))
    return dict(R=np.asarray(R_out, int), H=np.asarray(T_eff, complex),
                meta=meta, key=key, cached=False, cache_path=cache_path)


# ------------------------------------------------------------------ k grids
def fractional_grid(n1, n2, n3=1, shift=(0.0, 0.0, 0.0)):
    """Uniform fractional k-point grid ``(i + shift)/n`` (Gamma-centred)."""
    n1, n2, n3 = int(n1), int(n2), int(n3)
    if n1 < 1 or n2 < 1 or n3 < 1:
        raise ValueError("grid dimensions must be >= 1")
    i1 = (np.arange(n1) + float(shift[0])) / n1
    i2 = (np.arange(n2) + float(shift[1])) / n2
    i3 = (np.arange(n3) + float(shift[2])) / n3
    K1, K2, K3 = np.meshgrid(i1, i2, i3, indexing="ij")
    return np.column_stack([K1.ravel(), K2.ravel(), K3.ravel()])


def evaluate_fourier_bands(R, H, kpts, *, chunk=64):
    """Energies at arbitrary k from real-space ``H(R)`` (chunked matmul)."""
    R = np.asarray(R, int)
    H = np.asarray(H, complex)
    kpts = np.atleast_2d(np.asarray(kpts, float))
    nR, nw = len(R), H.shape[1]
    Hf = H.reshape(nR, nw * nw)
    out = np.empty((len(kpts), nw))
    for start in range(0, len(kpts), int(chunk)):
        kc = kpts[start:start + int(chunk)]
        ph = np.exp(2j * np.pi * (kc @ R.T))
        Hk = (ph @ Hf).reshape(len(kc), nw, nw)
        Hk = 0.5 * (Hk + Hk.conj().transpose(0, 2, 1))
        out[start:start + len(kc)] = np.linalg.eigvalsh(Hk)
    return out


def gap_metrics(energies, nocc, kpts):
    """Direct/indirect gaps and band-edge positions of a set of k points."""
    e = np.asarray(energies, float)
    kpts = np.atleast_2d(np.asarray(kpts, float))
    nw = e.shape[1]
    if nocc is None:
        return dict(status="NEEDS_INPUT",
                    reason="num_electrons is not configured; occupied-band "
                           "count is undefined")
    nocc = int(nocc)
    if nocc <= 0 or nocc >= nw:
        return dict(status="FAIL",
                    reason=f"num_electrons={nocc} invalid for {nw} bands")
    v = e[:, nocc - 1]
    c = e[:, nocc]
    dg = c - v
    idg = int(np.argmin(dg))
    ivbm = int(np.argmax(v))
    icbm = int(np.argmin(c))
    direct = float(dg[idg])
    indirect = float(c[icbm] - v[ivbm])
    return dict(
        status="PASS",
        num_wann=int(nw), n_occupied=int(nocc), n_kpoints=int(len(kpts)),
        direct_gap_ev=direct, direct_gap_k=kpts[idg].tolist(),
        indirect_gap_ev=indirect,
        vbm_ev=float(v[ivbm]), vbm_k=kpts[ivbm].tolist(),
        cbm_ev=float(c[icbm]), cbm_k=kpts[icbm].tolist(),
        direct_gap_positive=bool(direct > 0.0),
        indirect_gap_positive=bool(indirect > 0.0),
        n_negative_direct_gaps=int(np.sum(dg < 0.0)),
        method=("min_k(E[nocc]-E[nocc-1]) and min_k E[nocc]-max_k E[nocc-1] "
                "on the sampled k set; energies are absolute (no shift)"))


# --------------------------------------------------------------- exact check
def _wrap_diff(a, b, hw):
    """a - b folded into (-hw/2, hw/2]."""
    return (float(a) - float(b) + 0.5 * hw) % hw - 0.5 * hw


def exact_point_check(model, drive, k, nocc, *, pmax=8, n_step=150,
                      m_sp=16, n_fields=4, sambe_n_harm=3,
                      thresholds: ValidityThresholds | None = None,
                      run_sambe=True) -> dict:
    """Exact (non-van-Vleck) Floquet cross-check of the direct gap at one k.

    Compares the van Vleck effective gap at ``k`` with the direct time
    evolution (states tracked from zero field by
    :func:`track_field_continuation`) and, optionally, an independent Sambe
    diagonalization.  The gap is read from the tracked Floquet states that
    continue static bands ``nocc`` / ``nocc-1`` (never from sorted folded
    quasienergies).  Photon-resonance diagnostics from the time-averaged
    Hamiltonian are attached.
    """
    from ..solvers.continuity import (track_field_continuation)
    from ..solvers.evolution import floquet_modes
    from ..solvers.sambe import sambe_modes

    th = thresholds or ValidityThresholds()
    k = np.asarray(k, float).reshape(3)
    nocc = int(nocc)
    nw = int(model.nw)
    hw = float(drive.hw)
    t0 = time.perf_counter()

    # static reference
    Hstat = np.asarray(model.Hk(k), complex)
    Hstat = 0.5 * (Hstat + Hstat.conj().T)
    e_static = np.linalg.eigvalsh(Hstat)
    static_gap = float(e_static[nocc] - e_static[nocc - 1])

    # van Vleck effective Hamiltonian at k (same formula as the grid)
    from ..drives.peierls import peierls_fourier_components
    hp = peierls_fourier_components(model, drive, k, pmax=int(pmax))
    Hvv = np.array(hp[0], complex)
    for p in range(1, int(pmax) + 1):
        if p in hp and -p in hp:
            Hvv += (hp[p] @ hp[-p] - hp[-p] @ hp[p]) / (p * hw)
    Hvv = 0.5 * (Hvv + Hvv.conj().T)
    e_vv = np.linalg.eigvalsh(Hvv)
    vv_gap = float(e_vv[nocc] - e_vv[nocc - 1])
    vv_herm = float(np.max(np.abs(Hvv - Hvv.conj().T)))

    # exact: tracked time evolution from zero field
    tr = track_field_continuation(
        model, drive, k, n_fields=n_fields, n_step=n_step, m_sp=m_sp,
        pmax=int(pmax), thresholds=th)
    eps_fold = tr["eps"]
    ebar = tr["Ebar"]
    exact_gap_folded = _wrap_diff(eps_fold[nocc], eps_fold[nocc - 1], hw)
    exact_gap_bar = float(ebar[nocc] - ebar[nocc - 1])
    exact_gap_unwrapped_diff = float(tr["eps_unwrapped"][nocc]
                                     - tr["eps_unwrapped"][nocc - 1])

    # independent Sambe cross-check
    sambe = None
    if run_sambe:
        try:
            nh = max(1, int(sambe_n_harm))
            sam = sambe_modes(model, drive, k, n_harm=nh,
                              pmax=max(int(pmax), 2 * nh))
            # spectrum agreement mod hw against untracked evolution modes
            fm = floquet_modes(model, drive, k, n_step=n_step, pmax=int(pmax))
            ev_eps = np.asarray(fm["eps_u"], float)
            sam_folded = np.sort(fold_quasiarr(sam["eigenvalues"], hw))
            mism = 0.0
            for e in ev_eps:
                d = np.abs(np.abs(_wrap_vec(e - sam_folded, hw)))
                mism = max(mism, float(np.min(d)))
            # Sambe edge states: eigenvalues closest (mod hw) to the tracked
            # folded quasienergies of the two gap-edge bands
            lam = np.asarray(sam["eigenvalues"], float)
            picks = []
            for b in (nocc - 1, nocc):
                d = np.abs(_wrap_vec(eps_fold[b] - lam, hw))
                picks.append(float(lam[int(np.argmin(d))]))
            sambe_gap = _wrap_diff(picks[1], picks[0], hw)
            sambe = dict(
                n_harm=nh, pmax=int(sam["pmax"]), dim=int(sam["dim"]),
                pmax_sufficient=bool(sam["pmax_sufficient"]),
                max_quasienergy_mismatch_vs_evolution_ev=mism,
                gap_wrapped_ev=float(sambe_gap),
                gap_method=("difference of the two Sambe eigenvalues nearest "
                            "mod hw to the tracked evolution quasienergies "
                            "of bands nocc-1 and nocc"),
                eigenvalues_used={"band_nocc": picks[1],
                                  "band_nocc_m1": picks[0]},
                note="Sambe and evolution are independent solvers")
        except Exception as exc:                          # noqa: BLE001
            sambe = dict(status="BLOCKED", reason=str(exc))

    # photon resonance diagnostics (time-averaged Hamiltonian eigenbasis)
    try:
        res = photon_resonance_diagnostics(
            model, drive, k, n_occ=nocc, thresholds=th, pmax=int(pmax))
    except Exception as exc:                              # noqa: BLE001
        res = dict(status="BLOCKED", reason=str(exc))

    delta_vv_folded = float(vv_gap - exact_gap_folded)
    delta_vv_bar = float(vv_gap - exact_gap_bar)
    reasons = []
    status = "OK"
    if tr["status"] != "OK":
        status = "BAND_TRACKING_AMBIGUOUS"
        reasons.append("Floquet state tracking ambiguous (bands "
                       + ",".join(str(b) for b in tr["ambiguous_bands"]) + ")")
    if res.get("n_strong_resonance_channels", 0):
        status = "VV_UNRELIABLE" if status == "OK" else status
        reasons.append("strong photon resonance present: the van Vleck gap "
                       "cannot be trusted")
    if abs(delta_vv_folded) > max(0.05, 0.25 * abs(exact_gap_folded)):
        status = "VV_UNRELIABLE" if status == "OK" else status
        reasons.append("van Vleck and exact Floquet gaps differ by "
                       f"{delta_vv_folded * 1000:.1f} meV")
    gap_resolved = bool(abs(exact_gap_folded) > NUMERICAL_RESOLUTION_EV)
    if not gap_resolved:
        reasons.append("gap is comparable to the numerical resolution "
                       f"({NUMERICAL_RESOLUTION_EV * 1000:.1f} meV); not "
                       "reliably resolved")
    return dict(
        k=k.tolist(), hw=hw, gamma=float(drive.gamma), n_occ=nocc,
        static=dict(eigenvalues_near_gap={
            "vbm": float(e_static[nocc - 1]), "cbm": float(e_static[nocc])},
            direct_gap_ev=static_gap),
        van_vleck=dict(direct_gap_ev=vv_gap,
                       vbm=float(e_vv[nocc - 1]), cbm=float(e_vv[nocc]),
                       hermiticity_residual_ev=vv_herm, pmax=int(pmax)),
        exact=dict(
            gap_folded_ev=float(exact_gap_folded),
            gap_mean_energy_ev=float(exact_gap_bar),
            gap_unwrapped_difference_ev=float(exact_gap_unwrapped_diff),
            eps_folded_edge=[float(eps_fold[nocc - 1]),
                             float(eps_fold[nocc])],
            Ebar_edge=[float(ebar[nocc - 1]), float(ebar[nocc])],
            tracking_status=tr["status"],
            tracking_ambiguous_bands=tr["ambiguous_bands"],
            tracking_confidence_edge=[float(tr["confidence"][nocc - 1]),
                                      float(tr["confidence"][nocc])],
            n_fields=int(n_fields), n_step=int(n_step), pmax=int(pmax),
            photon_labels_edge=[tr["photon"]["labels"][nocc - 1],
                                tr["photon"]["labels"][nocc]]
            if tr["photon"].get("labels") is not None else None,
            gap_convention=("folded quasienergy difference of tracked bands "
                            "nocc-1 and nocc wrapped into (-hw/2, hw/2]; "
                            "mean-energy difference Ebar also reported")),
        sambe=sambe,
        photon_resonance=res,
        difference=dict(
            vv_minus_exact_folded_ev=delta_vv_folded,
            vv_minus_exact_mean_energy_ev=delta_vv_bar),
        gap_resolved_above_numerical_resolution=gap_resolved,
        numerical_resolution_ev=NUMERICAL_RESOLUTION_EV,
        status=status, reasons=reasons,
        elapsed_s=float(time.perf_counter() - t0),
        note=("van Vleck validity is judged against the exact Floquet "
              "solutions at this k point; a direct gap below the numerical "
              "resolution is not a verified gap"))


def fold_quasiarr(values, hw):
    v = np.asarray(values, float)
    return (v + hw / 2) % hw - hw / 2


def _wrap_vec(d, hw):
    return (np.asarray(d, float) + hw / 2) % hw - hw / 2


# ----------------------------------------------------------- tiered grid scan
def _local_patch(center, dk, n):
    """(2*?) local square patch of n x n points around center in fractional k."""
    c = np.asarray(center, float).reshape(3)
    n = int(n)
    ax = (np.arange(n) - (n - 1) / 2.0) * float(dk)
    K1, K2 = np.meshgrid(ax, ax, indexing="ij")
    pts = c[None, :].repeat(n * n, axis=0)
    pts[:, 0] += K1.ravel()
    pts[:, 1] += K2.ravel()
    return pts


def tiered_grid_scan(R, H, nocc, *, grids=DEFAULT_GRIDS,
                     candidate_gap_ev=0.05, converged_ev=1.0e-3,
                     n_refine_centers=3, local_n=11, refinement_rounds=2,
                     static_R=None, static_H=None) -> dict:
    """Coarse-to-fine k-grid gap scan with local adaptive refinement.

    Uses the cached real-space Hamiltonian ``(R, H)`` for all grids.  The
    local refinement zooms around the ``n_refine_centers`` best direct-gap
    grid points; it does not alter the full-grid numbers (both are reported).
    """
    grids = [int(g) for g in grids]
    rows = []
    static_rows = []
    best_k = None
    best_direct = None
    finest = None
    for n in grids:
        kpts = fractional_grid(n, n)
        e = evaluate_fourier_bands(R, H, kpts)
        gm = gap_metrics(e, nocc, kpts)
        rows.append(dict(grid=[n, n, 1],
                         **{k: gm[k] for k in gm if k != "method"}))
        if static_R is not None and static_H is not None:
            es = evaluate_fourier_bands(static_R, static_H, kpts)
            sm = gap_metrics(es, nocc, kpts)
            static_rows.append(dict(
                grid=[n, n, 1],
                **{k: sm[k] for k in sm if k != "method"}))
        finest = (n, kpts, e, gm)
        if gm["status"] != "PASS":
            return dict(status="NEEDS_INPUT", reason=gm.get("reason"),
                        grids=rows)
    # grid convergence between successive full grids
    conv = []
    for i in range(1, len(rows)):
        prev, cur = rows[i - 1], rows[i]
        d_direct = abs(cur["direct_gap_ev"] - prev["direct_gap_ev"])
        d_indirect = abs(cur["indirect_gap_ev"] - prev["indirect_gap_ev"])
        conv.append(dict(
            from_grid=prev["grid"][0], to_grid=cur["grid"][0],
            direct_gap_change_ev=float(d_direct),
            indirect_gap_change_ev=float(d_indirect),
            converged=bool(d_direct <= converged_ev
                           and d_indirect <= converged_ev)))
    n_fine, k_fine, e_fine, gm_fine = finest
    dk = 1.0 / float(n_fine)
    # candidate centres = best distinct direct-gap grid points
    dg = e_fine[:, nocc] - e_fine[:, nocc - 1]
    order = np.argsort(dg)
    centers = []
    for idx in order:
        if len(centers) >= int(n_refine_centers):
            break
        kk = k_fine[idx]
        if any(np.linalg.norm(kk - c) < 1.5 * dk for c in centers):
            continue
        centers.append(kk)
    refine = []
    for c in centers:
        center = np.asarray(c, float)
        dk_cur = dk
        for rnd in range(max(0, int(refinement_rounds))):
            pts = _local_patch(center, dk_cur, local_n)
            pts[:, :2] = (pts[:, :2] + 0.5) % 1.0 - 0.5
            ep = evaluate_fourier_bands(R, H, pts)
            gp = gap_metrics(ep, nocc, pts)
            center = np.asarray(gp["direct_gap_k"], float)
            dk_cur = dk_cur * 2.0 / max(1, int(local_n) - 1) * 1.5
            refine.append(dict(round=rnd + 1, center_final=center.tolist(),
                               patch=[local_n, local_n],
                               patch_step=float(dk_cur),
                               status=gp["status"],
                               direct_gap_ev=gp.get("direct_gap_ev"),
                               indirect_gap_ev=gp.get("indirect_gap_ev"),
                               vbm_ev=gp.get("vbm_ev"),
                               cbm_ev=gp.get("cbm_ev")))
    # refined best direct gap: compare full-grid and patch values
    full_min = dict(k=gm_fine["direct_gap_k"],
                    direct_gap_ev=gm_fine["direct_gap_ev"])
    patch_vals = [r for r in refine if r.get("direct_gap_ev") is not None]
    if patch_vals:
        best_patch = min(patch_vals, key=lambda r: r["direct_gap_ev"])
        refined_min = dict(k=best_patch["center_final"],
                           direct_gap_ev=float(best_patch["direct_gap_ev"]),
                           patch_step=best_patch["patch_step"])
    else:
        refined_min = None
    candidates = []
    for idx in order:
        if dg[idx] > float(candidate_gap_ev):
            break
        candidates.append(dict(
            k=k_fine[idx].tolist(),
            direct_gap_ev=float(dg[idx]),
            indirect_context=dict(vbm_ev=float(e_fine[idx, nocc - 1]),
                                  cbm_ev=float(e_fine[idx, nocc]))))
        if len(candidates) >= 400:
            break
    # static comparison on each grid (if supplied); finest grid is the
    # reference static gap reported at the top level
    static = static_rows[-1] if static_rows else None
    best_full = np.asarray(gm_fine["direct_gap_k"], float)
    if refined_min is not None and refined_min["direct_gap_ev"] <= \
            gm_fine["direct_gap_ev"]:
        best_k, best_direct = refined_min["k"], refined_min["direct_gap_ev"]
    else:
        best_k, best_direct = list(best_full), gm_fine["direct_gap_ev"]
    converged_final = (conv[-1]["converged"] if conv else False)
    return dict(
        status="PASS",
        grids=rows,
        grid_convergence=conv,
        finest_grid=finest[0],
        finest=dict(gm_fine),
        local_refinement=refine,
        refined_min_gap=refined_min,
        global_min_direct_gap=dict(
            k=[float(v) for v in best_k],
            gap_ev=float(best_direct),
            source=("local refinement" if refined_min is not None and
                    refined_min["direct_gap_ev"] <= gm_fine["direct_gap_ev"]
                    else "finest full grid")),
        candidates=dict(
            threshold_ev=float(candidate_gap_ev),
            n_points=len(candidates),
            points=candidates[:200],
            truncated=bool(len(candidates) > 200)),
        static_on_finest_grid=static,
        static_grids=static_rows,
        static_gap=static,
        converged=bool(converged_final),
        convergence_tolerance_ev=float(converged_ev),
        numerical_resolution_ev=NUMERICAL_RESOLUTION_EV,
        topology_status=("NOT_EVALUATED: band topology / Chern numbers are "
                         "left to downstream WannierTools calculations"))


# --------------------------------------------------------- polarization list
def describe_polarizations(drive, ellipticities=(0.25, 0.5, 0.75, 1.0),
                           include_linear=True, include_circular=True):
    """Build drive variants at the same amplitude for polarization comparison.

    ``gamma``/``A0`` (hence the single-axis amplitude) is held fixed; only
    the polarization state changes.  Elliptical variants use ``polarization
    = "elliptical"``, ``ratio = ellipticity`` and ``phi = pi/2``.
    """
    out = []
    a_ref = drive.a_ref
    if include_circular:
        for sgn, lab in ((+1, "circular+"), (-1, "circular-")):
            if drive.gamma == 0 and drive.amplitude is not None:
                drv = Drive(hw=drive.hw, gamma=0.0, a_ref=a_ref,
                            polarization="circular", sign=sgn,
                            amplitude=drive.amplitude)
            else:
                drv = Drive(hw=drive.hw, gamma=drive.gamma, a_ref=a_ref,
                            polarization="circular", sign=sgn)
            out.append(dict(label=lab, polarization="circular",
                            ellipticity=1.0, sign=int(sgn), drive=drv))
    if include_linear:
        if drive.gamma == 0 and drive.amplitude is not None:
            drv = Drive(hw=drive.hw, gamma=0.0, a_ref=a_ref,
                        polarization="linear", amplitude=drive.amplitude)
        else:
            drv = Drive(hw=drive.hw, gamma=drive.gamma, a_ref=a_ref,
                        polarization="linear")
        out.append(dict(label="linear", polarization="linear",
                        ellipticity=0.0, sign=+1, drive=drv))
    for eps in ellipticities:
        eps = float(eps)
        if drive.gamma == 0 and drive.amplitude is not None:
            drv = Drive(hw=drive.hw, gamma=0.0, a_ref=a_ref,
                        polarization="elliptical", ellipticity=eps,
                        phi=0.5 * np.pi, sign=+1,
                        amplitude=drive.amplitude)
        else:
            drv = Drive(hw=drive.hw, gamma=drive.gamma, a_ref=a_ref,
                        polarization="elliptical", ellipticity=eps,
                        phi=0.5 * np.pi, sign=+1)
        out.append(dict(label=f"elliptical_{eps:g}",
                        polarization="elliptical", ellipticity=eps,
                        sign=+1, drive=drv))
    return out


# ---------------------------------------------------------------- top level
def _write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def run_field_gap_scan(cfg, model, outdir, *, grids=DEFAULT_GRIDS,
                       drive=None, polarizations=None, do_exact=True,
                       exact_points=None, n_exact_candidates=2,
                       exact_n_harm=3, exact_n_step=None,
                       exact_n_fields=4, pmax=None, candidate_gap_ev=0.05,
                       converged_ev=1.0e-3, n_refine_centers=3,
                       local_n=11, refinement_rounds=2, cache_dir=None,
                       ellipticities=(0.25, 0.5, 0.75, 1.0),
                       max_bytes=1_500_000_000, thresholds=None) -> dict:
    """Run the tiered gap scan + exact cross-checks + polarization comparison.

    Parameters mirror the CLI/input-file options.  ``drive`` overrides
    ``cfg['drive']``; ``polarizations`` may be a list of labels from
    :func:`describe_polarizations` (default: scan circular +/-, linear and
    elliptical variants; pass ``["configured"]`` to evaluate only the drive
    in ``cfg['drive']``).
    """
    t0 = time.perf_counter()
    from ..drives.peierls import drive_from_cfg
    th = thresholds or ValidityThresholds()
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=True)
    num = cfg.get("numerics") or {}
    pmax = int(pmax if pmax is not None else num.get("pmax", 5))
    n_step = int(exact_n_step if exact_n_step is not None
                 else num.get("n_step", 150))
    m_sp = int(num.get("m_sp", 16))
    nocc = cfg.get("num_electrons")
    name = cfg.get("name", "material")
    if nocc is None:
        raise ValueError("field_gap_scan requires num_electrons in the config")
    nocc = int(nocc)
    if drive is None:
        drive = drive_from_cfg(cfg, model)
    # static reference on the finest grid
    sR, sH = static_hr(model)

    if polarizations is None or polarizations == "auto":
        variants = describe_polarizations(drive, ellipticities=ellipticities)
    elif polarizations == ["configured"] or polarizations == "configured":
        variants = [dict(label=f"configured_{drive.polarization}",
                         polarization=drive.polarization,
                         ellipticity=float(drive.ratio),
                         sign=int(drive.sign), drive=drive)]
    else:
        pool = {v["label"]: v for v in describe_polarizations(
            drive, ellipticities=ellipticities)}
        variants = []
        for lab in polarizations:
            if lab not in pool:
                raise ValueError(f"unknown polarization variant {lab!r}; "
                                 f"known: {sorted(pool)}")
            variants.append(pool[lab])

    variant_reports = []
    scan_rows = []
    cand_rows = []
    exact_all = []
    technical = True
    for var in variants:
        drv = var["drive"]
        eff = effective_hr_cached(model, drv, pmax, cache_dir=cache_dir,
                                  max_bytes=max_bytes)
        scan = tiered_grid_scan(
            eff["R"], eff["H"], nocc, grids=grids,
            candidate_gap_ev=candidate_gap_ev, converged_ev=converged_ev,
            n_refine_centers=n_refine_centers, local_n=local_n,
            refinement_rounds=refinement_rounds,
            static_R=sR, static_H=sH)
        if scan.get("status") != "PASS":
            technical = False
        # exact checks at key points
        exact_rows = []
        if do_exact and scan.get("status") == "PASS":
            pts = []
            if exact_points is not None:
                for p in exact_points:
                    if isinstance(p, dict):
                        pts.append((str(p.get("label", "")),
                                    np.asarray(p["k"], float)))
                    else:
                        pts.append(("", np.asarray(p, float)))
            else:
                kp = cfg.get("kpath") or []
                for lab, kk in kp:
                    pts.append((str(lab), np.asarray(kk, float)))
                if not any(abs(k[1] - 0.5) < 1e-9 and abs(k[0]) < 1e-9
                           for _, k in pts):
                    pts.append(("Y", np.array([0.0, 0.5, 0.0])))
            if scan.get("refined_min_gap"):
                pts.append(("min_direct_gap",
                            np.asarray(scan["refined_min_gap"]["k"], float)))
            else:
                pts.append(("min_direct_gap",
                            np.asarray(
                                scan["global_min_direct_gap"]["k"], float)))
            fm = scan.get("finest", {})
            for lab, key in (("vbm", "vbm_k"), ("cbm", "cbm_k")):
                if fm.get(key) is not None:
                    pts.append((f"effective_{lab}", np.asarray(fm[key], float)))
            for c in (scan.get("candidates", {}).get("points") or [])[
                    :max(0, int(n_exact_candidates))]:
                kk = np.asarray(c["k"], float)
                if any(np.linalg.norm(kk - q) < 1e-9 for _, q in pts):
                    continue
                pts.append(("candidate", kk))
            # de-duplicate k points, keep labels
            uniq, seen = [], []
            for lab, kk in pts:
                if any(np.linalg.norm(kk - q) < 1e-9 for q in seen):
                    continue
                seen.append(kk)
                uniq.append((lab, kk))
            for lab, kk in uniq:
                ex = exact_point_check(
                    model, drv, kk, nocc, pmax=pmax, n_step=n_step,
                    m_sp=m_sp, n_fields=exact_n_fields,
                    sambe_n_harm=exact_n_harm, thresholds=th)
                ex["label"] = lab
                ex["polarization_variant"] = var["label"]
                exact_rows.append(ex)
                exact_all.append(ex)
        var_rep = dict(
            label=var["label"], polarization=var["polarization"],
            ellipticity=float(var["ellipticity"]), sign=int(var["sign"]),
            drive=drv.as_dict(),
            effective_hr=dict(
                n_R_out=int(len(eff["R"])), cached=bool(eff["cached"]),
                gmax=eff["meta"].get("gmax"),
                truncation_residual=eff["meta"].get(
                    "truncation_residual_actual"),
                pmax=int(pmax)),
            scan=scan, exact_checks=exact_rows)
        variant_reports.append(var_rep)
        # summary CSV rows
        for g in scan.get("grids", []):
            scan_rows.append(dict(
                variant=var["label"], polarization=var["polarization"],
                ellipticity=float(var["ellipticity"]), sign=int(var["sign"]),
                hw=float(drv.hw), gamma=float(drv.gamma),
                E_peak_Vnm=float(drv.e_peak), grid=int(g["grid"][0]),
                direct_gap_ev=g.get("direct_gap_ev"),
                direct_gap_k=" ".join(f"{v:.6f}"
                                      for v in g.get("direct_gap_k", [])),
                indirect_gap_ev=g.get("indirect_gap_ev"),
                vbm_ev=g.get("vbm_ev"),
                vbm_k=" ".join(f"{v:.6f}" for v in g.get("vbm_k", [])),
                cbm_ev=g.get("cbm_ev"),
                cbm_k=" ".join(f"{v:.6f}" for v in g.get("cbm_k", [])),
                n_negative_direct_gaps=g.get("n_negative_direct_gaps")))
        for c in (scan.get("candidates", {}).get("points") or []):
            cand_rows.append(dict(
                variant=var["label"], grid=int(scan["finest_grid"]),
                k=" ".join(f"{v:.6f}" for v in c["k"]),
                direct_gap_ev=c["direct_gap_ev"],
                vbm_local_ev=c["indirect_context"]["vbm_ev"],
                cbm_local_ev=c["indirect_context"]["cbm_ev"]))

    # ---- physics status summary -----------------------------------------
    ex_status = [e["status"] for e in exact_all]
    if not exact_all:
        phys_status = "NOT_VALIDATED"
        phys_desc = "exact Floquet cross-checks were not run"
    elif any(s == "BAND_TRACKING_AMBIGUOUS" for s in ex_status):
        phys_status = "NOT_VALIDATED"
        phys_desc = "state tracking ambiguous at one or more exact points"
    elif any(s == "VV_UNRELIABLE" for s in ex_status):
        phys_status = "NOT_VALIDATED"
        phys_desc = ("van Vleck and exact Floquet results disagree (or a "
                     "strong photon resonance exists) at one or more points")
    else:
        phys_status = "VALIDATED_NONRESONANT"
        phys_desc = ("exact Floquet cross-checks at all key points agree "
                     "with the van Vleck effective gaps")
    resolution_warn = []
    for e in exact_all:
        if not e.get("gap_resolved_above_numerical_resolution", True):
            resolution_warn.append(dict(
                variant=e.get("polarization_variant"), label=e.get("label"),
                k=e["k"],
                gap_folded_ev=e["exact"]["gap_folded_ev"]))
    if resolution_warn:
        phys_status = "NOT_VALIDATED"
        phys_desc += ("; at least one gap is comparable to the numerical "
                      "resolution (1 meV) and is not reliably resolved")

    static_ref = variant_reports[0]["scan"].get("static_gap") if \
        variant_reports else None
    report = dict(
        schema="floquet_soc.field_gap_scan/1",
        material=name, generated_utc=datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        model=dict(num_wann=int(model.nw), n_occupied=nocc,
                   occupation_rule=("num_electrons used directly as the "
                                    "number of occupied spinor bands (no "
                                    "division by two, no manual band "
                                    "removal/shift, no Fermi tuning)"),
                   lattice=np.asarray(model.lattice, float).tolist(),
                   pmax=int(pmax)),
        static_gap=static_ref,
        static_grid_convergence=(variant_reports[0]["scan"].get(
            "static_grids") if variant_reports else None),
        scan_settings=dict(
            grids=[int(g) for g in grids], candidate_gap_ev=float(
                candidate_gap_ev), convergence_tolerance_ev=float(
                converged_ev), n_refine_centers=int(n_refine_centers),
            local_n=int(local_n), refinement_rounds=int(refinement_rounds),
            do_exact=bool(do_exact), exact_n_harm=int(exact_n_harm),
            exact_n_step=int(n_step), exact_n_fields=int(exact_n_fields),
            numerical_resolution_ev=NUMERICAL_RESOLUTION_EV,
            amplitude_convention=("all polarization variants keep the "
                                  "single-axis amplitude gamma/A0 of the "
                                  "configured drive fixed")),
        variants=variant_reports,
        exact_checks=exact_all,
        physics_status=phys_status,
        physics_description=phys_desc,
        unresolved_gaps_near_numerical_resolution=resolution_warn,
        thresholds=th.to_dict(),
        topology_status=("NOT_EVALUATED: band topology / Chern numbers / "
                         "edge states are not computed by this package"),
        elapsed_s=float(time.perf_counter() - t0))
    with open(os.path.join(outdir, "gap_report.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=_jdef)
    scan_fields = ["variant", "polarization", "ellipticity", "sign", "hw",
                   "gamma", "E_peak_Vnm", "grid", "direct_gap_ev",
                   "direct_gap_k", "indirect_gap_ev", "vbm_ev", "vbm_k",
                   "cbm_ev", "cbm_k", "n_negative_direct_gaps"]
    _write_csv(os.path.join(outdir, "field_scan.csv"), scan_rows,
               scan_fields)
    _write_csv(os.path.join(outdir, "candidate_points.csv"), cand_rows,
               ["variant", "grid", "k", "direct_gap_ev", "vbm_local_ev",
                "cbm_local_ev"])
    conv = dict(
        schema="floquet_soc.field_scan_convergence/1",
        tolerance_ev=float(converged_ev),
        grids=[int(g) for g in grids],
        per_variant={v["label"]: dict(
            grid_convergence=v["scan"].get("grid_convergence"),
            converged=v["scan"].get("converged"),
            global_min_direct_gap=v["scan"].get("global_min_direct_gap"),
            exact_vs_van_vleck=[
                dict(label=e["label"], k=e["k"],
                     vv_minus_exact_ev=e["difference"][
                         "vv_minus_exact_folded_ev"],
                     status=e["status"]) for e in v["exact_checks"]])
            for v in variant_reports},
        note=("grid convergence concerns k-mesh sampling of the effective "
              "model; agreement of van Vleck with exact Floquet solutions "
              "is reported separately in gap_report.json"))
    with open(os.path.join(outdir, "convergence.json"), "w",
              encoding="utf-8") as fh:
        json.dump(conv, fh, indent=2, ensure_ascii=False, default=_jdef)
    val = dict(
        schema="floquet_soc.field_scan_validation/1",
        status="PASS" if technical else "FAIL",
        label="technical execution (files written, no solver failure)",
        physics_status=phys_status,
        physics_description=phys_desc,
        physics_reliable=bool(phys_status == "VALIDATED_NONRESONANT"),
        topology_status=report["topology_status"],
        numerical_resolution_ev=NUMERICAL_RESOLUTION_EV,
        outputs=["gap_report.json", "field_scan.csv", "candidate_points.csv",
                 "convergence.json", "validation.json", "scan_config.json"],
        note=("technical status and physics reliability are independent; "
              "NOT_VALIDATED never blocks writing the diagnostic files"))
    with open(os.path.join(outdir, "validation.json"), "w",
              encoding="utf-8") as fh:
        json.dump(val, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(outdir, "scan_config.json"), "w",
              encoding="utf-8") as fh:
        json.dump(dict(material=name, grids=[int(g) for g in grids],
                       drive=drive.as_dict(), pmax=int(pmax),
                       variants=[v["label"] for v in variants],
                       thresholds=th.to_dict()),
                  fh, indent=2, ensure_ascii=False, default=_jdef)
    return report


def _jdef(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (complex,)):
        return dict(re=o.real, im=o.imag)
    return str(o)
