# -*- coding: utf-8 -*-
"""Self-describing band-data container for v0.4.0 (no column guessing).

A :class:`BandData` carries energies, the k-path distance in Å⁻¹, fractional
k-points, lattice, high-symmetry node indices/labels, energy unit and the
energy reference used for display.  It is the single input to every plotting
entry point and is stored as NPZ with JSON metadata (and, for compatibility,
as a strictly headered DAT table).

Supported legacy DAT headers (v0.3.2):

* ``# columns: ik kdist kx_fx ky_fx kz_fx E_1_eV ...`` (dressed_export)
* ``# bands (...): x kx ky kz E1..En (eV)`` (run_input / cmd_plot)

In both cases the number of bands and the column meaning are read from the
header, never guessed from the array width.  A headerless table is rejected.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import numpy as np

from .geometry import kpath_distance, sym_positions_from_nodes

ENERGY_REFERENCES = ("fermi", "vbm", "absolute", "custom")


class BandDataError(ValueError):
    """A band table lacks required metadata or is malformed."""


@dataclass
class BandData:
    """One set of eigenvalues along one k-path, with full metadata."""

    x: np.ndarray                       # (nk,) distance in Å⁻¹
    energies: np.ndarray                # (nk, nbands) in eV, absolute
    kpts: np.ndarray | None = None      # (nk, 3) fractional
    labels: list[str] = field(default_factory=list)
    node_indices: list[int] = field(default_factory=list)
    lattice: np.ndarray | None = None   # (3, 3) Å
    energy_unit: str = "eV"
    x_unit: str = "1/Angstrom"
    energy_reference: str = "absolute"
    e_ref: float = 0.0                  # value subtracted before display
    name: str = ""
    note: str = ""
    source_format: str = "memory"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.x = np.asarray(self.x, float)
        self.energies = np.asarray(self.energies, float)
        if self.x.ndim != 1 or self.energies.ndim != 2:
            raise BandDataError("x must be 1D and energies must be 2D")
        if len(self.x) != self.energies.shape[0]:
            raise BandDataError("x and energies have inconsistent k-point count")
        if self.kpts is not None:
            self.kpts = np.asarray(self.kpts, float)
            if self.kpts.shape != (len(self.x), 3):
                raise BandDataError("kpts must have shape (nk, 3)")
        if self.lattice is not None:
            self.lattice = np.asarray(self.lattice, float)
            if self.lattice.shape != (3, 3):
                raise BandDataError("lattice must have shape (3, 3)")
        if self.energy_reference not in ENERGY_REFERENCES:
            raise BandDataError(
                f"unknown energy_reference {self.energy_reference!r}; "
                f"expected one of {ENERGY_REFERENCES}")
        if self.energy_unit != "eV":
            raise BandDataError(f"unsupported energy_unit {self.energy_unit!r}")

    @property
    def nk(self) -> int:
        return len(self.x)

    @property
    def n_bands(self) -> int:
        return self.energies.shape[1]

    @property
    def node_positions(self) -> np.ndarray:
        return sym_positions_from_nodes(self.x, self.node_indices)

    def shifted(self) -> np.ndarray:
        """Display energies relative to ``e_ref`` (never mutates ``energies``)."""
        return self.energies - self.e_ref

    def with_reference(self, energy_reference, e_ref=None, fermi_ev=None,
                       vbm_ev=None, custom_ev=None, n_occ=None) -> "BandData":
        """Return a copy with a consistent energy reference for display."""
        if e_ref is None and energy_reference != self.energy_reference:
            e_ref = None
        elif e_ref is None:
            e_ref = self.e_ref
        ref, val = resolve_energy_reference(
            energy_reference, e_ref=e_ref, fermi_ev=fermi_ev,
            vbm_ev=vbm_ev, custom_ev=custom_ev, data=self, n_occ=n_occ)
        return BandData(
            x=self.x.copy(), energies=self.energies.copy(),
            kpts=None if self.kpts is None else self.kpts.copy(),
            labels=list(self.labels), node_indices=list(self.node_indices),
            lattice=None if self.lattice is None else self.lattice.copy(),
            energy_unit=self.energy_unit, x_unit=self.x_unit,
            energy_reference=ref, e_ref=float(val),
            name=self.name, note=self.note,
            source_format=self.source_format,
            metadata=dict(self.metadata, e_ref_ev=float(val),
                          energy_reference=ref))

    def meta_dict(self) -> dict:
        """JSON-serialisable metadata dictionary."""
        return dict(
            name=self.name, note=self.note, labels=list(self.labels),
            node_indices=[int(i) for i in self.node_indices],
            energy_unit=self.energy_unit, x_unit=self.x_unit,
            energy_reference=self.energy_reference, e_ref_ev=float(self.e_ref),
            nk=int(self.nk), num_bands=int(self.n_bands),
            lattice_rows_angstrom=(None if self.lattice is None
                                   else self.lattice.tolist()),
            source_format=self.source_format, metadata=self.metadata)

    def save_npz(self, path) -> str:
        path = os.fspath(path)
        if not path.endswith(".npz"):
            path += ".npz"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = dict(x=self.x, energies=self.energies,
                       metadata_json=json.dumps(self.meta_dict()))
        if self.kpts is not None:
            payload["kpts"] = self.kpts
        if self.lattice is not None:
            payload["lattice"] = self.lattice
        np.savez_compressed(path, **payload)
        return path

    @classmethod
    def load_npz(cls, path) -> "BandData":
        with np.load(path, allow_pickle=False) as npz:
            meta = json.loads(str(npz["metadata_json"]))
            return cls(
                x=np.asarray(npz["x"], float),
                energies=np.asarray(npz["energies"], float),
                kpts=(None if "kpts" not in npz
                      else np.asarray(npz["kpts"], float)),
                labels=list(meta.get("labels") or []),
                node_indices=list(meta.get("node_indices") or []),
                lattice=(None if "lattice" not in npz
                         else np.asarray(npz["lattice"], float)),
                energy_unit=meta.get("energy_unit", "eV"),
                x_unit=meta.get("x_unit", "1/Angstrom"),
                energy_reference=meta.get("energy_reference", "absolute"),
                e_ref=float(meta.get("e_ref_ev", 0.0)),
                name=meta.get("name", ""), note=meta.get("note", ""),
                source_format=meta.get("source_format", "npz"),
                metadata=dict(meta.get("metadata") or {}))

    def save_dat(self, path) -> str:
        """Write a strictly headered DAT table (v0.4 format)."""
        path = os.fspath(path)
        if not path.endswith(".dat"):
            path += ".dat"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        cols = ["ik", "kdist_inv_ang", "kx_fx", "ky_fx", "kz_fx"]
        cols += [f"E{i + 1}_eV" for i in range(self.n_bands)]
        meta = self.meta_dict()
        lines = [
            "# format: floquet_soc-band-v0.4",
            f"# columns: {' '.join(cols)}",
            f"# num_bands: {self.n_bands}",
            f"# energy_unit: {self.energy_unit}",
            f"# energy_reference: {self.energy_reference}",
            f"# e_ref_ev: {self.e_ref:.12e}",
            "# k fractional (crystal); kdist in 1/Angstrom; energies absolute eV",
            f"# nk: {self.nk}  num_wann: {self.n_bands}",
            "# labels: " + " ".join(self.labels),
            "# node_indices: " + " ".join(str(i) for i in self.node_indices),
        ]
        if self.lattice is not None:
            lines.append("# lattice_rows_angstrom: "
                         + json.dumps(self.lattice.tolist()))
        if self.note:
            lines.append("# note: " + str(self.note))
        lines.append("# metadata_json: " + json.dumps(meta))
        k = self.kpts if self.kpts is not None else np.zeros((self.nk, 3))
        with open(path, "w", encoding="utf-8") as handle:
            for line in lines:
                handle.write(line + "\n")
            for i in range(self.nk):
                vals = " ".join(f"{v:.12e}" for v in self.energies[i])
                handle.write(
                    f"{i} {self.x[i]:.12e} {k[i, 0]:.10f} {k[i, 1]:.10f} "
                    f"{k[i, 2]:.10f} {vals}\n")
        return path

    @classmethod
    def load_dat(cls, path) -> "BandData":
        """Parse a headered v0.4 or v0.3.2 DAT table; never guess columns."""
        with open(path, encoding="utf-8-sig") as handle:
            lines = handle.readlines()
        headers = [ln[1:].strip() for ln in lines if ln.lstrip().startswith("#")]
        body = [ln.strip() for ln in lines
                if ln.strip() and not ln.lstrip().startswith("#")]
        if not headers:
            raise BandDataError(
                f"{path}: band table has no '# columns:' / '# bands:' header; "
                "refusing to guess column layout")
        if not body:
            raise BandDataError(f"{path}: band table has no data rows")

        def _h(key, default=None):
            for line in headers:
                if line.startswith(key + ":"):
                    return line.split(":", 1)[1].strip()
            return default

        col_line = _h("columns")
        meta_json = _h("metadata_json")
        legacy = next((ln for ln in headers
                       if ln.startswith("bands") and "E1..En" in ln), None)
        if col_line is not None:
            cols = col_line.split()
            if len(cols) < 6:
                raise BandDataError(
                    f"{path}: invalid '# columns:' header {col_line!r}")
            energy_idx = [i for i, c in enumerate(cols)
                          if c.startswith("E") and c.endswith("_eV")]
            expected_idx = list(range(5, 5 + len(energy_idx)))
            if not energy_idx or energy_idx != expected_idx:
                raise BandDataError(
                    f"{path}: energy columns E1_eV..En_eV must directly "
                    f"follow the 5 k columns in '# columns:', got {col_line!r}")
            x_col = cols.index("kdist_inv_ang") if "kdist_inv_ang" in cols else 1
            n_expected = len(cols)
            nbands = len(energy_idx)
            source = (_h("format") or "floquet_soc-band-v0.4")
            start_data = energy_idx[0]
        elif legacy is not None:
            # v0.3.2 run_input / cmd_plot: "x kx ky kz E1..En (eV)"
            match = re.search(r"E1\.\.En\s*\(eV\)", legacy)
            if match is None:
                raise BandDataError(
                    f"{path}: unsupported legacy header {legacy!r}; "
                    "expected '# bands (...): x kx ky kz E1..En (eV)'")
            x_col, start_data = 0, 4
            nbands = None            # legacy format has no band count in header
            source = "dat_v032_legacy"
            n_expected = None
        else:
            raise BandDataError(
                f"{path}: missing '# columns:' or '# bands:' header; "
                "refusing to guess column layout")

        rows = []
        for ln in body:
            parts = ln.split()
            if n_expected is not None and len(parts) != n_expected:
                raise BandDataError(
                    f"{path}: row has {len(parts)} columns, header declares "
                    f"{n_expected}")
            if n_expected is None and len(parts) <= start_data:
                raise BandDataError(
                    f"{path}: legacy band row has too few columns "
                    f"(need at least {start_data + 1}): {ln!r}")
            if nbands is None:
                nbands = len(parts) - start_data
            rows.append([float(v) for v in parts])
        arr = np.asarray(rows, float)
        if nbands is None or nbands < 1:
            raise BandDataError(f"{path}: no energy columns found")
        # Verify consistent energy count across all rows
        if n_expected is None and any(len(ln.split()) != start_data + nbands
                                      for ln in body):
            raise BandDataError(
                f"{path}: inconsistent energy-column count across rows; "
                "refusing to guess band count")

        x = arr[:, x_col]
        energies = arr[:, start_data:start_data + nbands]
        kpts = arr[:, 1:4] if source == "dat_v032_legacy" else arr[:, 2:5]
        labels = (_h("labels") or "").split()
        node_line = _h("node_indices")
        node_indices = ([int(v) for v in node_line.split()]
                        if node_line else [])
        lat_txt = _h("lattice_rows_angstrom")
        lattice = (np.asarray(json.loads(lat_txt), float)
                   if lat_txt else None)
        extra = {}
        if meta_json:
            try:
                extra = json.loads(meta_json)
            except json.JSONDecodeError:
                extra = {}
        e_ref_line = _h("e_ref_ev")
        e_ref = float(e_ref_line) if e_ref_line else 0.0
        return cls(
            x=x, energies=energies, kpts=kpts, labels=labels,
            node_indices=node_indices, lattice=lattice,
            energy_unit=_h("energy_unit", "eV"),
            x_unit=_h("x_unit", "1/Angstrom" if col_line else "1/Angstrom"),
            energy_reference=_h("energy_reference", "absolute"),
            e_ref=e_ref,
            name=extra.get("name", ""), note=_h("note", ""),
            source_format=source,
            metadata=dict(extra.get("metadata") or {}))

    @classmethod
    def load_any(cls, path) -> "BandData":
        """Load NPZ (preferred, full metadata) or strictly headered DAT."""
        path = os.fspath(path)
        if path.endswith(".npz"):
            return cls.load_npz(path)
        npz = os.path.splitext(path)[0] + ".npz"
        if os.path.isfile(npz):
            return cls.load_npz(npz)
        return cls.load_dat(path)

    @classmethod
    def from_arrays(cls, energies, kpts, lattice=None, labels=None,
                    node_indices=None, energy_reference="absolute",
                    e_ref=0.0, name="", note="", **metadata):
        """Build from computed arrays with unified k-path distance."""
        x = kpath_distance(kpts, lattice)
        return cls(x=x, energies=np.asarray(energies, float),
                   kpts=np.asarray(kpts, float),
                   labels=list(labels or []),
                   node_indices=list(node_indices or []),
                   lattice=(None if lattice is None else np.asarray(lattice,
                                                                   float)),
                   energy_reference=energy_reference, e_ref=e_ref,
                   name=name, note=note, source_format="computed",
                   metadata=dict(metadata))


def _occupied_from_metadata(data):
    """Occupied-band count recorded with a BandData, if any."""
    if data is None:
        return None
    meta = data.metadata or {}
    for key in ("num_occupied_bands", "num_occupied", "n_occ"):
        val = meta.get(key)
        if val is not None:
            occ = int(val)
            nb = data.energies.shape[1]
            if occ <= 0 or occ > nb:
                raise BandDataError(
                    f"invalid num_occupied_bands={occ} for {nb} bands")
            return occ
    return None


def vbm_from_data(data, n_occ=None):
    """Static VBM from occupied band ``n_occ`` (1-based), never band 1."""
    occ = int(n_occ) if n_occ is not None else _occupied_from_metadata(data)
    if occ is None:
        raise BandDataError(
            "VBM requires num_occupied_bands (num_occupied in floquet.in); "
            "the highest valence band cannot be inferred from band 1")
    nb = data.energies.shape[1]
    if occ <= 0 or occ >= nb:
        raise BandDataError(
            f"num_occupied_bands={occ} is invalid for {nb} bands "
            "(expected 1 <= num_occupied < num_wann)")
    return float(np.max(data.energies[:, occ - 1]))


def resolve_energy_reference(energy_reference, *, e_ref=None, fermi_ev=None,
                             vbm_ev=None, custom_ev=None, data=None,
                             n_occ=None):
    """Resolve (name, value in eV) for a shared energy reference."""
    if energy_reference is None:
        energy_reference = "fermi" if fermi_ev is not None else "absolute"
    if energy_reference not in ENERGY_REFERENCES:
        raise BandDataError(
            f"energy_reference must be one of {ENERGY_REFERENCES}, got "
            f"{energy_reference!r}")
    if e_ref is not None:
        return energy_reference, float(e_ref)
    if energy_reference == "absolute":
        return energy_reference, 0.0
    if energy_reference == "fermi":
        if fermi_ev is None:
            raise BandDataError(
                "energy_reference = fermi requires fermi_ev in floquet.in")
        return energy_reference, float(fermi_ev)
    if energy_reference == "vbm":
        if vbm_ev is None:
            if data is None:
                raise BandDataError(
                    "energy_reference = vbm requires a static BandData or "
                    "vbm_ev")
            vbm_ev = vbm_from_data(data, n_occ=n_occ)
        return energy_reference, float(vbm_ev)
    if custom_ev is None:
        raise BandDataError("energy_reference = custom requires custom_ev")
    return energy_reference, float(custom_ev)
