# -*- coding: utf-8 -*-
"""Tests for the Wannier90 ``_u.mat`` / ``_u_dis.mat`` input route.

Everything here is synthetic and written into a ``tempfile`` directory: no
material data (SpinorTestModel/WsTestModel/PT) is read, so the tests stay fast and independent
of what happens to be mounted on the machine.

Covered:

1. ``read_u_mat``: formatted and unformatted round trip, header variants,
   Fortran ``D`` exponents, ``#``/``!`` comments, blank lines;
2. ``build_v_matrix_from_u`` against ``core.chk.build_v_matrix`` for the
   disentangled (``lwindow``/``ndimwin``) and dense cases;
3. ``infer_window`` against a hand-computed window, plus ``NEEDS_INPUT``;
4. seedname resolution (``SpinorTestModel.spn`` -> ``SpinorTestModel_u.mat``) and the missing-file
   message;
5. ``WannierModel.from_u_mat`` end to end, cross-checked against
   ``from_chk_eig`` on a synthetic checkpoint;
6. the refusal paths (missing eig, missing u_dis with ``num_bands >
   num_wann``, element-count mismatch, missing ``dis_win``);
7. ``load_spin_for_model`` rotating a 4-band ``.spn`` through
   ``_u.mat`` + ``_u_dis.mat`` (the route that used to be refused with
   ".u.mat rotation is not implemented yet").

The u.mat *orientation* convention used by the fixtures is the one
``core.chk.read_chk`` uses: the per-k flat block is ``(num_wann, num_bands)``
and the band-major algebra view is ``mats.swapaxes(1, 2)``.  A real
``seedname_u.mat`` is not part of this repository, so that orientation is
verified by construction (u.mat vs chk round trip), not against genuine
wannier90 output - see the module docstring of ``core.u_mat``.
"""
import os
import shutil
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from floquet_soc.core.chk import build_v_matrix                    # noqa: E402
from floquet_soc.core.spin_operator import (MissingTransformError,  # noqa: E402
                                            load_spin_for_model,
                                            resolve_transform_files,
                                            seedname_from_spn)
from floquet_soc.core.u_mat import (UMatError, build_v_matrix_from_u,  # noqa: E402
                                    infer_window, read_u_mat, u_mat_checks)
from floquet_soc.core.wannier import WannierInputError, WannierModel  # noqa: E402


# ------------------------------------------------------------------ fixtures
def random_unitary(n, rng):
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def random_isometry(nrow, ncol, rng):
    """(nrow, ncol) with orthonormal columns, nrow >= ncol."""
    z = rng.normal(size=(nrow, ncol)) + 1j * rng.normal(size=(nrow, ncol))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def _rec(payload: bytes) -> bytes:
    """One Fortran unformatted sequential record (little endian)."""
    return struct.pack("<i", len(payload)) + payload + struct.pack(
        "<i", len(payload))


def _complex_pairs(a) -> bytes:
    """(re, im) interleaved little-endian float64 payload of a complex array."""
    flat = np.asarray(a, complex).reshape(-1)
    pair = np.empty(2 * flat.size, dtype="<f8")
    pair[0::2] = flat.real
    pair[1::2] = flat.imag
    return pair.tobytes()


def write_u_mat_formatted(path, mats, header="3int", comments=False,
                          dext=False):
    """Write a formatted u.mat.  ``mats`` is file order ``(nk, nw, nb)``."""
    nk, nw, nb = np.shape(mats)
    lines = []
    if comments:
        lines.append("# synthetic u.mat written by tests/test_u_mat.py")
        lines.append("")
    if header == "3int":
        lines.append(f"{nk} {nw} {nb}")
    elif header == "2int":
        if nw != nb:
            raise ValueError("a 2-int header needs a square matrix")
        lines.append(f"{nk} {nw}")
    elif header == "1int":
        if nw != nb:
            raise ValueError("a 1-int header needs a square matrix")
        lines.append(f"{nk}")
    else:
        raise ValueError(f"unknown header {header!r}")
    for ik in range(nk):
        if comments:
            lines.append("! k point block")
        for z in np.asarray(mats[ik]).reshape(-1):
            if dext:
                line = f"{z.real: .16E} {z.imag: .16E}".replace("E", "d")
            else:
                line = f"{z.real:.17E} {z.imag:.17E}"
            lines.append(line)
    with open(path, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")
    return path


def write_u_mat_unformatted(path, mats, header="12byte", per_k=True):
    """Write an unformatted u.mat.  ``mats`` is file order ``(nk, nw, nb)``."""
    nk, nw, nb = np.shape(mats)
    with open(path, "wb") as f:
        if header == "12byte":
            f.write(_rec(struct.pack("<3i", nk, nw, nb)))
        elif header == "3rec":
            for v in (nk, nw, nb):
                f.write(_rec(struct.pack("<i", int(v))))
        elif header == "1int":
            if nw != nb:
                raise ValueError("a 1-int header needs a square matrix")
            f.write(_rec(struct.pack("<i", int(nk))))
        else:
            raise ValueError(f"unknown header {header!r}")
        if per_k:
            for ik in range(nk):
                f.write(_rec(_complex_pairs(np.asarray(mats)[ik])))
        else:
            f.write(_rec(_complex_pairs(np.asarray(mats))))
    return path


def write_eig(path, E):
    """``seedname.eig``: columns ``band k energy``, 1-based."""
    E = np.asarray(E, float)
    nk, nb = E.shape
    with open(path, "w", encoding="ascii") as f:
        for ik in range(nk):
            for ib in range(nb):
                f.write(f"{ib + 1:5d}{ik + 1:5d}  {E[ik, ib]:18.10E}\n")
    return path


def write_win(path, *, num_wann, num_bands, lattice, mp_grid, kpoints,
              atoms=None, projections=("X: s",), dis_win=None, dis_froz=None):
    lines = [f"num_wann = {num_wann}", f"num_bands = {num_bands}",
             "begin unit_cell_cart"]
    for v in np.asarray(lattice, float):
        lines.append("  " + " ".join(f"{x:.10f}" for x in v))
    lines.append("end unit_cell_cart")
    lines.append(f"mp_grid = {' '.join(str(int(x)) for x in mp_grid)}")
    if dis_win is not None:
        lines.append(f"dis_win_min = {dis_win[0]:.10f}")
        lines.append(f"dis_win_max = {dis_win[1]:.10f}")
    if dis_froz is not None:
        lines.append(f"dis_froz_min = {dis_froz[0]:.10f}")
        lines.append(f"dis_froz_max = {dis_froz[1]:.10f}")
    lines.append("begin kpoints")
    for k in np.asarray(kpoints, float):
        lines.append("  " + " ".join(f"{x:.10f}" for x in k))
    lines.append("end kpoints")
    lines.append("begin projections")
    lines += list(projections)
    lines.append("end projections")
    if atoms:
        lines.append("begin atoms_cart")
        for elem, pos in atoms:
            lines.append(f"{elem} " + " ".join(f"{x:.10f}" for x in pos))
        lines.append("end atoms_cart")
    with open(path, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")
    return path


def write_formatted_spn(path, mats, header="Written by VASP: synthetic spn"):
    """Formatted ``.spn``: upper triangle, ``(Sx, Sy, Sz)`` per element."""
    nk, _, nb, _ = np.shape(mats)
    lines = [header, f"{nb} {nk}"]
    for ik in range(nk):
        for m in range(nb):
            for n in range(m + 1):
                for c in range(3):
                    z = mats[ik, c, n, m]
                    lines.append(f"{z.real: .16E} {z.imag: .16E}")
    with open(path, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")
    return path


def write_chk(path, *, num_bands, num_wann, lattice, kpoints, mp_grid,
              u_matrix, have_disentangled=False, lwindow=None, ndimwin=None,
              u_matrix_opt=None):
    """Write a ``.chk`` that :func:`core.chk.read_chk` accepts.

    ``u_matrix`` / ``u_matrix_opt`` use the python (post-``swapaxes``)
    convention of ``read_chk``; the writer applies the inverse, so a round trip
    through ``read_chk`` is exact.
    """
    nk = len(kpoints)
    lattice = np.asarray(lattice, float)
    recip = 2 * np.pi * np.linalg.inv(lattice).T
    with open(path, "wb") as f:
        f.write(_rec(b"synthetic chk written by tests/test_u_mat.py"))
        f.write(_rec(np.array([num_bands], dtype="<i4").tobytes()))
        f.write(_rec(np.array([0], dtype="<i4").tobytes()))
        f.write(_rec(b""))                                  # exclude_bands
        f.write(_rec(lattice.reshape(9, order="F").astype("<f8").tobytes()))
        f.write(_rec(recip.reshape(9, order="F").astype("<f8").tobytes()))
        f.write(_rec(np.array([nk], dtype="<i4").tobytes()))
        f.write(_rec(np.asarray(mp_grid, dtype="<i4").reshape(3).tobytes()))
        f.write(_rec(np.asarray(kpoints, float).reshape(nk * 3)
                     .astype("<f8").tobytes()))
        f.write(_rec(np.array([1], dtype="<i4").tobytes()))    # nntot
        f.write(_rec(np.array([num_wann], dtype="<i4").tobytes()))
        f.write(_rec(b"synthetic"))
        f.write(_rec(np.array([1 if have_disentangled else 0],
                              dtype="<i4").tobytes()))
        if have_disentangled:
            f.write(_rec(np.array([0.0], dtype="<f8").tobytes()))
            f.write(_rec(np.asarray(lwindow, bool).astype("<i4")
                         .reshape(-1).tobytes()))
            f.write(_rec(np.asarray(ndimwin, dtype="<i4").reshape(-1)
                         .tobytes()))
            f.write(_rec(_complex_pairs(np.asarray(u_matrix_opt)
                                        .swapaxes(1, 2))))
        f.write(_rec(_complex_pairs(np.asarray(u_matrix).swapaxes(1, 2))))
        f.write(_rec(b""))                                  # M_matrix
        f.write(_rec(np.zeros((num_wann, 3), dtype="<f8").reshape(-1)
                     .tobytes()))                           # centres
        f.write(_rec(np.zeros(num_wann, dtype="<f8").tobytes()))  # spreads
    return path


class TempDirCase(unittest.TestCase):
    """A test case with its own temporary directory (no material data)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="floquet_umat_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.tmp, name)


# ------------------------------------------------------------------ 1. reader
class TestReadUMatFormat(TempDirCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261026)
        self.nk, self.nw = 3, 4
        self.U = np.array([random_unitary(self.nw, self.rng)
                           for _ in range(self.nk)])
        self.mats = self.U.swapaxes(1, 2)          # file order (nk, nw, nw)

    def test_formatted_and_unformatted_roundtrip(self):
        p_fmt = write_u_mat_formatted(self.path("SpinorTestModel_u.mat"), self.mats)
        p_bin = write_u_mat_unformatted(self.path("SpinorTestModel_bin_u.mat"), self.mats)
        fmt = read_u_mat(p_fmt)
        bin_ = read_u_mat(p_bin)
        self.assertEqual(fmt["format"], "formatted")
        self.assertEqual(bin_["format"], "unformatted")
        for d in (fmt, bin_):
            self.assertEqual(d["kind"], "u")
            self.assertEqual((d["nk"], d["nw"], d["nb"]),
                             (self.nk, self.nw, self.nw))
            self.assertEqual(d["mats"].shape, (self.nk, self.nw, self.nw))
        self.assertLessEqual(float(np.max(np.abs(fmt["mats"]
                                                 - self.mats))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(bin_["mats"]
                                                 - self.mats))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(fmt["mats"]
                                                 - bin_["mats"]))), 1e-12)

    def test_formatted_extras_comments_d_exponents_blank_lines(self):
        p = write_u_mat_formatted(self.path("Extra_u.mat"), self.mats,
                                  comments=True, dext=True)
        with open(p, encoding="ascii") as f:
            text = f.read()
        self.assertIn("#", text)
        self.assertIn("!", text)
        self.assertIn("d", text)
        got = read_u_mat(p)
        self.assertEqual(got["format"], "formatted")
        self.assertLessEqual(float(np.max(np.abs(got["mats"]
                                                 - self.mats))), 1e-12)

    def test_formatted_two_and_one_int_header(self):
        for header in ("2int", "1int"):
            p = write_u_mat_formatted(self.path(f"H_{header}_u.mat"),
                                      self.mats, header=header)
            got = read_u_mat(p)
            self.assertEqual((got["nk"], got["nw"], got["nb"]),
                             (self.nk, self.nw, self.nw), header)
            self.assertLessEqual(float(np.max(np.abs(got["mats"]
                                                     - self.mats))), 1e-12)

    def test_unformatted_header_and_record_variants(self):
        variants = [dict(header="12byte", per_k=True),
                    dict(header="12byte", per_k=False),
                    dict(header="3rec", per_k=True),
                    dict(header="1int", per_k=True)]
        for i, kw in enumerate(variants):
            p = write_u_mat_unformatted(self.path(f"Bin{i}_u.mat"),
                                        self.mats, **kw)
            got = read_u_mat(p)
            self.assertEqual(got["format"], "unformatted")
            self.assertEqual((got["nk"], got["nw"], got["nb"]),
                             (self.nk, self.nw, self.nw), str(kw))
            self.assertLessEqual(float(np.max(np.abs(got["mats"]
                                                     - self.mats))), 1e-12,
                                 str(kw))

    def test_kind_from_name_and_override(self):
        p = write_u_mat_formatted(self.path("Name_u.mat"), self.mats)
        self.assertEqual(read_u_mat(p)["kind"], "u")
        # a name wannier90 would never produce: refuse instead of guessing
        q = write_u_mat_formatted(self.path("ambiguous.mat"), self.mats)
        with self.assertRaises(UMatError):
            read_u_mat(q)
        self.assertEqual(read_u_mat(q, kind="u")["kind"], "u")


# --------------------------------------------------- 2. v(k) == chk v(k)
class TestVMatrixAgainstChk(TempDirCase):
    def test_disentangled_window_matches_chk(self):
        rng = np.random.default_rng(7)
        nk, nw, nb = 3, 4, 6
        ndimwin = np.array([5, 6, 4])
        lwindow = np.zeros((nk, nb), dtype=bool)
        for ik in range(nk):
            lwindow[ik, :ndimwin[ik]] = True
        u_opt = np.zeros((nk, nb, nw), dtype=complex)   # band-major
        for ik in range(nk):
            u_opt[ik, :ndimwin[ik]] = random_isometry(ndimwin[ik], nw, rng)
        u_py = np.array([random_unitary(nw, rng) for _ in range(nk)])

        chk = dict(num_kpts=nk, num_bands=nb, num_wann=nw,
                   have_disentangled=True, lwindow=lwindow, ndimwin=ndimwin,
                   u_matrix=u_py, u_matrix_opt=u_opt)
        v_chk = build_v_matrix(chk)

        p_u = write_u_mat_formatted(self.path("W_u.mat"),
                                    u_py.swapaxes(1, 2))
        p_ud = write_u_mat_unformatted(self.path("W_u_dis.mat"),
                                       u_opt.swapaxes(1, 2))
        u = read_u_mat(p_u)
        ud = read_u_mat(p_ud)
        self.assertEqual(u["mats"].shape, (nk, nw, nw))
        self.assertEqual(ud["mats"].shape, (nk, nw, nb))
        self.assertEqual(ud["kind"], "u_dis")

        v = build_v_matrix_from_u(u, ud, lwindow=lwindow, ndimwin=ndimwin)
        self.assertEqual(v.shape, (nk, nb, nw))
        self.assertLessEqual(float(np.max(np.abs(v - v_chk))), 1e-12)

        cks = u_mat_checks(u, ud, lwindow=lwindow, ndimwin=ndimwin)
        self.assertLess(cks["u_unitarity"], 1e-12)
        self.assertLess(cks["u_dis_isometry"], 1e-12)
        self.assertLess(cks["v_isometry"], 1e-12)
        self.assertEqual(cks["u_dis_outside_window"], 0.0)
        self.assertTrue(cks["nk_consistent"])
        self.assertTrue(cks["nb_consistent"])
        failed = [n for n, ok, _ in cks["checks"] if not ok]
        self.assertEqual(failed, [])

    def test_dense_matches_chk(self):
        rng = np.random.default_rng(11)
        nk, nw = 2, 3
        u_py = np.array([random_unitary(nw, rng) for _ in range(nk)])
        chk = dict(num_kpts=nk, num_bands=nw, num_wann=nw,
                   have_disentangled=False,
                   lwindow=np.ones((nk, nw), dtype=bool),
                   ndimwin=np.full(nk, nw), u_matrix=u_py, u_matrix_opt=None)
        v_chk = build_v_matrix(chk)
        p = write_u_mat_formatted(self.path("D_u.mat"), u_py.swapaxes(1, 2))
        v = build_v_matrix_from_u(read_u_mat(p))
        self.assertLessEqual(float(np.max(np.abs(v - v_chk))), 1e-12)


# --------------------------------------------------------- 3. infer_window
class TestInferWindow(TempDirCase):
    #: hand-computed from these eigenvalues (see the assertions below)
    E = np.array([[-6.0, -4.0, -1.0, 0.5, 2.0, 6.0],
                  [-6.5, -3.2, -0.7, 0.3, 1.8, 6.5]])
    LATTICE = 5.0 * np.eye(3)

    def _win(self, name="W90.win", **kw):
        base = dict(num_wann=2, num_bands=6, lattice=self.LATTICE,
                    mp_grid=(2, 2, 1),
                    kpoints=self.E.shape[0] * [[0.0, 0.0, 0.0]])
        base.update(kw)
        return write_win(self.path(name), **base)

    def test_window_matches_hand_calculation(self):
        p_win = self._win(dis_win=(-5.0, 5.0), dis_froz=(-2.0, 1.0))
        p_eig = write_eig(self.path("W90.eig"), self.E)
        res = infer_window(p_win, p_eig)
        self.assertEqual(res["status"], "OK")
        expected = np.array([[False, True, True, True, True, False],
                             [False, True, True, True, True, False]])
        np.testing.assert_array_equal(res["lwindow"], expected)
        np.testing.assert_array_equal(np.asarray(res["ndimwin"]), [4, 4])
        np.testing.assert_array_equal(np.asarray(res["nfrozen"]), [2, 2])
        self.assertEqual(res["dis_win"], (-5.0, 5.0))
        self.assertEqual(res["dis_froz"], (-2.0, 1.0))
        self.assertIn("dis_win=[-5,5]", res["source"])
        self.assertIn("dis_froz=[-2,1]", res["source"])
        checks = {n: ok for n, ok, _ in res["checks"]}
        self.assertTrue(checks["window_inferred_from_win"])
        self.assertTrue(checks["window_frozen_inside_outer"])
        self.assertTrue(checks["window_frozen_inside_window"])
        self.assertTrue(checks["window_frozen_contiguous"])
        # bands 0..4 are the window, so the frozen bands are NOT its lowest
        self.assertFalse(res["frozen_starts_at_lowest_band"])

    def test_dict_input_and_contiguous_frozen_bands(self):
        E = np.array([[-6.0, -4.0, -1.0, 0.5, 2.0, 6.0],
                      [-6.5, -3.2, -0.7, 0.3, 1.8, 6.5]])
        win = dict(num_wann=2, dis_win_min=-7.0, dis_win_max=5.0,
                   dis_froz_min=-7.0, dis_froz_max=0.0)
        res = infer_window(win, E)
        self.assertEqual(res["status"], "OK")
        np.testing.assert_array_equal(np.asarray(res["ndimwin"]), [5, 5])
        np.testing.assert_array_equal(np.asarray(res["nfrozen"]), [3, 3])
        checks = {n: ok for n, ok, _ in res["checks"]}
        self.assertTrue(checks["window_frozen_contiguous"])
        self.assertTrue(res["frozen_contiguous"])
        # frozen window covers bands 0..2, i.e. it does start at the lowest band
        self.assertTrue(res["frozen_starts_at_lowest_band"])

    def test_needs_input_without_dis_win(self):
        p_win = self._win("no_dis_win.win")          # no dis_win/dis_froz
        p_eig = write_eig(self.path("no_dis_win.eig"), self.E)
        res = infer_window(p_win, p_eig)
        self.assertEqual(res["status"], "NEEDS_INPUT")
        self.assertIn("dis_win_min", res["reason"])
        self.assertIsNone(res["lwindow"])
        self.assertIsNone(res["ndimwin"])

    def test_needs_input_on_kpt_mismatch(self):
        win = dict(num_wann=2, dis_win_min=-5.0, dis_win_max=5.0,
                   kpoints=np.zeros((3, 3)))
        res = infer_window(win, self.E)
        self.assertEqual(res["status"], "NEEDS_INPUT")
        self.assertIn("k ordering", res["reason"])


# ------------------------------------------------------- 4. seedname lookup
class TestSeednameResolution(TempDirCase):
    def test_seedname_from_spn(self):
        self.assertEqual(seedname_from_spn(r"C:\data\SpinorTestModel.spn"), "SpinorTestModel")
        self.assertEqual(seedname_from_spn("wannier90.spn"), "wannier90")
        self.assertEqual(seedname_from_spn("odd.SPN"), "odd")

    def test_resolves_seedname_u_mat_not_a_missing_error(self):
        spn = self.path("SpinorTestModel.spn")
        with open(spn, "w", encoding="ascii") as f:
            f.write("placeholder (path resolution only)\n")
        u = write_u_mat_formatted(self.path("SpinorTestModel_u.mat"),
                                  np.zeros((1, 2, 2)))
        eig = write_eig(self.path("SpinorTestModel.eig"), np.zeros((1, 2)))
        res = resolve_transform_files(spn)
        self.assertEqual(res["seedname"], "SpinorTestModel")
        self.assertEqual(res["files"]["u_mat"], u)
        self.assertEqual(res["files"]["eig"], eig)
        self.assertIsNone(res["files"]["chk"])
        self.assertEqual(res["sources"]["u_mat"], "seedname")
        self.assertTrue(res["can_u"])
        self.assertFalse(res["can_chk"])
        self.assertNotIn(u, res["missing"])
        self.assertNotIn(eig, res["missing"])
        self.assertIn(os.path.join(self.tmp, "SpinorTestModel.chk"), res["missing"])

    def test_explicit_config_wins(self):
        spn = self.path("M.spn")
        open(spn, "w", encoding="ascii").write("placeholder\n")
        cfg_u = write_u_mat_formatted(self.path("custom_u.mat"),
                                      np.zeros((1, 2, 2)))
        res = resolve_transform_files(spn, {"u_mat": cfg_u})
        self.assertEqual(res["files"]["u_mat"], os.path.abspath(cfg_u))
        self.assertEqual(res["sources"]["u_mat"], "config")

    def test_missing_transform_lists_both_routes(self):
        spn = self.path("lonely.spn")
        open(spn, "w", encoding="ascii").write("placeholder\n")

        class FakeModel:
            nw = 2

        # a 3-band formatted spn so the basis mismatch is detected
        mats = np.zeros((1, 3, 3, 3), dtype=complex)
        write_formatted_spn(spn, mats)
        with self.assertRaises(MissingTransformError) as ctx:
            load_spin_for_model({"spin": {"source": "spn", "file": spn}},
                                FakeModel())
        msg = str(ctx.exception)
        self.assertIn("lonely.chk", msg)
        self.assertIn("lonely_u.mat", msg)
        self.assertIn(".chk + .eig", msg)
        self.assertIn("_u.mat", msg)
        self.assertNotIn("not implemented", msg)
        self.assertTrue(any("lonely.chk" in p
                            for p in ctx.exception.missing_files))
        self.assertTrue(any("lonely.eig" in p
                            for p in ctx.exception.missing_files))


# ------------------------------------------------ 5/6. model from u.mat
class TestFromUMatEndToEnd(TempDirCase):
    """Dense 2-band run on a 2x2x1 mesh: from_u_mat vs from_chk_eig."""

    LATTICE = 5.0 * np.eye(3)
    KPTS = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0],
                     [0.0, 0.5, 0.0], [0.5, 0.5, 0.0]])
    EIG = np.array([[-1.0, 1.0], [-0.8, 1.2], [-0.9, 1.1], [-0.7, 1.3]])
    ATOMS = [("X", np.array([0.0, 0.0, 0.0])),
             ("X", np.array([2.5, 2.5, 0.0]))]

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        rng = np.random.default_rng(3)
        cls.nk, cls.nw = 4, 2
        cls.U = np.array([random_unitary(cls.nw, rng) for _ in range(cls.nk)])
        cls.u_path = write_u_mat_formatted(
            os.path.join(cls.tmp, "Dense_u.mat"), cls.U.swapaxes(1, 2))
        cls.eig_path = write_eig(os.path.join(cls.tmp, "Dense.eig"), cls.EIG)
        cls.win_path = write_win(
            os.path.join(cls.tmp, "Dense.win"), num_wann=cls.nw,
            num_bands=cls.nw, lattice=cls.LATTICE, mp_grid=(2, 2, 1),
            kpoints=cls.KPTS, atoms=cls.ATOMS)
        cls.chk_path = write_chk(
            os.path.join(cls.tmp, "Dense.chk"), num_bands=cls.nw,
            num_wann=cls.nw, lattice=cls.LATTICE, kpoints=cls.KPTS,
            mp_grid=(2, 2, 1), u_matrix=cls.U, have_disentangled=False)
        cls.centres = np.array([[0.10, 0.20, 0.30], [2.60, 2.70, 0.00]])
        with open(os.path.join(cls.tmp, "Dense_centres.xyz"), "w",
                  encoding="ascii") as f:
            f.write("synthetic Wannier centres\n")
            for c in cls.centres:
                f.write("X " + " ".join(f"{v:.10f}" for v in c) + "\n")

    def test_source_and_flags(self):
        model = WannierModel.from_u_mat(self.u_path, self.eig_path,
                                        self.win_path)
        self.assertEqual(model.nw, self.nw)
        self.assertEqual(model.nrpts, len(model.Rlist))
        self.assertTrue(getattr(model, "reconstructed", False))
        self.assertEqual(model.interpolation, "wannier90_ws")
        self.assertEqual(model.tau.shape, (self.nw, 3))
        self.assertIn("reconstructed from wannier90_u.mat+eig",
                      model.win["source"])
        self.assertEqual(model.win["mp_grid"].tolist(), [2, 2, 1])

    def test_centres_discovered_by_seedname(self):
        model = WannierModel.from_u_mat(self.u_path, self.eig_path,
                                        self.win_path)
        self.assertIn("centres", model.tau_source)
        np.testing.assert_allclose(model.tau, self.centres, atol=1e-12)

    def test_hamiltonian_matches_v_dagger_diag_eig(self):
        model = WannierModel.from_u_mat(self.u_path, self.eig_path,
                                        self.win_path)
        v = model.v_matrix                     # (nk, num_bands, num_wann)
        self.assertEqual(v.shape, (self.nk, self.nw, self.nw))
        worst = 0.0
        for ik, k in enumerate(self.KPTS):
            Hw = v[ik].conj().T @ (self.EIG[ik].astype(complex)[:, None] * v[ik])
            worst = max(worst, float(np.max(np.abs(model.Hk(k) - Hw))))
        self.assertLessEqual(worst, 1e-10)
        # and off the mesh H(k) stays Hermitian and usable
        H = model.Hk(np.array([0.13, 0.21, 0.0]))
        self.assertLessEqual(float(np.max(np.abs(H - H.conj().T))), 1e-12)
        self.assertEqual(model.static_bands(self.KPTS).shape,
                         (self.nk, self.nw))

    def test_agrees_with_from_chk_eig(self):
        m_u = WannierModel.from_u_mat(self.u_path, self.eig_path,
                                      self.win_path)
        m_c = WannierModel.from_chk_eig(self.chk_path, self.eig_path,
                                        self.win_path)
        worst = 0.0
        for k in list(self.KPTS) + [np.array([0.137, 0.083, 0.021])]:
            worst = max(worst, float(np.max(np.abs(m_u.Hk(k) - m_c.Hk(k)))))
        self.assertLessEqual(worst, 1e-10)

    def test_win_autodiscovered_by_seedname(self):
        # 'Dense_u.mat' sits next to 'Dense.win': win_path may be omitted
        model = WannierModel.from_u_mat(self.u_path, self.eig_path)
        self.assertEqual(model.win["win_source"], "seedname")
        self.assertEqual(model.win["win_path"], os.path.abspath(self.win_path))
        v = model.v_matrix
        worst = max(
            float(np.max(np.abs(
                model.Hk(k) - v[ik].conj().T
                @ (self.EIG[ik].astype(complex)[:, None] * v[ik]))))
            for ik, k in enumerate(self.KPTS))
        self.assertLessEqual(worst, 1e-10)

    def test_refusals_are_explicit(self):
        # missing eig
        with self.assertRaises(WannierInputError) as ctx:
            WannierModel.from_u_mat(self.u_path, self.path("nope.eig"),
                                    self.win_path)
        self.assertIn("eig file not found", str(ctx.exception))
        # missing .win: the mesh cannot be inferred from u.mat/.eig
        lonely = os.path.join(self.tmp, "nowin")
        os.makedirs(lonely, exist_ok=True)
        lonely_u = shutil.copyfile(self.u_path,
                                   os.path.join(lonely, "Lonely_u.mat"))
        with self.assertRaises(WannierInputError) as ctx:
            WannierModel.from_u_mat(lonely_u, self.eig_path)
        self.assertIn(".win", str(ctx.exception))
        # eig with 4 bands but a dense 2x2 u.mat and no u_dis
        eig4 = write_eig(self.path("Four.eig"),
                         np.array([[-6.0, -1.5, 0.5, 6.0]] * 4))
        win4 = write_win(self.path("Four.win"), num_wann=2, num_bands=4,
                         lattice=self.LATTICE, mp_grid=(2, 2, 1),
                         kpoints=self.KPTS, atoms=self.ATOMS,
                         dis_win=(-7.0, 5.0), dis_froz=(-7.0, 1.0))
        with self.assertRaises(WannierInputError) as ctx:
            WannierModel.from_u_mat(self.u_path, eig4, win4)
        self.assertIn("disentangling matrix is missing", str(ctx.exception))

    def test_element_count_mismatch_is_refused(self):
        p = self.path("Bad_u.mat")
        with open(p, "w", encoding="ascii") as f:
            f.write("2 2 2\n" + "1.0 0.0\n" * 7)      # 7 of 8 complex values
        with self.assertRaises(UMatError) as ctx:
            read_u_mat(p)
        msg = str(ctx.exception)
        self.assertIn(p, msg)
        self.assertIn("expects 8 complex values", msg)
        self.assertIn("7", msg)
        # truncated binary file with an otherwise valid header
        q = self.path("Trunc_u.mat")
        with open(q, "wb") as f:
            f.write(_rec(struct.pack("<3i", 2, 2, 2)))
            f.write(_rec(_complex_pairs(np.ones((3,), dtype=complex))))
        with self.assertRaises(UMatError) as ctx:
            read_u_mat(q)
        self.assertIn("expects 8 complex values", str(ctx.exception))

    def test_u_dis_without_window_is_refused(self):
        rng = np.random.default_rng(5)
        nk, nw, nb = 2, 2, 4
        u = write_u_mat_formatted(self.path("Now_u.mat"),
                                  np.zeros((nk, nw, nw)) + np.eye(nw))
        ud = write_u_mat_formatted(
            self.path("Now_u_dis.mat"),
            np.array([np.eye(nb, nw) for _ in range(nk)]).swapaxes(1, 2))
        uu = read_u_mat(u)
        uud = read_u_mat(ud)
        with self.assertRaises(UMatError) as ctx:
            build_v_matrix_from_u(uu, uud)
        msg = str(ctx.exception)
        self.assertIn("dis_win_min", msg)
        self.assertIn("not guessed", msg)
        # the window makes it work, and it must be isometric
        lwindow = np.zeros((nk, nb), dtype=bool)
        lwindow[:, :3] = True
        ndimwin = np.array([3, 3])
        v = build_v_matrix_from_u(uu, uud, lwindow=lwindow, ndimwin=ndimwin)
        self.assertEqual(v.shape, (nk, nb, nw))
        self.assertLessEqual(
            max(float(np.max(np.abs(v[ik].conj().T @ v[ik] - np.eye(nw))))
                for ik in range(nk)), 1e-12)


# --------------------------------------------- 7. spin rotation via u.mat
class TestSpinFromUMat(TempDirCase):
    """The route that used to answer ".u.mat rotation is not implemented yet"."""

    LATTICE = 5.0 * np.eye(3)
    KPTS = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0],
                     [0.0, 0.5, 0.0], [0.5, 0.5, 0.0]])
    ATOMS = [("X", np.array([0.0, 0.0, 0.0])),
             ("X", np.array([2.5, 2.5, 0.0]))]

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        rng = np.random.default_rng(17)
        cls.nk, cls.nw, cls.nb = 4, 2, 4
        base = np.array([-6.0, -1.5, 0.5, 6.0])
        cls.EIG = np.array([[base[j] + (0.02 * ik if j < 3 else 0.0)
                             for j in range(cls.nb)]
                            for ik in range(cls.nk)])
        ndimwin = np.full(cls.nk, 3)
        lwindow = np.zeros((cls.nk, cls.nb), dtype=bool)
        for ik in range(cls.nk):
            lwindow[ik, :ndimwin[ik]] = True
        cls.lwindow, cls.ndimwin = lwindow, ndimwin
        u_opt = np.zeros((cls.nk, cls.nb, cls.nw), dtype=complex)
        for ik in range(cls.nk):
            u_opt[ik, :ndimwin[ik]] = random_isometry(ndimwin[ik], cls.nw, rng)
        cls.u_py, cls.u_opt = (np.array([random_unitary(cls.nw, rng)
                                         for _ in range(cls.nk)]), u_opt)

        cls.u_path = write_u_mat_formatted(
            os.path.join(cls.tmp, "S_u.mat"), cls.u_py.swapaxes(1, 2))
        cls.ud_path = write_u_mat_unformatted(
            os.path.join(cls.tmp, "S_u_dis.mat"), u_opt.swapaxes(1, 2))
        cls.eig_path = write_eig(os.path.join(cls.tmp, "S.eig"), cls.EIG)
        cls.win_path = write_win(
            os.path.join(cls.tmp, "S.win"), num_wann=cls.nw,
            num_bands=cls.nb, lattice=cls.LATTICE, mp_grid=(2, 2, 1),
            kpoints=cls.KPTS, atoms=cls.ATOMS,
            dis_win=(-7.0, 5.0), dis_froz=(-7.0, 1.0))

        S = np.zeros((cls.nk, 3, cls.nb, cls.nb), dtype=complex)
        for ik in range(cls.nk):
            for c in range(3):
                m = rng.normal(size=(cls.nb, cls.nb)) \
                    + 1j * rng.normal(size=(cls.nb, cls.nb))
                S[ik, c] = 0.5 * (m + m.conj().T)
        cls.spn_path = write_formatted_spn(os.path.join(cls.tmp, "S.spn"), S)
        cls.model = WannierModel.from_u_mat(cls.u_path, cls.eig_path,
                                           cls.win_path, cls.ud_path)

    def _load(self):
        cfg = {"spin": {"source": "spn", "file": self.spn_path,
                        "chk": self.path("absent.chk"),
                        "eig": self.eig_path,
                        "u_mat": self.u_path,
                        "u_dis_mat": self.ud_path}}
        return load_spin_for_model(cfg, self.model)

    def test_model_uses_u_dis_and_window(self):
        self.assertIsNotNone(self.model.window_info)
        self.assertEqual(self.model.window_info["status"], "OK")
        np.testing.assert_array_equal(
            np.asarray(self.model.window_info["ndimwin"]), [3, 3, 3, 3])
        self.assertIn("u_dis", self.model.win["source"])
        self.assertEqual(self.model.v_matrix.shape,
                         (self.nk, self.nb, self.nw))

    def test_spin_rotation_succeeds_through_u_mat(self):
        res = self._load()
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["basis"], "wannier")
        md = res["metadata"]
        self.assertEqual(md["v_source"], "u_mat+u_dis")
        self.assertEqual(md["transform"], os.path.basename(self.u_path))
        self.assertTrue(md["window"].startswith("from .win dis_win="),
                        md["window"])
        self.assertIn("dis_froz=", md["window"])
        self.assertEqual(md["transform_resolution"]["u_mat"], "config")
        self.assertLess(md["h_consistency_ev"], 1e-8)
        checks = {n: ok for n, ok, _ in res["checks"]}
        self.assertTrue(checks["u_mat_hamiltonian_consistency"])
        self.assertTrue(checks["u_mat_unitarity"])
        self.assertTrue(checks["u_mat_u_dis_isometry"])
        # no refusal text anywhere
        for _, _, detail in res["checks"]:
            self.assertNotIn("not implemented", detail)

    def test_spin_operator_shape_and_hermiticity(self):
        res = self._load()
        op = res["spin_operator"]
        self.assertEqual(op.nw, self.nw)
        S = op.at(np.array([0.11, 0.23, 0.0]))
        self.assertEqual(S.shape, (3, self.nw, self.nw))
        self.assertLessEqual(float(np.max(np.abs(S - S.conj()
                                                 .transpose(0, 2, 1)))), 1e-10)
        dm = op.interpolation_error()
        self.assertLessEqual(dm, 1e-10)

    def test_return_field_set_unchanged(self):
        res = self._load()
        self.assertEqual(set(res),
                         {"ops", "spin_at_k", "spin_operator", "spn", "basis",
                          "status", "metadata", "checks"})
        for key in ("source", "format", "header", "num_bands", "num_kpts",
                    "num_wann", "basis", "transform", "eig",
                    "h_consistency_ev", "metrics", "spn_quality", "units"):
            self.assertIn(key, res["metadata"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
