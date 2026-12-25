# Quick start

This walkthrough uses only the package itself and needs no external data.

## 1. Generate the public example

```bash
floquet-soc example --outdir my_example
```

The generated directory contains:

- `wannier90.win`, `wannier90_hr.dat`, `wannier90_centres.xyz` — a two-band
  Qi-Wu-Zhang Chern insulator (`C = -1`) in Wannier90 format;
- `floquet.in` — the input file for a circularly polarized drive
  (`hw = 2.0 eV`, `gamma = 0.6`).

## 2. Run the workflow

```bash
floquet-soc run my_example/floquet.in --outdir runs
```

The input requests `calc = validate bands export_dressed topology`.

Outputs are written under `runs/haldane_qwz/`:

```
validate/            validation.json, validation.md
bands/               bands_static.dat, bands_effective.dat, bands.npz, PNGs
export_dressed/      resolved_config.json
  export/            effective_hr.dat, harmonics.npz, wt.in,
                     validation.json, convergence.json, PNGs
topology/            topology.json, topology.npz, berry.png, ahc.png, shc.png
run.json             summary of the run
```

Expected results:

- `topology/topology.json`: `chern = -1.000000` on the 31x31 mesh;
- `export_dressed/export/validation.json`: read-back `status = PASS`
  (max matrix error ~1e-14 eV, zero-field regression ~0, Hermiticity ~1e-16);
- `export_dressed/export/convergence.json`: `overall.status = PASS`
  (`pmax`, `bessel_tail`, `time_step`, `photon_sectors` all converged);
- `export_dressed/export/wt.in`: `file_status: READY`,
  `validation_status: NOT_VALIDATED` (WannierTools has not been run).

Re-running into the same output directory fails unless `--overwrite` is given.

## 3. Plot exported bands

```bash
floquet-soc plot runs/haldane_qwz/bands/bands_effective.dat
```

The command reads `.dat` files whose columns are
`x kx ky kz E_1 ... E_n` and writes a 600 dpi PNG next to the data.  Pass
several files to compare them; `--outdir` redirects the figures.

## 4. Use your own Wannier90 data

```bash
floquet-soc init --outdir my_calculation
$EDITOR my_calculation/floquet.in
floquet-soc run my_calculation/floquet.in --outdir runs
```

Set at least `name`, `root`, `win`, `hr`, `num_electrons`, `num_occupied`,
`kpath`, the drive parameters and the topology block.  See
[input_reference.md](input_reference.md) for every keyword.

A typical workflow for a new material is:

1. `calc = validate` — parse files, check Hermiticity and drive consistency.
2. `calc = bands` — compare static and light-dressed bands.
3. `calc = export_dressed` — export `effective_hr.dat` and `wt.in`; inspect
   `convergence.json` before using the results quantitatively.
4. `calc = topology` — Chern number, Berry curvature and conductivity curves.

## 5. WannierTools hand-off

The export writes `wt.in` in the same directory as `effective_hr.dat`.  If
every mandatory field is known the header states `file_status: READY`;
otherwise the file still contains `! MISSING:` comments and
`file_status: NEEDS_INPUT`.  Copy both files to a WannierTools working
directory and run WannierTools there.  The software never claims the external
result is validated; compare WannierTools bands/WCC with the exported
Hamiltonian before use.

## 6. Tests

```bash
pytest
```

The core suite is self-contained.  Tests marked `external_data` are skipped
when the corresponding private/external datasets are absent.
