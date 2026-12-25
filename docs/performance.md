# Performance

All numbers below were measured on the development workstation (not a
synthetic estimate), with `FLOQUET_SOC_THREADS=1`
(`OMP/OPENBLAS/MKL_NUM_THREADS=1`), Python 3.13.14, numpy 2.5.4, scipy 1.18.1,
matplotlib 3.11.2:

- OS: Windows 11 (10.0.26300)
- CPU: AMD64 Family 25 Model 117 Stepping 2 (16 logical CPUs)
- Models: dense random Hermitian hoppings on 5 lattice vectors
  (`Rlist = 0, ±e1, ±e2`), `pmax = 3`, `hw = 2.0 eV`, `gamma = 0.6`,
  circular polarization, `a = 4.0 Angstrom`.

Reproduce with:

```bash
FLOQUET_SOC_THREADS=1 python -m floquet_soc.benchmarks.performance
```

| `nw` | Peierls `H_p(R)` | `effective_real_space` | `H_eff(k=0)` | Export peak estimate | Process peak RSS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 0.005 s | 0.004 s | 0.006 s | 1.1 MB | 85.6 MB |
| 104 | 0.088 s | 0.115 s | 0.086 s | 18.0 MB | 116.5 MB |
| 156 | 0.190 s | 0.258 s | 0.201 s | 40.5 MB | 157.7 MB |
| 488 | 2.062 s | 4.436 s | 2.104 s | 396.1 MB | 811.7 MB |

Notes:

- The timing columns are single-point wall times (construction of all photon
  components; the full real-space convolution export; one k-point effective
  Hamiltonian).  Memory of the export is dominated by dense `nw x nw` complex
  matrices on the padded convolution box (`5x5x1` output vectors here).
- `estimate_export_mb` is the pairwise-streaming estimate reported by
  `solvers/effective_hr.py::estimate_bytes`: four output-box matrices plus one
  input-box buffer; it is independent of `pmax`.  The process peak RSS also
  includes the interpreter, numpy/scipy, the input `HR` array and the photon
  components, and is measured as the peak working set of the process at the
  end of each model (ascending sizes, so it is an upper bound).
- The streaming FHS implementation keeps only three mesh rows in memory; its
  memory is `O(n_kx * n_occ^2)` for states plus the eigenvalue row array, not
  the full eigenvector mesh.
- BLAS threads can be limited with `FLOQUET_SOC_THREADS=N` (sets
  `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` before numpy is imported)
  or with the standard vendor environment variables directly.  For many
  independent jobs one thread per job is typically faster than one job using
  all cores.
- Linux/HPC numbers will differ with CPU and BLAS; the CI workflow re-runs the
  functional correctness checks but does not gate on wall time.
