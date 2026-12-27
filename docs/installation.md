# Installation and HPC usage

Floquet-SOC is a pure-Python package requiring **Python >= 3.10** and three
scientific dependencies: `numpy>=1.24`, `scipy>=1.10`, `matplotlib>=3.6`.
No compiler, Fortran library, GUI or external Wannier code is required at
install time. Continuous integration runs the test suite on Python 3.10 and
3.12.

## Standard pip install

On a workstation or cluster login node with internet access:

```bash
python -m pip install --upgrade pip
python -m pip install .
floquet-soc --version
```

To install from a release wheel or from PyPI when available:

```bash
python -m pip install floquet-soc
```

## Conda

Creating a dedicated environment is recommended on shared clusters to avoid
disturbing the base environment:

```bash
conda create -n floquet python=3.11 numpy scipy matplotlib -y
conda activate floquet
python -m pip install .
floquet-soc --version
```

If you prefer to stay in an existing Python >= 3.10 Conda environment:

```bash
conda activate <existing-env>
python -m pip install .
```

## Without administrator privileges

Use `--user` to install into your home directory, or use an existing Conda
environment; neither requires root:

```bash
python -m pip install --user .
export PATH="$HOME/.local/bin:$PATH"
floquet-soc --version
```

## Installed wheel / offline wheelhouse

Build a wheel and an sdist on a machine with the build tools:

```bash
python -m pip install --upgrade build
python -m build
```

This produces `dist/floquet_soc-<version>-py3-none-any.whl` and
`dist/floquet_soc-<version>.tar.gz`. On the target Linux machine:

```bash
python -m pip install ./floquet_soc-<version>-py3-none-any.whl
```

For a fully offline cluster, prepare a wheelhouse on a machine with internet
access that matches the target OS, CPU architecture and Python version:

```bash
python -m pip download --dest wheelhouse \
    "numpy>=1.24" "scipy>=1.10" "matplotlib>=3.6" \
    ./dist/floquet_soc-<version>-py3-none-any.whl
```

Copy `wheelhouse/` to the cluster and install:

```bash
python -m pip install --no-index --find-links=wheelhouse floquet-soc
```

Verify the wheelhouse on the target machine before claiming a fully offline
installation: the `pip download` command resolves dependencies for the
*downloading* interpreter only, so a different Python version or platform can
leave a dependency missing. If any wheel is absent, add it explicitly before
using `--no-index`.

## Install into a specified path

For a shared software tree without touching system directories:

```bash
python -m pip install --prefix /path/to/software/floquet-soc .
export PATH="/path/to/software/floquet-soc/bin:$PATH"
export PYTHONPATH="/path/to/software/floquet-soc/lib/python$(python -c 'import sys;print("%d.%d"%sys.version_info[:2])')/site-packages:$PYTHONPATH"
floquet-soc --version
```

Alternatively, install into an arbitrary directory and set `PYTHONPATH`:

```bash
python -m pip install --target /path/to/software/floquet-soc .
export PYTHONPATH="/path/to/software/floquet-soc:$PYTHONPATH"
python -m floquet_soc --version
```

The `--target` form does not create a console script; invoke
`python -m floquet_soc` or add `/path/to/software/floquet-soc/bin` to `PATH`
if scripts are present.

## BLAS / OpenMP thread control

The numerical kernels use NumPy/SciPy linear algebra. On multi-core nodes,
cap threads to avoid oversubscription when running several jobs:

```bash
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
floquet-soc run
```

You may also set `threads = 1` in `floquet.in`; the CLI applies the cap before
importing NumPy. For a single large calculation on an exclusive node, raise
`OPENBLAS_NUM_THREADS` to the number of allocated cores and benchmark.

All output paths are relative to the working directory or `root` in
`floquet.in`; no file is written inside the installation directory.

## PBS example

```bash
#!/bin/bash
#PBS -N floquet_soc
#PBS -l select=1:ncpus=4:mem=8gb
#PBS -l walltime=04:00:00

cd "$PBS_O_WORKDIR"
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OMP_NUM_THREADS=4

floquet-soc check
floquet-soc run
```

## Slurm example

```bash
#!/bin/bash
#SBATCH --job-name=floquet_soc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00

cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

floquet-soc check
floquet-soc run
```

Replace resource requests with values appropriate for your cluster and queue
policy. For large Wannier models, start with `calc_mode = fast` and
`output_level = minimal` to estimate runtime, then run `standard` or
`rigorous`; `resume = true` reuses matching `field_scan` checkpoints.

## Verifying the installation

```bash
floquet-soc --version
floquet-soc example --outdir example_check
cd example_check
floquet-soc check
floquet-soc run
```

The example generates its own two-band Wannier90 model and finishes in a few
seconds. A `PASS` under `export_validation` in `results/result.json` confirms
that the installation and the effective-Hamiltonian read-back work correctly.

## Public graphene example

The source distribution includes `examples/graphene/`, a complete public
calculation (circularly polarized light on graphene, `t = 2.7 eV`,
`hbar omega = 20 eV`, `gamma = 0.3`) with a Chinese-annotated `floquet.in`,
its Wannier90 input files, the expected results and the independent
WannierTools verification data. From `examples/graphene/` run:

```bash
floquet-soc run
```

It writes `results/bands_comparison.png` plus the numerical band data,
`result.json`, `gap_report.csv` and the exported `wannier90_hr.dat`.
WannierTools is **not** required to install or run Floquet-SOC; it is not
bundled, not linked and never generates `wt.in`. The files under
`examples/graphene/wanniertools/` document an external verification that was
run separately with WannierTools 2.7.1, and their `wt.in` is a hand-written
input kept only with the example.
