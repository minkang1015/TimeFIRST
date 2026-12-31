# TimeFIRST environment setup

Start with a clean checkout on x86-64 Linux, CPython 3.12 (tested on 3.12.3),
the venv module, Git and native Python build tools. For generation, use an
NVIDIA driver compatible with CUDA 12.8. Allow space for separate CUDA
environments, upstream checkouts, datasets, model checkpoints and generated
events. Use a filesystem with enough free space for all stages.

## Installation

Run commands from the root of this repository. To prepare every environment:

```bash
python3.12 setup/install.py
python3.12 setup/install.py --check
source .venv/kaggle/bin/activate
```

For a smaller run, list only the environments you need:

```bash
python3.12 setup/install.py core rtf
python3.12 setup/install.py --check core rtf
```

The core interpreter at `.venv/kaggle/bin/python` handles preprocessing,
temporal scaffolds and evaluation. For optional plotting, install Matplotlib
in that environment (`.venv/kaggle/bin/python -m pip install matplotlib==3.11.2`).
Each generator runs from its own `baselines/<model>/venv/bin/python` and
reads its upstream sources in `baselines/<model>/repo`. ClavaDDPM uses
that directory directly. The other six model packages are editable installs.
No data, pretrained weights or original upstream repositories are bundled.

The package lists under [setup/requirements](setup/requirements) record
the effective versions from the training and evaluation environments.
Shared CUDA packages are installed separately in each environment to avoid
depending on an absolute path into a different generator's environment.
Torch wheels use the CUDA 12.8 index and the PyG extensions use the
PyTorch 2.9 CUDA 12.8 wheel listing. TabularARGN uses Torch 2.11 while
the other generators use Torch 2.9.1. The RGCLD environment also needs
a pinned SyntheRela Git revision.

The installer passes `--no-deps` because the upstream projects specify
incompatible historical requirements. It installs the recorded dependency
sets explicitly. Only the RCTGAN environment needs the Python version
override for its original package, RDT and SDMetrics. Build isolation may
download build backends. Installation requires network access to GitHub
and package indexes or equivalent mirrors with these versions available.

## Source verification

[upstreams.txt](setup/upstreams.txt) records the repository name and
commit of each model. Each clone retains its upstream license and notices.
Review the upstream terms before use or redistribution, especially for
ClavaDDPM and RDBDiff, whose pinned trees have no top-level license file.
[adapt.py](setup/adapt.py) makes the following local edits to pinned
checkouts and checks Git blob IDs before and after every edit.

| Model | Experimental changes |
| --- | --- |
| ClavaDDPM | Stop after training when requested and initialize the clustering index outside the conditional branch. |
| RCTGAN | Use pandas concatenation and collect generated batches before inverse transformation. |
| RDBDiff | Separate sampling seeds and output folders, and allow external evaluation. |
| RelDiff | Cast order tensors to float and handle values without decimal places. |
| RGCLD | Remove the unsupported scheduler verbosity argument. |
| REaLTabFormer, TabularARGN | Use the pinned upstream sources unchanged. |

The installer fails on a different upstream revision or unexpected contents
of a patch target. Use a fresh checkout if local edits must be retained.
The read-only `--check` mode verifies the pinned revisions, edited files,
Python version and recorded package versions. It does not perform training,
test GPU availability, or guarantee bitwise agreement across hardware.
