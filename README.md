# GPU inventory tools

These scripts describe the GPU resources you can use on a Slurm cluster, so that collaborators
know what jobs you can run for them.

- **`gpu_inventory.py`** runs on a login node. It collects GPU node types, partitions, QoS,
  quotas, installed software and network access, and saves them as tables in an output folder.
- **`gpu_probe.sh`** runs inside short GPU jobs submitted by `gpu_inventory.py`, to measure what
  a login node can't see (GPU model and memory, NVLink, driver, …). You don't run it yourself.
- **`gpu_report.py`** turns that output into a report, on screen or as an XLSX file, and merges
  reports from different systems.

They need Python 3.6 or later and nothing else. Values they can't determine are shown as `NA`,
never guessed.

## Before you start

Put the three files in one folder under your home directory and run them from there. The probe
results must be visible from the compute nodes, which your home directory almost always is.

## Step 1: run with probe jobs

```bash
python3 gpu_inventory.py --submit-probes --outdir my_site_inventory
```

`--outdir` names the output folder (default: `gpu_inventory_<date-time>`, a new one at every
run). With several clusters, it gets one subfolder per cluster.

This run also submits one short job (1 GPU, 5 minutes) per GPU node type. These jobs are
charged to your allocation like any other (as whole nodes on partitions that only allocate whole
nodes), and the run also loads Python modules on the login node for up to 5 minutes. If your site
has its own rules for submitting jobs, adapt the probe jobs with:

- `--clusters NAME`: the GPU nodes are on another Slurm cluster (you submit with `--clusters`/`-M`).
- `--probe-partition VALUE`: the value for `sbatch -p` (default: the shortest partition you can
  use). `G2=VALUE` sets it for one node type only.
- `--sbatch-args "..."`: any other option, e.g. an account or a QoS.
- `--probe-time MINUTES`: if the partition's time limit is under 5 minutes.

```bash
python3 gpu_inventory.py --submit-probes --outdir my_site_inventory --clusters gpu \
                         --probe-partition hi --sbatch-args "--qos=gpu_hi_normal"
```

Anything that couldn't be collected is listed on screen and in `problems.txt`. The probe
results are not in the output folder yet: step 3 adds them.

## Step 2: wait for the probe jobs

```bash
squeue -u $USER -n gpu_probe        # add -M <cluster> if you used --clusters
```

Don't run `--submit-probes` again while they are queued, or they will be submitted twice.

## Step 3: run again, without probe jobs

```bash
python3 gpu_inventory.py --outdir my_site_inventory    # same --clusters as in step 1
```

This overwrites the folder of step 1, now with the probe results.

## Step 4: make the report

```bash
python3 gpu_report.py my_site_inventory --xlsx my_site.xlsx --poc "Jane Doe, jane.doe@uni.edu"
```

The XLSX file has one sheet per category. `--poc` fills in the Contact person column. Leave out
`--xlsx` to see the report on screen.

## Step 5: merge reports from several systems

```bash
python3 gpu_report.py my_site_inventory --system siteA --poc "..." --xlsx siteA.xlsx   # on system A
python3 gpu_report.py my_site_inventory --system siteB --poc "..." --xlsx siteB.xlsx   # on system B
python3 gpu_report.py siteA.xlsx siteB.xlsx --xlsx all_sites.xlsx                     # anywhere
```

## Likely issues

- **"No GPU nodes found"**: they are probably on another Slurm cluster (see
  `sacctmgr show cluster`). Use `--clusters`.
- **`sbatch` rejects the probe jobs**: the error is in the problems list. Use `--probe-partition`
  and `--sbatch-args` to match how you normally submit a GPU job.
- **GPU columns stay `NA` for a node type**: it wasn't probed. Run step 1 again: only node types
  without results get a new probe job.
- **PyTorch "not installed", though you use it**: your own packages (`pip install --user`) aren't
  counted, since collaborators can't use them. They are listed separately in the software section.
- **A report can't be merged**: it was made by a version of `gpu_report.py` with another report
  layout; the error says what to do. Don't delete a report's hidden `_meta` sheet.

## More information

```bash
python3 gpu_inventory.py --help
python3 gpu_report.py --help
```

`--version` shows the version of a script. Always use the three files from the same version.

`my_access.csv`, in the inventory folder, holds your personal accounts and usage. Leave it out if
you share the folder.

## Limitations

- Slurm only. Other schedulers (PBS, LSF, …) are not supported.
- NVIDIA GPUs only: the probe jobs use `nvidia-smi`, so on other GPUs the hardware columns stay
  `NA`. GPU nodes are recognized by their Slurm GPU resources (`gres/gpu`).
- The module scan needs Lmod or Environment Modules. `--probe-software` also needs Python 3.6 or
  later on the GPU nodes.
- Quotas are read with `lfs quota` (Lustre), `mmlsquota` (GPFS) and `quota`. Site-specific quota
  tools are only listed, not read.
- Some features have so far been tested only on a simulated Slurm cluster: detection of several
  clusters, `--probe-software` and its GPU test, GPFS and Lustre quotas.
  
## Author

Michele Lissoni, LIRA, Observatoire de Paris (michele.lissoni@obspm.fr)

The code was written using Claude Opus 5.5, an AI model by Anthropic, in December 2026.
