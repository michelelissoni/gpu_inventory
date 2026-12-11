#!/bin/bash
#SBATCH --job-name=gpu_probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#
# gpu_probe.sh - record the hardware of the GPU node this job runs on.
#
# Run it INSIDE a job on a GPU node (it needs 1 GPU, ~1 minute):
#     sbatch -p <partition> --gres=gpu:1 gpu_probe.sh <output_dir> [--minutes N] [--software /path/to/gpu_inventory.py]
#     srun   -p <partition> --gres=gpu:1 -t 5 bash gpu_probe.sh <output_dir>
# or let gpu_inventory.py --submit-probes do it for you.
#
#   --minutes N     the job's time limit (default 5); the software scan is fitted inside it
#   --software PY   also scan the Python environments of this node and test PyTorch/TensorFlow/JAX
#                   on the GPU, using gpu_inventory.py (path PY); results in <node>.pyenv.json
#
# <output_dir> must be on a filesystem shared with the login node (e.g. under $HOME).
# Writes <output_dir>/<node>.probe as key=value lines; gpu_inventory.py reads them.
# The hardware part only queries nvidia-smi, lscpu, df, /sys and /etc/os-release, and sends
# one HEAD request each to huggingface.co and pypi.org to test internet access.
# It is written before the optional software scan starts, so it is kept even if the scan
# runs out of time.

set -u
OUT="${PROBE_DIR:-$PWD/gpu_probe_results}"
MINUTES=5
SOFTWARE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --minutes)  MINUTES="${2:-5}"; shift 2 ;;
        --software) SOFTWARE="${2:-}"; shift 2 ;;
        *)          OUT="$1"; shift ;;
    esac
done
mkdir -p "$OUT" || { echo "cannot create $OUT" >&2; exit 1; }
NODE="${SLURMD_NODENAME:-$(hostname -s)}"
TMPF="$OUT/.${NODE}.$$.tmp"
TO="${PROBE_TIMEOUT:-20}"

T() { timeout "$TO" "$@" 2>/dev/null; }
kv() { printf '%s=%s\n' "$1" "$(printf '%s' "$2" | tr -d '\n' | sed 's/^ *//; s/ *$//')"; }
have() { command -v "$1" >/dev/null 2>&1; }

{
kv node "$NODE"
kv hostname "$(hostname -s)"
kv date_utc "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
kv job_id "${SLURM_JOB_ID:-}"

# ---------------------------------------------------------------- GPU
if have nvidia-smi; then
    q=$(T nvidia-smi -i 0 --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max \
          --format=csv,noheader,nounits | head -1)
    IFS=',' read -r g_name g_mem g_drv g_pgen g_pwid <<<"$q"
    kv gpu_name "${g_name:-}"
    kv gpu_mem_mib "${g_mem:-}"
    kv driver "${g_drv:-}"
    kv pcie_gen "${g_pgen:-}"
    kv pcie_width "${g_pwid:-}"
    kv compute_cap "$(T nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | head -1)"
    kv mig_mode "$(T nvidia-smi -i 0 --query-gpu=mig.mode.current --format=csv,noheader | head -1)"
    kv cuda "$(T nvidia-smi | grep -o 'CUDA Version: *[0-9.]*' | grep -o '[0-9.]*$' | head -1)"
    kv gpus_visible "$(T nvidia-smi -L | grep -c '^GPU')"
    # NVLink: works with a single allocated GPU (reports that GPU's own links)
    if nvl=$(timeout "$TO" nvidia-smi nvlink -s -i 0 2>/dev/null); then
        kv nvlink_status ok
        kv nvlink_links "$(grep -cE 'Link [0-9]+: *[0-9.]+ *GB/s' <<<"$nvl")"
        kv nvlink_gbps "$(grep -oE 'Link [0-9]+: *[0-9.]+ *GB/s' <<<"$nvl" | grep -oE '[0-9.]+ *GB/s' \
                          | awk '{s+=$1} END {if (NR) printf "%.1f", s}')"
    else
        kv nvlink_status failed
    fi
fi

# ---------------------------------------------------------------- CPU / OS
kv cpu_model "$(lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -1)"
kv os "$( . /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-}")"

# ---------------------------------------------------------------- local scratch
best_path=""; best_k=0; best_type=""
for d in "${SLURM_TMPDIR:-}" "${TMPDIR:-}" /tmp /local /localscratch /local_scratch /lscratch \
         /scratch/local /scratch_local /tmp_local /mnt/local /mnt/scratch /nvme /raid /ssd; do
    [ -n "$d" ] && [ -d "$d" ] || continue
    line=$(T df -P -T -k "$d" | tail -1)
    set -- $line
    [ $# -ge 7 ] || continue
    case "$2" in nfs*|lustre|gpfs|beegfs|cifs|smb*|wekafs|ceph*|panfs|fuse*|autofs) continue ;; esac
    if [ "${3:-0}" -gt "$best_k" ] 2>/dev/null; then best_k=$3; best_path=$d; best_type=$2; fi
done
if [ -n "$best_path" ]; then
    kv scratch_path "$best_path"
    kv scratch_fstype "$best_type"
    kv scratch_gib "$(awk -v k="$best_k" 'BEGIN {printf "%.1f", k/1048576}')"
fi
kv nvme_count "$(ls -d /sys/class/nvme/nvme* 2>/dev/null | wc -l)"

# ---------------------------------------------------------------- network (sysfs, no privileges needed)
ports=0; rmax=0; rtot=0; layers=""
for p in /sys/class/infiniband/*/ports/*; do
    [ -r "$p/state" ] || continue
    grep -q ACTIVE "$p/state" || continue
    r=$(awk '{print $1}' "$p/rate" 2>/dev/null); r=${r:-0}
    l=$(cat "$p/link_layer" 2>/dev/null)
    ports=$((ports + 1))
    rtot=$(awk -v a="$rtot" -v b="$r" 'BEGIN {print a + b}')
    rmax=$(awk -v a="$rmax" -v b="$r" 'BEGIN {print (b > a ? b : a)}')
    case " $layers " in *" $l "*) ;; *) layers="$layers $l" ;; esac
done
kv rdma_ports "$ports"
if [ "$ports" -gt 0 ]; then
    kv rdma_rate_max "$rmax"
    kv rdma_total "$rtot"
    kv rdma_link_layers "$(echo $layers | tr ' ' '/')"
fi
if [ -d /sys/module/nvidia_peermem ] || [ -d /sys/module/nv_peer_mem ]; then
    kv gdr_module yes
else
    kv gdr_module no
fi
emax=0
for n in /sys/class/net/*; do
    case "$(basename "$n")" in lo|ib*|docker*|veth*|virbr*) continue ;; esac
    [ "$(cat "$n/operstate" 2>/dev/null)" = up ] || continue
    s=$(cat "$n/speed" 2>/dev/null) || continue
    [ "${s:-0}" -gt "$emax" ] 2>/dev/null && emax=$s
done
[ "$emax" -gt 0 ] && kv eth_max_gbps "$(awk -v s="$emax" 'BEGIN {printf "%g", s/1000}')"
kv cxi_count "$(ls -d /sys/class/cxi/cxi* 2>/dev/null | wc -l)"

# ---------------------------------------------------------------- internet access from the compute node
if have curl; then
    for pair in huggingface:https://huggingface.co pypi:https://pypi.org/simple/; do
        name=${pair%%:*}; url=${pair#*:}
        code=$(curl -s -o /dev/null -I --max-time 8 -w '%{http_code}' "$url" 2>/dev/null)
        if [ -n "$code" ] && [ "$code" != 000 ]; then kv "internet_$name" yes; else kv "internet_$name" no; fi
    done
fi

# ---------------------------------------------------------------- containers on compute node
kv containers "$(for c in apptainer singularity enroot podman; do have $c && printf '%s ' $c; done)"
} > "$TMPF" && mv -f "$TMPF" "$OUT/$NODE.probe"

echo "probe written to $OUT/$NODE.probe"
cat "$OUT/$NODE.probe"

# ---------------------------------------------------------------- optional: Python environments
if [ -n "$SOFTWARE" ]; then
    # seconds left in this job, minus a safety margin
    BUDGET=$(( MINUTES * 60 - SECONDS - 45 ))
    PYOUT="$OUT/$NODE.pyenv.json"
    note() { printf '{"node": "%s", "rows": [], "problems": ["%s"]}\n' "$NODE" "$1" > "$PYOUT"; }
    if [ "$BUDGET" -lt 30 ]; then
        note "software scan skipped: only ${BUDGET}s left in a ${MINUTES}-minute job (use a longer --probe-time)"
    elif ! command -v python3 >/dev/null 2>&1; then
        note "software scan skipped: python3 not found on the node"
    elif [ ! -r "$SOFTWARE" ]; then
        note "software scan skipped: $SOFTWARE not readable from the node"
    else
        rm -f "$PYOUT"
        timeout $(( BUDGET + 20 )) python3 "$SOFTWARE" --python-scan-only "$PYOUT" \
            --python-scan-budget "$BUDGET" --gpu-test \
            || [ -s "$PYOUT" ] || note "software scan failed or timed out (see slurm-${SLURM_JOB_ID:-?}.out)"
        echo "software scan written to $PYOUT"
    fi
fi
