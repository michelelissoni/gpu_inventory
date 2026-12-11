#!/usr/bin/env python3
"""
gpu_inventory.py - inventory of the GPU nodes of a Slurm cluster, run from a login node.

It collects what collaborators need in order to know which GPU jobs can run on the
cluster, and writes it as tidy tables in one output folder (default: gpu_inventory_<date-time>; when several
Slurm clusters are inventoried, the folder has one subfolder per cluster, holding these files):

    <outdir>/gpu_nodes.csv    one row per distinct GPU node configuration
    <outdir>/partitions.csv   GPU partitions: limits, access, current load
    <outdir>/qos.csv          QoS limits that apply to GPU work
    <outdir>/my_access.csv    YOUR accounts, allocation and usage (personal; drop it when sharing)
    <outdir>/storage.csv      filesystems and your quotas
    <outdir>/software.csv     scheduler settings, containers, modules, network access
    <outdir>/python_envs.csv  Python environments available through modules (and shared conda
                              environments) with their PyTorch / TensorFlow / JAX versions
    <outdir>/python_envs_gpu_nodes.csv   the same, as seen on the GPU nodes, with a GPU test
                              (only with --submit-probes --probe-software)
    <outdir>/report.md        all tables in Markdown (easy to paste or share)
    <outdir>/report.txt       all tables as plain text (printed to the terminal with --verbose)
    <outdir>/problems.txt     what could not be collected, and why (also shown in the terminal)

Numeric cells contain only the number; the unit is in the column header.
"NA" (change with --na) means the value could not be determined.
"unlimited" means no limit is configured at that level.

Only read-only commands that ordinary users are normally allowed to run are used
(scontrol show, sinfo, squeue, sacctmgr show, sshare, sreport, df, lfs quota,
mmlsquota, quota, module avail/spider/load). Every command has a timeout, and any failure
just produces NA (and a line in problems.txt). Nothing is written outside the output
directory and the probe directory.

Python scan: on the login node, each Python-providing module (Python, Anaconda/Miniforge,
PyTorch, TensorFlow, JAX; newest 3 versions of each by default) is loaded in its own
throwaway login shell, and the versions of the installed frameworks are read from the
package metadata, without importing them. Modules that need others loaded first are
retried with the prerequisites Lmod names, then after 'module purge'. Shared conda
environments (not owned by you, not under your home) are included. The scan stops at
--python-scan-budget seconds (default 300). Packages under your home directory (e.g. pip
install --user) are not counted, since collaborators cannot use them; they are named in the
Notes column instead.

Details that only a GPU node can reveal (GPU memory, NVLink, CPU model, local NVMe,
InfiniBand, driver/CUDA version, internet access from compute nodes) come from the
companion script gpu_probe.sh, which runs inside a short job. No job is submitted
unless you pass --submit-probes.

Usage
    python3 gpu_inventory.py                    # login-node information only
    python3 gpu_inventory.py --submit-probes    # also submit one 5-minute, 1-GPU probe job per node type
    python3 gpu_inventory.py                    # rerun once the probes have finished: results in
                                                #   ./gpu_probe_results are merged automatically
    python3 gpu_inventory.py --wait-times 7     # add queue-wait statistics for the last 7 days (sacct)
    python3 gpu_inventory.py --clusters gpu     # a specific Slurm cluster (as for sbatch --clusters)

Several Slurm clusters: by default the script asks 'sacctmgr show cluster' which clusters exist,
counts the GPU nodes of each (scontrol -M <cluster>) and inventories every cluster that has some,
writing one subfolder per cluster inside the output folder. All Slurm commands then get -M <cluster> (sacctmgr and
sreport a cluster filter). Probe results for a cluster other than the login node's default are
kept in <probe-dir>/<cluster>/.
    python3 gpu_inventory.py --submit-probes --probe-software    # probes also scan Python environments
                                                #   on the GPU nodes and test the frameworks on the GPU
    python3 gpu_inventory.py --submit-probes --probe-time 3      # shorter probe jobs (default 5 min,
                                                #   15 with --probe-software)

If your site's sbatch expects other values after -p than Slurm's partition names (some sites
wrap sbatch in their own script), set them by hand, for all node groups or per group:
    python3 gpu_inventory.py --submit-probes --probe-partition gpu_debug
    python3 gpu_inventory.py --submit-probes --probe-partition G1=short_a100 --probe-partition G2=short_h100

Requires Python >= 3.6, standard library only.
"""

import argparse
import csv
import datetime
import glob
import grp
import json
import os
import pwd
import re
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

NA = "NA"            # placeholder for unknown values (overridden by --na)
UNL = "unlimited"    # no limit configured
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- helpers

PROBLEMS = []         # problems to report at the end (and in problems.txt)


def problem(msg):
    if msg not in PROBLEMS:
        PROBLEMS.append(msg)


warn = problem


SLURM_M = None        # Slurm cluster being inventoried, when it is not the login node's default
M_COMMANDS = ("scontrol", "sinfo", "squeue", "sacct", "sshare", "sbatch")   # these take -M <cluster>


def _exec(cmd, timeout, merge):
    """Run a command without a shell. Return (rc, stdout, stderr, reason-if-failed).
    Slurm commands are sent to cluster SLURM_M (with -M) when one is selected."""
    if SLURM_M and cmd and cmd[0] in M_COMMANDS and not (
            cmd[0] == "scontrol" and len(cmd) > 2 and cmd[2].startswith("hostlist")):
        cmd = [cmd[0], "-M", SLURM_M] + list(cmd[1:])
    try:
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT if merge else subprocess.PIPE,
                           timeout=timeout, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return None, None, None, "timed out after %d s" % timeout
    except FileNotFoundError:
        return None, None, None, "command not found"
    except Exception as e:
        return None, None, None, "%s: %s" % (type(e).__name__, e)
    if p.returncode != 0:
        msg = ((p.stderr or "") if not merge else (p.stdout or "")).strip().splitlines()
        return p.returncode, p.stdout, p.stderr, "exit code %d%s" % (
            p.returncode, (": " + msg[0][:200]) if msg else "")
    return p.returncode, p.stdout, p.stderr, None


_SHARED = {}


def shared(key, fn):
    """Login-node work that does not depend on the Slurm cluster: run once, reuse for every cluster
    (its problems are reported again for each cluster)."""
    if key in _SHARED:
        for p in _SHARED[key][1]:
            problem(p)
    else:
        n = len(PROBLEMS)
        val = fn()
        _SHARED[key] = (val, PROBLEMS[n:])
    return _SHARED[key][0]


def run_rc(cmd, timeout=30, merge=False):
    """Return (returncode, stdout) or (None, None) if the command could not run."""
    rc, out, _, _ = _exec(cmd, timeout, merge)
    return rc, out


def run(cmd, timeout=30, what=None):
    """Return stdout, or None if the command failed or timed out.
    If `what` is given, a failure is recorded as a problem under that heading."""
    rc, out, _, reason = _exec(cmd, timeout, False)
    if reason:
        if what:
            problem("%s: '%s' %s" % (what, " ".join(cmd[:4]) + (" ..." if len(cmd) > 4 else ""), reason))
        return None
    return out


def which(c):
    return shutil.which(c)


def to_float(x):
    try:
        return float(str(x).strip().rstrip("*"))
    except (TypeError, ValueError):
        return None


def to_int(x):
    f = to_float(x)
    return int(round(f)) if f is not None else None


def fmt(x, nd=1):
    """Format a number (or pass a string through); None -> placeholder."""
    if x is None:
        return NA
    if isinstance(x, str):
        return x if x.strip() else NA
    if isinstance(x, bool):
        return "yes" if x else "no"
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    out = ("{:.%df}" % nd).format(x).rstrip("0").rstrip(".")
    return "0" if out in ("", "-0") else out


def yesno(b):
    return NA if b is None else ("yes" if b else "no")


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def mem_to_gib(s):
    """Slurm memory string ('500G', '512000M', '1T', plain = MB) -> GiB."""
    if s is None:
        return None
    m = re.match(r"^\s*([\d.]+)\s*([KMGTP]?)\s*$", str(s), re.I)
    if not m:
        return None
    unit = (m.group(2) or "M").upper()
    return float(m.group(1)) * {"K": 1 / 1024 ** 2, "M": 1 / 1024, "G": 1,
                                "T": 1024, "P": 1024 ** 2}[unit]


def slurm_hours(s):
    """Slurm time string -> hours (float), UNL, or None if not set/unparseable."""
    if s is None:
        return None
    s = s.strip()
    if not s or s.upper() in ("NONE", "N/A", "(NULL)", "UNKNOWN"):
        return None
    if s.upper() in ("UNLIMITED", "INFINITE"):
        return UNL
    days = 0
    try:
        if "-" in s:
            d, s = s.split("-", 1)
            days = int(d)
            nums = [int(x) for x in s.split(":")]
            h, m, sec = (nums + [0, 0, 0])[:3]
        else:
            nums = [int(x) for x in s.split(":")]
            if len(nums) == 1:
                h, m, sec = 0, nums[0], 0
            elif len(nums) == 2:
                h, m, sec = 0, nums[0], nums[1]
            else:
                h, m, sec = nums[:3]
    except ValueError:
        return None
    return days * 24 + h + m / 60.0 + sec / 3600.0


def kv_split(line):
    """Parse a 'scontrol show ... -o' line (Key=Value Key=Value ...)."""
    d = {}
    for part in re.split(r"\s+(?=[A-Z][A-Za-z0-9_/]*=)", line.strip()):
        if "=" in part:
            k, v = part.split("=", 1)
            d[k] = v.strip()
    return d


def parse_tres(s):
    d = {}
    if not s or s.startswith("(null)"):
        return d
    for item in s.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            d[k.strip()] = v.strip()
    return d


def tres_gpus(d):
    if "gres/gpu" in d:
        return to_int(d["gres/gpu"])
    typed = [to_int(v) for k, v in d.items() if k.startswith("gres/gpu:")]
    typed = [x for x in typed if x is not None]
    return sum(typed) if typed else None


def tres_limit(tres_str, key):
    """Limit from a TRES limit string: missing/empty -> UNL, else number."""
    d = parse_tres(tres_str)
    if key == "gpu":
        v = tres_gpus(d)
        return UNL if v is None else v
    v = d.get(key)
    return UNL if v is None else (to_int(v) if to_int(v) is not None else v)


def parse_gres(s):
    """'gpu:h100:4(S:0-1),gpu:1g.10gb:2' -> [('h100', 4), ('1g.10gb', 2)]."""
    res = []
    if not s or s.startswith("(null)"):
        return res
    s = re.sub(r"\([^)]*\)", "", s)
    for ent in s.split(","):
        parts = ent.strip().split(":")
        if not parts or parts[0] != "gpu":
            continue
        parts = [p for p in parts[1:] if p and p != "no_consume"]
        cnt = 1
        if parts and re.match(r"^\d+$", parts[-1]):
            cnt = int(parts.pop())
        if cnt > 0:
            res.append((":".join(parts) or None, cnt))
    return res


def split_list(s):
    if not s or s.upper() in ("(NULL)", "N/A", "NONE"):
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def percentile(vals, q):
    vals = sorted(vals)
    if not vals:
        return None
    k = (len(vals) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


# --------------------------------------------------------------------------- Slurm

def slurm_config():
    out = run(["scontrol", "show", "config"], 30, what="Scheduler settings")
    cfg = {}
    for line in (out or "").splitlines():
        m = re.match(r"^(\S+)\s+=\s+(.*)$", line)
        if m:
            cfg[m.group(1)] = m.group(2).strip()
    return cfg


BAD_STATES = ("DOWN", "DRAIN", "FAIL", "MAINT", "NOT_RESPONDING", "FUTURE", "INVAL", "UNKNOWN")


def get_gpu_nodes(what="GPU node table"):
    out = run(["scontrol", "show", "node", "-o"], 120, what=what)
    if out is None:
        return None
    nodes = []
    for line in out.splitlines():
        if not line.startswith("NodeName="):
            continue
        d = kv_split(line)
        gpus = parse_gres(d.get("Gres", ""))
        if not gpus:
            n = tres_gpus(parse_tres(d.get("CfgTRES", "")))
            if n:
                gpus = [(None, n)]
        if not gpus:
            continue
        state = d.get("State", "").upper()
        feats = d.get("AvailableFeatures", d.get("Features", ""))
        alloc = d.get("AllocTRES")
        nodes.append({
            "name": d.get("NodeName"),
            "partitions": split_list(d.get("Partitions", "")),
            "gpus": gpus,
            "gpu_count": sum(c for _, c in gpus),
            "cpus": to_int(d.get("CPUTot")),
            "sockets": to_int(d.get("Sockets")),
            "cps": to_int(d.get("CoresPerSocket")),
            "tpc": to_int(d.get("ThreadsPerCore")),
            "mem_gib": mem_to_gib(d.get("RealMemory")),
            "tmp_gib": mem_to_gib(d.get("TmpDisk")),
            "features": set(split_list(feats)),
            "state": state,
            "ok": not any(b in state for b in BAD_STATES) and "*" not in state,
            "alloc_gpus": (tres_gpus(parse_tres(alloc)) or 0) if alloc is not None else None,
            "os": d.get("OS"),
        })
    return nodes


def gpu_desc(gpus):
    if len(gpus) == 1:
        return gpus[0][0] or "(untyped)"
    return "+".join("%s x%d" % (t or "(untyped)", c) for t, c in gpus)


def group_nodes(nodes):
    groups = {}
    for n in nodes:
        mem = n["mem_gib"] or 0
        tmp = n["tmp_gib"] or 0
        key = (gpu_desc(n["gpus"]), n["gpu_count"], n["cpus"], n["sockets"], n["cps"],
               n["tpc"], int(round(mem / 32.0)), int(round(tmp / 100.0)))
        groups.setdefault(key, []).append(n)
    out = []
    for key, ns in groups.items():
        ns.sort(key=lambda n: natural_key(n["name"]))
        parts = sorted({p for n in ns for p in n["partitions"]}, key=natural_key)
        feats = set.intersection(*[n["features"] for n in ns]) if ns else set()
        allocs = [n["alloc_gpus"] for n in ns if n["alloc_gpus"] is not None or n["ok"]]
        out.append({
            "nodes": ns, "names": [n["name"] for n in ns], "partitions": parts,
            "gpus": ns[0]["gpus"], "desc": key[0], "gpu_count": key[1],
            "cpus": key[2], "sockets": key[3], "cps": key[4], "tpc": key[5],
            "mem_gib": min((n["mem_gib"] for n in ns if n["mem_gib"]), default=None),
            "tmp_gib": min((n["tmp_gib"] for n in ns if n["tmp_gib"] is not None), default=None),
            "features": sorted(feats, key=natural_key),
            "in_service": sum(1 for n in ns if n["ok"]),
            "alloc_gpus": None if not allocs or any(a is None for a in allocs) else sum(allocs),
            "os": ns[0]["os"],
        })
    out.sort(key=lambda g: (g["partitions"][:1], natural_key(g["desc"]), g["names"][0]))
    for i, g in enumerate(out, 1):
        g["id"] = "G%d" % i
    return out


def hostlist(names):
    if len(names) == 1:
        return names[0]
    for sub in ("hostlistsorted", "hostlist"):
        out = run(["scontrol", "show", sub, ",".join(names)], 15)
        if out and out.strip():
            return out.strip()
    return ",".join(names)


def get_partitions():
    out = run(["scontrol", "show", "partition", "-o"], 30, what="Partition table")
    if out is None:
        return None
    parts = {}
    for line in out.splitlines():
        if line.startswith("PartitionName="):
            d = kv_split(line)
            parts[d["PartitionName"]] = d
    return parts


def get_assoc(user, cluster):
    fmt_ = "Cluster,Account,Partition,QOS,DefaultQOS,GrpTRES,GrpTRESMins,MaxTRES,MaxWall,MaxJobs,MaxSubmit"
    cmd = ["sacctmgr", "-n", "-P", "show", "assoc", "where", "user=" + user]
    if cluster:
        cmd.append("cluster=" + cluster)
    cmd.append("format=" + fmt_)
    out = run(cmd, 60, what="My associations (my_access table)")
    if out is None:
        return None
    keys = fmt_.split(",")
    rows = []
    for line in out.splitlines():
        if line.strip():
            vals = line.split("|")
            rows.append(dict(zip(keys, vals + [""] * (len(keys) - len(vals)))))
    return rows


def get_sshare(accounts, user):
    """Per account: account-level GrpTRESMins / GrpTRESRaw and my FairShare."""
    res = {}
    if not accounts:
        return res
    out = run(["sshare", "-n", "-P", "-A", ",".join(accounts),
               "-o", "Account,User,FairShare,GrpTRESMins,GrpTRESRaw"], 60,
              what="Allocation and fair-share (my_access table)")
    if out is None:
        return res
    for line in out.splitlines():
        f = line.split("|")
        if len(f) < 5:
            continue
        acct, usr = f[0].strip(), f[1].strip()
        r = res.setdefault(acct, {})
        if usr == "" and "limit" not in r:
            r["limit"] = parse_tres(f[3])
            r["raw"] = parse_tres(f[4])
        elif usr == user:
            r["fairshare"] = to_float(f[2])
    return res


def get_sshare_accounts():
    out = run(["sshare", "-n", "-P", "-U", "-o", "Account"], 30, what="My accounts (fallback via sshare)")
    if out is None:
        return None
    return sorted({l.strip() for l in out.splitlines() if l.strip()})


def get_sreport_gpu_hours(user, days=30):
    end = datetime.date.today()
    start = end - datetime.timedelta(days=days)
    out = run(["sreport", "-n", "-P", "-t", "Hours", "-T", "gres/gpu", "cluster",
               "UserUtilizationByAccount", "Users=" + user,
               "Start=" + start.isoformat(), "End=" + end.isoformat()]
              + (["Clusters=" + SLURM_M] if SLURM_M else []), 90,
              what="My GPU-hours (my_access table)")
    if out is None:
        return None
    res = {}
    for line in out.splitlines():
        f = line.split("|")
        if len(f) >= 6 and f[4].strip() == "gres/gpu":
            res[f[3].strip()] = (res.get(f[3].strip(), 0) or 0) + (to_float(f[-1]) or 0)
    return res


def get_qos():
    fields = "Name,Priority,MaxWall,MaxTRES,MaxTRESPU,MaxJobsPU,MaxSubmitPU,GrpTRES,Preempt,PreemptMode,Flags"
    out = run(["sacctmgr", "-n", "-P", "show", "qos", "format=" + fields], 60, what="QoS table")
    if out is None:
        return None
    keys = fields.split(",")
    rows = {}
    for line in out.splitlines():
        if line.strip():
            vals = line.split("|")
            d = dict(zip(keys, vals + [""] * (len(keys) - len(vals))))
            rows[d["Name"]] = d
    return rows


def job_counts(partitions):
    """Running / pending jobs per partition. None if squeue fails."""
    out = run(["squeue", "-h", "-t", "PD,R", "-o", "%P|%T"], 60, what="Job counts (partition table)")
    if out is None:
        return None
    counts = {p: {"PENDING": 0, "RUNNING": 0} for p in partitions}
    for line in out.splitlines():
        if "|" not in line:
            continue
        ps, st = line.rsplit("|", 1)
        for p in ps.split(","):
            if p in counts and st in counts[p]:
                counts[p][st] += 1
    return counts


def wait_stats(days, partitions, me):
    start = (datetime.datetime.now() - datetime.timedelta(days=days)).replace(microsecond=0)
    out = run(["sacct", "-a", "-X", "-n", "-P", "-S", start.isoformat(), "-E", "now",
               "-r", ",".join(partitions), "-o", "JobID,User,Partition,Eligible,Start,AllocTRES"],
              300, what="Queue-wait statistics")
    if out is None:
        return None
    waits, others = {}, {}
    for line in out.splitlines():
        f = line.split("|")
        if len(f) < 6:
            continue
        gpus = tres_gpus(parse_tres(f[5]))
        if not gpus:
            continue
        try:
            el = datetime.datetime.strptime(f[3], "%Y-%m-%dT%H:%M:%S")
            st = datetime.datetime.strptime(f[4], "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            continue
        if st < start or st < el:
            continue
        p = f[2]
        waits.setdefault(p, []).append((st - el).total_seconds() / 3600.0)
        if f[1] != me:
            others[p] = True
    return {p: {"median": statistics.median(w), "p90": percentile(w, 0.9), "n": len(w),
                "others": others.get(p, False)} for p, w in waits.items()}


# --------------------------------------------------------------------------- probes

PROBE_BAD = ("", "[N/A]", "[Not Supported]", "N/A", "NA", "[Unknown Error]")


def load_probes(d):
    probes = {}
    if not d or not os.path.isdir(d):
        return probes
    for f in glob.glob(os.path.join(d, "*.probe")):
        rec = {}
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if "=" in line:
                        k, v = line.rstrip("\n").split("=", 1)
                        v = v.strip()
                        if v not in PROBE_BAD:
                            rec[k.strip()] = v
        except OSError:
            continue
        for key in ("node", "hostname"):
            if rec.get(key):
                probes.setdefault(rec[key], rec)
    return probes


def load_pyenvs(d):
    """Python-scan results written by probe jobs run with --probe-software: {node: data}."""
    res = {}
    if not d or not os.path.isdir(d):
        return res
    for f in glob.glob(os.path.join(d, "*.pyenv.json")):
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            problem("Probe results: could not read " + f)
            continue
        for key in ("node", "hostname"):
            if data.get(key):
                res.setdefault(data[key], data)
    return res


def python_scan_only(args):
    """Internal mode used by gpu_probe.sh inside a probe job: scan Python environments on this node
    (and test the GPU frameworks with --gpu-test), write JSON to args.python_scan_only."""
    t_end = time.time() + args.python_scan_budget
    mods = None if args.no_modules else list_modules(timeout=max(10, int(args.python_scan_budget * 0.3)))
    remaining = t_end - time.time()
    res = scan_python_envs(mods, remaining * (0.6 if args.gpu_test else 1.0), args.python_scan_max)
    if args.gpu_test:
        gpu_test_envs(res["rows"], t_end - 10)
    res.update({"node": os.environ.get("SLURMD_NODENAME") or socket.gethostname().split(".")[0],
                "hostname": socket.gethostname().split(".")[0], "problems": PROBLEMS,
                "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    tmp = args.python_scan_only + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    os.replace(tmp, args.python_scan_only)


def probe_for_group(g, probes):
    """Probe results from a node of this group, or {} if none of its nodes was probed.
    Results are never borrowed from another group: the same Slurm GPU type label does not
    guarantee the same hardware (labels can be missing or generic)."""
    return next((probes[n] for n in g["names"] if n in probes), {})


def parse_partition_overrides(values):
    """--probe-partition values -> {None: default, 'G2': value, ...}."""
    res = {}
    for v in values:
        m = re.match(r"^(G\d+)\s*=\s*(.+)$", v.strip())
        if m:
            res[m.group(1)] = m.group(2).strip()
        elif v.strip():
            res[None] = v.strip()
    return res


def shortest_walltime_partition(names, parts, minutes):
    """Usable partition with the shortest MaxTime that still fits a probe job.
    Ties: higher PriorityTier first, then name. Unknown or unlimited MaxTime sorts last."""
    def key(pn):
        p = parts.get(pn, {})
        h = slurm_hours(p.get("MaxTime"))
        hours = h if isinstance(h, float) else float("inf")
        return (hours, -(to_int(p.get("PriorityTier")) or 0), natural_key(pn))
    fits = [pn for pn in names
            if not isinstance(slurm_hours(parts.get(pn, {}).get("MaxTime")), float)
            or slurm_hours(parts[pn]["MaxTime"]) * 60 >= minutes]
    return min(fits, key=key) if fits else None


def submit_probes(groups, access, parts, probe_dir, extra, probes, overrides, minutes, pyenvs):
    """Submit probe jobs; return [(group id, job id)]. pyenvs is None unless --probe-software."""
    script = os.path.join(SCRIPT_DIR, "gpu_probe.sh")
    if not os.path.isfile(script):
        warn("gpu_probe.sh not found next to this script; no probes submitted.")
        return []
    if not which("sbatch"):
        warn("sbatch not found; no probes submitted.")
        return []
    known = {g["id"] for g in groups}
    for gid in overrides:
        if gid is not None and gid not in known:
            warn("--probe-partition %s=...: there is no node group %s (groups: %s)"
                 % (gid, gid, ", ".join(sorted(known, key=natural_key))))
    os.makedirs(probe_dir, exist_ok=True)
    submitted = []
    for g in groups:
        has_hw = any(n in probes for n in g["names"])
        has_sw = pyenvs is not None and any(n in pyenvs for n in g["names"])
        if has_hw and (pyenvs is None or has_sw):
            continue
        if g["id"] in overrides or None in overrides:
            part = overrides.get(g["id"], overrides.get(None))
            how = "set with --probe-partition"
        else:
            usable = [p for p in g["partitions"] if access.get(p) != "no"]
            part = shortest_walltime_partition(usable, parts, minutes)
            how = "shortest walltime"
            if not part:
                warn("Probe for %s: no partition you can use with a %d-minute limit; skipped "
                     "(set one with --probe-partition %s=<value>)." % (g["id"], minutes, g["id"]))
                continue
        up = [n for n in g["nodes"] if n["ok"]]
        idle = [n for n in up if "IDLE" in n["state"] or "MIX" in n["state"]]
        target = (idle or up or g["nodes"])[0]["name"]
        types = {t for t, _ in g["gpus"]}
        gres = "gpu:%s:1" % next(iter(types)) if len(types) == 1 and None not in types else "gpu:1"
        cmd = (["sbatch", "-p", part, "-w", target, "--gres=" + gres, "-t", str(minutes),
                "-o", os.path.join(probe_dir, "slurm-%j.out")] + shlex.split(extra)
               + [script, probe_dir, "--minutes", str(minutes)]
               + (["--software", os.path.abspath(__file__)] if pyenvs is not None else []))
        rc, out = run_rc(cmd, 60, merge=True)
        out = (out or "").strip()
        if rc == 0:
            m = re.search(r"[Jj]ob\s+(\d+)", out) or re.search(r"\b(\d+)\s*$", out)
            submitted.append((g["id"], m.group(1) if m else "?"))
        elif rc is None:
            warn("Probe for %s: sbatch did not answer within 60 s; skipped." % g["id"])
        else:
            warn("Probe for %s: sbatch failed (-p %s [%s], node %s): %s"
                 % (g["id"], part, how, target, out[:300]))
    return submitted


# --------------------------------------------------------------------------- access

def my_identity():
    user = pwd.getpwuid(os.getuid()).pw_name
    groups = set()
    for gid in set(os.getgroups()) | {os.getgid()}:
        try:
            groups.add(grp.getgrgid(gid).gr_name)
        except KeyError:
            pass
    return user, groups


def partition_access(p, groups, accounts, qos, assoc_parts):
    """'yes' / 'no' / NA: can I submit to partition p?"""
    unknown = False
    ag = split_list(p.get("AllowGroups", "ALL"))
    if ag and "ALL" not in ag and not (set(ag) & groups):
        return "no"
    aa = split_list(p.get("AllowAccounts", "ALL"))
    if aa and "ALL" not in aa:
        if accounts is None:
            unknown = True
        elif not set(aa) & set(accounts):
            return "no"
    da = split_list(p.get("DenyAccounts", ""))
    if da and accounts is not None and accounts and set(accounts) <= set(da):
        return "no"
    aq = split_list(p.get("AllowQos", "ALL"))
    if aq and "ALL" not in aq:
        if qos is None:
            unknown = True
        elif not set(aq) & set(qos):
            return "no"
    if assoc_parts is not None and assoc_parts and p["PartitionName"] not in assoc_parts:
        return "no"
    return NA if unknown else "yes"


# --------------------------------------------------------------------------- storage

PARALLEL_FS = ("lustre", "gpfs", "beegfs", "wekafs", "cephfs", "ceph", "panfs", "fuse.weka",
               "vast", "fuse.ceph")
SYSTEM_MOUNTS = ("/", "/usr", "/opt", "/etc", "/var", "/proc", "/sys", "/dev", "/run", "/boot",
                 "/tmp")


def df_info(path):
    out = run(["df", "-P", "-T", "-k", path], 15)
    if not out:
        return None
    lines = out.strip().splitlines()
    if len(lines) < 2:
        return None
    f = lines[-1].split()
    if len(f) < 7:
        return None
    return {"device": f[0], "fstype": f[1], "size_k": to_float(f[2]), "used_k": to_float(f[3]),
            "avail_k": to_float(f[4]), "mount": " ".join(f[6:])}


def storage_candidates():
    cands = {}

    def add(path, label):
        cands.setdefault(path, []).append(label)

    for name, val in sorted(os.environ.items()):
        if not val.startswith("/") or ":" in val:
            continue
        if name == "HOME" or (
                re.search(r"SCRATCH|WORK|PROJECT|STORE|STORAGE|DATA|GROUP|NOBACKUP", name)
                and not name.endswith("_HOME")
                and not re.match(r"^(XDG_|LMOD|MODULE|CONDA|PYTHON|JAVA|CUDA|SLURM|OLD|_)", name)):
            add(val, "$" + name)
    for p in ("/scratch", "/work", "/project", "/projects", "/data", "/gpfs", "/lustre", "/fs",
              "/storage", "/nobackup", "/global", "/beegfs", "/home"):
        add(p, p)
    try:
        with open("/proc/mounts") as fh:
            for line in fh:
                f = line.split()
                if len(f) >= 3 and f[2] in PARALLEL_FS:
                    add(f[1].replace("\\040", " "), "mount")
    except OSError:
        pass
    return cands


def mounts_device_map():
    m = {}
    try:
        with open("/proc/mounts") as fh:
            for line in fh:
                f = line.split()
                if len(f) >= 3:
                    m[f[1]] = (f[0], f[2])
    except OSError:
        pass
    return m


def lustre_quota(user, mount):
    out = run(["lfs", "quota", "-q", "-u", user, mount], 30, what="Lustre quota on " + mount)
    if not out:
        return None
    toks = out.split()
    if mount in toks:
        toks = toks[toks.index(mount) + 1:]
    if len(toks) < 8:
        return None
    return {"used_k": to_float(toks[0]), "soft_k": to_float(toks[1]), "hard_k": to_float(toks[2]),
            "files": to_float(toks[4]), "fsoft": to_float(toks[5]), "fhard": to_float(toks[6])}


def gpfs_quotas(user):
    exe = which("mmlsquota") or ("/usr/lpp/mmfs/bin/mmlsquota"
                                 if os.access("/usr/lpp/mmfs/bin/mmlsquota", os.X_OK) else None)
    if not exe:
        return {}
    out = run([exe, "-Y", "-u", user], 60, what="GPFS quotas")
    if not out:
        return {}
    header, res = None, {}
    for line in out.splitlines():
        f = line.split(":")
        if len(f) > 3 and f[2] == "HEADER":
            header = f
            continue
        if header and len(f) == len(header):
            d = dict(zip(header, f))
            if d.get("quotaType") == "USR":
                res[d.get("filesystemName")] = {
                    "used_k": to_float(d.get("blockUsage")), "soft_k": to_float(d.get("blockQuota")),
                    "hard_k": to_float(d.get("blockLimit")), "files": to_float(d.get("filesUsage")),
                    "fsoft": to_float(d.get("filesQuota")), "fhard": to_float(d.get("filesLimit"))}
    return res


def generic_quotas(user):
    if not which("quota"):
        return {}
    out = run(["quota", "-w", "-p", "-u", user], 30)
    res = {}
    for line in (out or "").splitlines():
        f = line.split()
        if len(f) >= 8 and (f[0].startswith("/") or ":" in f[0]) and to_float(f[1]) is not None:
            res[f[0]] = {"used_k": to_float(f[1]), "soft_k": to_float(f[2]),
                         "hard_k": to_float(f[3]), "files": to_float(f[5]),
                         "fsoft": to_float(f[6]), "fhard": to_float(f[7])}
    return res


def quota_limit(q, soft, hard, scale):
    if not q:
        return None
    h, s = q.get(hard), q.get(soft)
    lim = h if h else s
    if lim is None:
        return None
    return UNL if lim == 0 else lim * scale


# --------------------------------------------------------------------------- software

MODULE_CATS = [
    ("CUDA toolkit modules", {"cuda", "cudatoolkit", "cuda-toolkit", "cuda_toolkit"}),
    ("cuDNN modules", {"cudnn"}),
    ("NCCL modules", {"nccl"}),
    ("PyTorch modules", {"pytorch", "torch", "py-torch", "pytorch-gpu"}),
    ("TensorFlow modules", {"tensorflow", "tensorflow-gpu", "py-tensorflow"}),
    ("JAX modules", {"jax", "py-jax", "jaxlib"}),
    ("Python / conda modules", {"python", "python3", "anaconda", "anaconda3", "miniconda",
                                "miniconda3", "miniforge", "miniforge3", "mamba", "micromamba",
                                "conda"}),
    ("MPI modules", {"openmpi", "mpich", "intel-mpi", "impi", "intelmpi", "mvapich", "mvapich2",
                     "hpcx", "hpc-x", "cray-mpich"}),
    ("NVIDIA HPC SDK modules", {"nvhpc", "nvhpc-hpcx", "nvhpc-nompi"}),
    ("Container runtime modules", {"apptainer", "singularity", "singularityce", "enroot",
                                   "charliecloud", "podman"}),
]


def list_modules(timeout=240):
    """All modules as 'Name/version' (Lmod 'spider', else 'avail'); None if there is no module system."""
    rc, out = run_rc(["bash", "-lc",
                      "type module >/dev/null 2>&1 || exit 97; "
                      "{ module -t spider || module -t avail; } 2>&1"], timeout, merge=True)
    if rc == 97:
        return None
    if rc is None or out is None:
        problem("Module scan: 'module spider/avail' did not complete within %d s" % timeout)
        return None
    mods = set()
    for line in out.splitlines():
        line = re.sub(r"\s*(\(.*?\)|<.*?>)\s*$", "", line.strip())
        m = re.match(r"^([A-Za-z0-9_.+-]+)/(\S+)$", line)
        if m and not line.endswith(":"):
            mods.add(m.group(1) + "/" + m.group(2))
    return sorted(mods, key=natural_key)


def module_inventory(mods):
    if mods is None:
        return None
    found = {c: set() for c, _ in MODULE_CATS}
    for mod in mods:
        name = mod.split("/")[0].lower()
        for cat, names in MODULE_CATS:
            if name in names:
                found[cat].add(mod)
    res = {}
    for cat, s in found.items():
        vals = sorted(s, key=natural_key)
        if not vals:
            res[cat] = "none found"
        elif len(vals) > 15:
            res[cat] = "; ".join(vals[-15:]) + "; (+%d older)" % (len(vals) - 15)
        else:
            res[cat] = "; ".join(vals)
    return res


# --------------------------------------------------------------------------- Python environments

# Framework detection, shared by the code that runs inside every Python found (Python 2.6+ and 3.x)
# and by the check of your ~/.local folders. Nothing is imported: for each folder it looks for the
# package directory or its install metadata. The version comes from the install metadata or, if
# there is none (source/egg installs), from the package's own version file.
PY_FUNCS = r"""
import sys, os, re, json
FW = [("torch", "torch", ("torch",)),
      ("tensorflow", "tensorflow", ("tensorflow", "tensorflow_gpu", "tensorflow_cpu", "tf_nightly",
                                    "intel_tensorflow")),
      ("jax", "jax", ("jax",)), ("jaxlib", "jaxlib", ("jaxlib",)),
      ("transformers", "transformers", ("transformers",))]
VFILES = {"torch": ("torch/version.py", r"^__version__\s*=\s*['\"]([^'\"]+)"),
          "jax": ("jax/version.py", r"^_version\s*=\s*['\"]([^'\"]+)"),
          "jaxlib": ("jaxlib/version.py", r"^_version\s*=\s*['\"]([^'\"]+)"),
          "transformers": ("transformers/__init__.py", r"^__version__\s*=\s*['\"]([^'\"]+)")}
def rd(f):
    try:
        h = open(f)
        try:
            return h.read()
        finally:
            h.close()
    except Exception:
        return None
def norm(n):
    return re.sub(r"[-_.]+", "_", n).lower()
def dists(p, names):
    d = {}
    for n in names:
        m = re.match(r"^(.+?)-(\d[^-]*?)(-py\d[^-]*)?(-[^-]+)?\.(dist-info|egg-info)$", n)
        if m:
            d.setdefault(norm(m.group(1)), m.group(2))
            continue
        m = re.match(r"^([^-]+)\.(egg-info|dist-info)$", n)
        if m:
            f = os.path.join(p, n)
            t = rd(os.path.join(f, "PKG-INFO")) or rd(os.path.join(f, "METADATA")) or rd(f)
            v = re.search(r"^Version:\s*(\S+)", t or "", re.M)
            if v:
                d.setdefault(norm(m.group(1)), v.group(1))
    return d
def scan_dir(p, found, extra):
    # Fill `found` with the frameworks in folder p (frameworks already in `found` are kept: the
    # first folder wins, as for import). If `extra` is a dict, also record CUDA builds in it.
    try:
        names = os.listdir(p)
    except Exception:
        return
    d = dists(p, names)
    for key, mod, dnames in FW:
        if key in found:
            continue
        has_dir = os.path.isfile(os.path.join(p, mod, "__init__.py"))
        ver = None
        for x in dnames:
            if norm(x) in d:
                ver = d[norm(x)]
                break
        if not has_dir and not ver:
            continue
        if not ver and key in VFILES:
            m = re.search(VFILES[key][1], rd(os.path.join(p, VFILES[key][0])) or "", re.M)
            ver = m.group(1) if m else None
        found[key] = ver or "unknown version"
        if extra is None:
            continue
        if key == "torch" and "torch_cuda" not in extra:
            t = rd(os.path.join(p, "torch", "version.py")) or ""
            m = re.search(r"^cuda\b[^=\n]*=\s*(?:['\"]([^'\"]*)['\"]|(None))", t, re.M)
            if m:
                extra["torch_cuda"] = m.group(1) or "cpu"
        if key == "tensorflow" and "tf_cuda" not in extra:
            t = rd(os.path.join(p, "tensorflow", "python", "platform", "build_info.py")) or ""
            m = re.search(r"['\"]cuda_version['\"]\s*:\s*['\"]([^'\"]*)['\"]", t)
            c = re.search(r"['\"]is_cuda_build['\"]\s*:\s*(True|False)", t)
            if m:
                extra["tf_cuda"] = m.group(1)
            elif c and c.group(1) == "False":
                extra["tf_cuda"] = "cpu"
    if extra is not None and "jax_cuda" not in extra:
        for k in d:
            if k.startswith("jax_cuda") and k.endswith("plugin"):
                extra["jax_cuda"] = d[k]
                break
"""

# Runs inside each Python: walks sys.path in import order. Folders under your home directory
# (e.g. pip install --user) are recorded separately as personal.
PY_MAIN = r"""
HOME = os.path.realpath(os.path.expanduser("~"))
try:
    import site
    USITE = os.path.realpath(site.getusersitepackages())
except Exception:
    USITE = None
def personal(p):
    rp = os.path.realpath(p)
    return bool(USITE and (rp == USITE or rp.startswith(USITE + os.sep))) or rp == HOME \
        or rp.startswith(HOME + os.sep)
r = {"python": sys.version.split()[0], "executable": sys.executable, "personal": {}}
for p in sys.path:
    if p and os.path.isdir(p):
        if personal(p):
            scan_dir(p, r["personal"], None)
        else:
            scan_dir(p, r, r)
print("PYSCAN " + json.dumps(r))
"""
PY_SNIPPET = PY_FUNCS + PY_MAIN
_PYF = {}
exec(PY_FUNCS, _PYF)       # the same functions, for use in this script


def personal_frameworks():
    """Frameworks in each ~/.local/lib/pythonX.Y/site-packages: [(X.Y, {framework: version})]."""
    res = []
    for d in sorted(glob.glob(os.path.expanduser("~/.local/lib/python*/site-packages")), key=natural_key):
        m = re.search(r"python(\d+\.\d+)", d)
        found = {}
        _PYF["scan_dir"](d, found, None)
        res.append((m.group(1) if m else d, found))
    return res


# Runs only inside probe jobs with --probe-software: really imports one framework and uses the GPU.
GPU_TEST_SNIPPET = r"""
import sys, os, json
fw = sys.argv[1]
r = {"framework": fw}
N = 256.0 ** 3
try:
    if fw == "torch":
        import torch
        r["version"] = torch.__version__
        r["cuda"] = torch.version.cuda
        r["gpus"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if r["gpus"]:
            x = torch.ones(256, 256, device="cuda")
            r["compute_ok"] = float((x @ x).sum()) == N
            try:
                v = torch.cuda.nccl.version()
                r["nccl"] = ".".join(str(i) for i in v) if isinstance(v, tuple) else str(v)
            except Exception:
                pass
    elif fw == "tensorflow":
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        r["version"] = tf.__version__
        try:
            r["cuda"] = tf.sysconfig.get_build_info().get("cuda_version")
        except Exception:
            pass
        g = tf.config.list_physical_devices("GPU")
        r["gpus"] = len(g)
        if g:
            with tf.device("/GPU:0"):
                x = tf.ones((256, 256))
                r["compute_ok"] = float(tf.reduce_sum(tf.matmul(x, x))) == N
    elif fw == "jax":
        import jax, jax.numpy as jnp
        r["version"] = jax.__version__
        g = [d for d in jax.devices() if d.platform in ("gpu", "cuda", "rocm")]
        r["gpus"] = len(g)
        if g:
            x = jnp.ones((256, 256))
            r["compute_ok"] = float((x @ x).sum()) == N
except Exception as e:
    r["error"] = "%s: %s" % (type(e).__name__, str(e).strip().splitlines()[0][:160] if str(e).strip() else "")
print("GPUTEST " + json.dumps(r))
"""

FRAMEWORK_MODULE_NAMES = set().union(*[n for c, n in MODULE_CATS if c in
                                       ("PyTorch modules", "TensorFlow modules", "JAX modules")])
CONDA_MODULE_NAMES = {"anaconda", "anaconda3", "miniconda", "miniconda3", "miniforge", "miniforge3",
                      "mamba", "conda"}
PYTHON_MODULE_NAMES = {"python", "python3"}

# Tries 'python3', 'python' (an alias defined by a module counts too) and every versioned
# 'python3.N' on PATH, and scans each distinct interpreter. Two commands are the same interpreter
# when they sit in the same folder and resolve to the same file (e.g. python3 -> python3.9).
PY_BODY = ('seen=" "; n=0; '
           'for c in python3 python $(compgen -c python3. 2>/dev/null | grep -E "^python3\\.[0-9]+$" '
           '| sort -u -V); do '
           'a=$(alias "$c" 2>/dev/null | sed -n "s/^alias [^=]*=\'\\{0,1\\}\\([^\' ]*\\).*/\\1/p"); '
           'p=${a:-$(type -P "$c")}; [ -n "$p" ] || continue; '
           'k="$(cd "$(dirname "$p")" 2>/dev/null && pwd -P)|$(readlink -f "$p")"; '
           'case "$seen" in *" $k "*) continue ;; esac; seen="$seen$k "; n=$((n + 1)); '
           'echo "PYCMD $c $k"; "$p" -c %s; done; [ "$n" -gt 0 ] || exit 83' % shlex.quote(PY_SNIPPET))
CONDA_BODY = ('C=$(command -v conda || command -v mamba); '
              'if [ -n "$C" ]; then echo "CONDA_BASE $("$C" info --base 2>/dev/null)"; '
              '"$C" env list 2>/dev/null | awk \'!/^#/ && NF {print "CONDA_ENV " $NF}\'; fi; ')


def _env_script(loads, purge, body):
    """Shell code: (optionally purge,) load modules, check the last one really loaded, run body."""
    s = ""
    if loads or purge:
        s += "type module >/dev/null 2>&1 || exit 80; "
    if purge:
        s += "module purge >/dev/null 2>&1; "
    if loads:
        s += "module load %s >/dev/null 2>&1 || exit 81; " % " ".join(shlex.quote(m) for m in loads)
        s += ("module -t list 2>&1 | awk -v n=%s 'index(tolower($0), tolower(n)) == 1 {f = 1} "
              "END {exit !f}' || exit 82; " % shlex.quote(loads[-1].split("/")[0] + "/"))
    return s + body


def _parse_tagged(out, tag):
    for line in (out or "").splitlines():
        if line.startswith(tag + " "):
            try:
                return json.loads(line[len(tag) + 1:])
            except ValueError:
                return None
    return None


def _all_pyscans(out):
    """PYSCAN results of every interpreter in a command's output, with its command name and key."""
    res, cmd, key = [], None, None
    for line in (out or "").splitlines():
        if line.startswith("PYCMD "):
            parts = line.split(" ", 2)
            cmd, key = parts[1], parts[2] if len(parts) > 2 else None
        elif line.startswith("PYSCAN "):
            try:
                d = json.loads(line[len("PYSCAN "):])
            except ValueError:
                continue
            d["_cmd"], d["_key"] = cmd, key
            res.append(d)
    return res


def _pick_pyscan(out, exclude=None):
    """The interpreter to report for an environment: among those not in `exclude` (the ones that
    exist without any module), or all of them if none is new, the one finding the most frameworks."""
    res = _all_pyscans(out)
    new = [d for d in res if not exclude or d.get("_key") not in exclude]
    res = new or res
    if not res:
        return None
    score = lambda d: sum(1 for k in ("torch", "tensorflow", "jax", "transformers") if d.get(k))
    best = max(res, key=score)
    if best is not res[0] and score(best) > score(res[0]):
        best["_note"] = "frameworks found with '%s', not with '%s'" % (best["_cmd"], res[0]["_cmd"])
    return best


def _lmod_prereqs(mod, timeout):
    """Modules Lmod says must be loaded before `mod` (first alternative), [] if none, None if unknown."""
    rc, out = run_rc(["bash", "-lc", "module spider %s 2>&1" % shlex.quote(mod)], timeout, merge=True)
    if not out:
        return None
    if "can be loaded directly" in out:
        return []
    lines = out.splitlines()
    for i, l in enumerate(lines):
        if "You will need to load all module(s)" in l:
            j = i
            while j < len(lines) and "available to load" not in lines[j]:
                j += 1
            for nxt in lines[j + 1:]:
                toks = nxt.split()
                if not toks:
                    continue
                if all(re.match(r"^[A-Za-z0-9_.+-]+(/\S+)?$", t) for t in toks):
                    return toks
                return None
    return None


def _python_module_candidates(mods, per_name):
    """Python-providing modules, newest `per_name` versions of each name; frameworks first."""
    groups = {}
    for m in mods or []:
        n = m.split("/")[0]
        if n.lower() in FRAMEWORK_MODULE_NAMES | CONDA_MODULE_NAMES | PYTHON_MODULE_NAMES:
            groups.setdefault(n, []).append(m)
    rank = lambda n: 0 if n.lower() in FRAMEWORK_MODULE_NAMES else (1 if n.lower() in CONDA_MODULE_NAMES else 2)
    cands = []
    for n in sorted(groups, key=lambda n: (rank(n), n.lower())):
        cands += sorted(groups[n], key=natural_key)[-per_name:][::-1]
    return cands


def _py_row(env, kind, r, loads, purge, note, exe=None):
    row = {"env": env, "kind": kind, "note": note}
    if r:
        row.update({k: v for k, v in r.items() if k != "executable"})
        row["_recipe"] = {"loads": loads, "purge": purge, "exe": exe or r.get("executable")}
    return row


def _run_python(exe, timeout):
    rc, out = run_rc([exe, "-c", PY_SNIPPET], timeout, merge=True)
    return _pick_pyscan(out)


def scan_python_envs(mods, budget, per_name):
    """Find the Python environments a user can get from modules (and shared conda environments)
    and read which ML frameworks they contain. Stops when `budget` seconds are used up."""
    t_end = time.time() + budget
    left = lambda: t_end - time.time()
    rows, stats = [], {"checked": 0, "failed": 0, "not_checked": 0, "seconds": 0}
    t0 = time.time()

    rc, out = run_rc(["bash", "-lc", _env_script([], False, PY_BODY)], max(5, min(60, left())), merge=True)
    defaults = _all_pyscans(out)
    base = defaults[0] if defaults else None
    base_keys = {d.get("_key") for d in defaults}
    for d in defaults:
        rows.append(_py_row("(no module) %s" % d.get("_cmd"), "default", d, [], False, ""))
        stats["checked"] += 1
    home = os.path.realpath(os.path.expanduser("~"))
    lmod = bool(os.environ.get("LMOD_CMD") or os.environ.get("LMOD_VERSION"))

    cands = _python_module_candidates(mods, per_name)
    for i, mod in enumerate(cands):
        if left() < 10:
            stats["not_checked"] = len(cands) - i
            break
        is_conda = mod.split("/")[0].lower() in CONDA_MODULE_NAMES
        body = (CONDA_BODY + PY_BODY) if is_conda else PY_BODY
        attempts = [([mod], False, "")]
        result = None
        k = 0
        while k < len(attempts) and left() > 5:
            loads, purge, note = attempts[k]
            rc, out = run_rc(["bash", "-lc", _env_script(loads, purge, body)],
                             max(5, min(120, left())), merge=True)
            if rc in (81, 82) and k == 0:
                pre = _lmod_prereqs(mod, max(5, min(60, left()))) if lmod else None
                if pre:
                    attempts.append((pre + [mod], False, "needs " + " ".join(pre)))
                    attempts.append((pre + [mod], True, "needs module purge, then " + " ".join(pre)))
                else:
                    attempts.append(([mod], True, "needs module purge first"))
            elif rc not in (80, 81, 82):
                result = (loads, purge, note, rc, out)
                break
            k += 1
        if result is None:
            stats["failed"] += 1
            rows.append(_py_row(mod, "module", None, [mod], False,
                                "could not be loaded" if left() > 5 else "not finished (time budget)"))
            continue
        loads, purge, note, rc, out = result
        label = " ".join(loads)
        r = _pick_pyscan(out, base_keys)
        if is_conda:
            cbase, envs = None, []
            for line in (out or "").splitlines():
                if line.startswith("CONDA_BASE "):
                    cbase = line.split(" ", 1)[1].strip() or None
                elif line.startswith("CONDA_ENV "):
                    envs.append(line.split(" ", 1)[1].strip())
            if cbase:
                exe = os.path.join(cbase, "bin", "python")
                rb = _run_python(exe, max(5, min(60, left()))) if os.access(exe, os.X_OK) else None
                rows.append(_py_row(label + "  [conda base]", "conda base", rb or r, loads, purge, note,
                                    exe if rb else None))
                stats["checked"] += 1
                shared = []
                for e in envs:
                    rp = os.path.realpath(e)
                    try:
                        mine = os.stat(rp).st_uid == os.getuid()
                    except OSError:
                        continue
                    if rp != os.path.realpath(cbase) and not mine and not rp.startswith(home + os.sep):
                        shared.append(e)
                for e in shared[:10]:
                    if left() < 5:
                        break
                    exe = os.path.join(e, "bin", "python")
                    re_ = _run_python(exe, max(5, min(60, left()))) if os.access(exe, os.X_OK) else None
                    rows.append(_py_row(label + "  [conda env %s]" % e, "conda env", re_, loads, purge,
                                        "" if re_ else "no usable python in environment", exe))
                    stats["checked"] += 1
                continue
        if r is None:
            stats["failed"] += 1
            rows.append(_py_row(label, "module", None, loads, purge,
                                (note + "; " if note else "") + ("no python on PATH after loading"
                                                                 if rc == 83 else "python check failed")))
            continue
        if base and r.get("executable") == base.get("executable") and \
                mod.split("/")[0].lower() in PYTHON_MODULE_NAMES:
            note = (note + "; " if note else "") + "python3 unchanged by this module"
        rows.append(_py_row(label, "module", r, loads, purge, note))
        stats["checked"] += 1
    stats["seconds"] = int(round(time.time() - t0))
    return {"rows": rows, "stats": stats, "candidates": len(cands)}


def gpu_test_envs(rows, t_end):
    """In a GPU job: import the newest PyTorch / TensorFlow / JAX found and run a tiny GPU computation."""
    for fw in ("torch", "tensorflow", "jax"):
        cands = [r for r in rows if r.get(fw) and r.get("_recipe") and r["_recipe"].get("exe")]
        if not cands:
            continue
        r = max(cands, key=lambda r: natural_key(r[fw]))
        left = t_end - time.time()
        name = {"torch": "PyTorch", "tensorflow": "TensorFlow", "jax": "JAX"}[fw]
        if left < 20:
            res = "not run (time budget)"
        else:
            rec = r["_recipe"]
            body = "PYTHONNOUSERSITE=1 %s -s -c %s %s" % (shlex.quote(rec["exe"]),
                                                          shlex.quote(GPU_TEST_SNIPPET), fw)
            rc, out = run_rc(["bash", "-lc", _env_script(rec["loads"], rec["purge"], body)],
                             int(min(300, left)), merge=True)
            t = _parse_tagged(out, "GPUTEST")
            if t is None:
                res = "test did not finish" if rc is None else "test failed to run"
            elif t.get("error"):
                res = "import/run failed: " + t["error"]
            elif not t.get("gpus"):
                res = "imports, but sees no GPU"
            elif not t.get("compute_ok"):
                res = "sees %d GPU(s), but the test computation failed" % t["gpus"]
            else:
                res = "ok: %d GPU(s) visible to the job%s%s" % (
                    t["gpus"], ", CUDA " + t["cuda"] if t.get("cuda") else "",
                    ", NCCL " + t["nccl"] if t.get("nccl") else "")
        r["gpu_test"] = (r.get("gpu_test", "") + "; " if r.get("gpu_test") else "") + "%s %s" % (name, res)


PY_HEADERS = ["Environment", "Kind", "Python version", "PyTorch version", "PyTorch CUDA build",
              "TensorFlow version", "TensorFlow CUDA build", "JAX version", "JAX CUDA support",
              "Transformers version", "Notes"]


def py_table_row(r):
    if "python" not in r:
        return [r["env"], r["kind"]] + [NA] * 8 + [r.get("note") or NA]
    ni = "not installed"

    def cuda(key, ver):
        c = r.get(key)
        if not r.get(ver):
            return ni
        if c:
            return "CPU only" if c == "cpu" else c
        m = re.search(r"\+cu(\d+)(\d)\b", r[ver]) or re.search(r"CUDA-(\d+)\.(\d+)", r["env"])
        return "%s.%s" % (m.group(1), m.group(2)) if m else NA

    if r.get("jax_cuda"):
        jc = "yes (CUDA plugin %s)" % r["jax_cuda"]
    elif r.get("jaxlib") and "cuda" in r["jaxlib"]:
        jc = "yes"
    elif r.get("jaxlib"):
        jc = "no (CPU-only jaxlib)"
    else:
        jc = ni if not r.get("jax") else NA
    notes = [n for n in (r.get("note"), r.get("_note")) if n]
    names = {"torch": "PyTorch", "tensorflow": "TensorFlow", "jax": "JAX", "transformers": "Transformers"}
    mine = ["%s %s" % (names[k], v) for k, v in sorted((r.get("personal") or {}).items()) if k in names]
    if mine:
        notes.append("in your personal packages, not counted: " + ", ".join(mine))
    return [r["env"], r["kind"], r["python"], r.get("torch", ni), cuda("torch_cuda", "torch"),
            r.get("tensorflow", ni), cuda("tf_cuda", "tensorflow"), r.get("jax", ni), jc,
            r.get("transformers", ni), "; ".join(notes) or "-"]


def py_signature(rows):
    return {(r["env"], r.get("python"), r.get("torch"), r.get("tensorflow"), r.get("jax")) for r in rows}


def first_line_version(cmd):
    if not which(cmd[0]):
        return None
    rc, out = run_rc(cmd, 15, merge=True)
    if rc != 0 or not out:
        return None
    m = re.search(r"(\d+\.\d+[\w.\-]*)", out)
    return m.group(1) if m else out.strip().splitlines()[0][:40]


def url_reachable(url, timeout=8):
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "gpu-inventory"})
        urllib.request.urlopen(req, timeout=timeout).close()
        return True
    except urllib.error.HTTPError:
        return True          # the server answered
    except Exception:
        return False


def local_rdma():
    rates, layers = [], set()
    for port in glob.glob("/sys/class/infiniband/*/ports/*"):
        try:
            with open(os.path.join(port, "state")) as fh:
                if "ACTIVE" not in fh.read():
                    continue
            with open(os.path.join(port, "rate")) as fh:
                rates.append(to_float(fh.read().split()[0]) or 0)
            with open(os.path.join(port, "link_layer")) as fh:
                layers.add(fh.read().strip())
        except (OSError, IndexError):
            continue
    if not rates:
        return "no active RDMA ports"
    return "%d active port(s), up to %s Gb/s (%s)" % (len(rates), fmt(max(rates)),
                                                     "/".join(sorted(layers)))


def os_pretty():
    try:
        with open("/etc/os-release") as fh:
            for line in fh:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return None


def motd_notes():
    notes = []
    for f in ["/etc/motd"] + glob.glob("/etc/motd.d/*"):
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if re.search(r"purge|retention|deleted after|older than|not backed up",
                                 line, re.I):
                        notes.append(line.strip())
        except OSError:
            pass
    return " / ".join(notes[:5]) if notes else None


SITE_TOOLS = ["sbalance", "mybalance", "saldo", "sbank", "myaccount", "myaccounts", "myquota",
              "showquota", "checkquota", "lquota", "quota_check", "taccinfo", "projinfo",
              "sproject", "accinfo", "showusage", "sacctmgr-balance", "jobstats", "seff"]


# --------------------------------------------------------------------------- tables

def build_gpu_table(groups, probes):
    H = ["Node group", "Nodes (count)", "Node names", "Partitions", "GPU type (Slurm GRES)",
         "GPU model (nvidia-smi)", "GPUs per node", "GPU memory per GPU (GiB)",
         "GPU memory per node (GiB)", "GPU compute capability",
         "MIG mode", "GPU-GPU interconnect", "NVLink links per GPU",
         "NVLink bandwidth per GPU, one direction (GB/s)", "PCIe generation", "PCIe lanes per GPU",
         "CPU model", "CPU sockets", "CPU cores per node (physical)", "CPU threads per node",
         "CPU cores per GPU", "RAM per node (GiB)", "RAM per GPU (GiB)",
         "Local scratch per node (GiB)", "Local scratch path", "Local NVMe drives (count)",
         "RDMA ports active (count)", "RDMA rate per port (Gb/s)",
         "RDMA bandwidth per node, total (Gb/s)", "RDMA link layer", "GPUDirect RDMA module loaded",
         "Fastest Ethernet port (Gb/s)", "Slingshot NICs (count)", "NVIDIA driver version",
         "Max CUDA version supported by driver", "Compute node OS",
         "Internet: huggingface.co reachable", "Internet: pypi.org reachable",
         "Slurm node features", "Nodes in service now (count)", "GPUs allocated now (count)",
         "Probe node"]
    rows = []
    for g in groups:
        p = probe_for_group(g, probes)
        gv = p.get

        mem_mib = to_float(gv("gpu_mem_mib"))
        gmem = mem_mib / 1024.0 if mem_mib else None
        links = to_int(gv("nvlink_links"))
        if links:
            ic = "NVLink"
        elif links == 0 and gv("nvlink_status") == "ok":
            ic = "PCIe only"
        else:
            ic = NA
        phys = g["sockets"] * g["cps"] if g["sockets"] and g["cps"] else None
        scratch = to_float(p.get("scratch_gib"))
        scratch_path = p.get("scratch_path")
        if scratch is None and g["tmp_gib"]:
            scratch, scratch_path = g["tmp_gib"], "(Slurm TmpDisk)"
        os_name = p.get("os") or (g["os"].split("#")[0].strip() if g["os"] else None)
        gc = g["gpu_count"]
        rows.append([
            g["id"], len(g["nodes"]), hostlist(g["names"]), ", ".join(g["partitions"]) or NA,
            g["desc"] if g["desc"] != "(untyped)" else NA, gv("gpu_name"), gc,
            None if gmem is None else round(gmem, 1),
            None if gmem is None else round(gmem * gc, 1), gv("compute_cap"), gv("mig_mode"),
            ic, links if ic != NA else None, to_float(gv("nvlink_gbps")) if links else (0 if ic == "PCIe only" else None),
            to_int(gv("pcie_gen")), to_int(gv("pcie_width")), p.get("cpu_model"),
            g["sockets"], phys, g["cpus"], round(phys / gc, 1) if phys and gc else None,
            round(g["mem_gib"], 1) if g["mem_gib"] else None,
            round(g["mem_gib"] / gc, 1) if g["mem_gib"] and gc else None,
            round(scratch, 1) if scratch is not None else None, scratch_path,
            to_int(p.get("nvme_count")), to_int(p.get("rdma_ports")),
            to_float(p.get("rdma_rate_max")), to_float(p.get("rdma_total")),
            p.get("rdma_link_layers"), p.get("gdr_module"), to_float(p.get("eth_max_gbps")),
            to_int(p.get("cxi_count")), gv("driver"), gv("cuda"), os_name,
            p.get("internet_huggingface"), p.get("internet_pypi"),
            ", ".join(g["features"]) or NA, g["in_service"], g["alloc_gpus"],
            p.get("node"),
        ])
    return H, [[fmt(c) for c in r] for r in rows]


def main():
    global NA
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", help="output folder (default: gpu_inventory_<date-time>, UTC, e.g. gpu_inventory_20261211-103612). With several "
                                     "clusters it gets one subfolder per cluster")
    ap.add_argument("--clusters", metavar="NAME[,NAME]",
                    help="Slurm cluster(s) to inventory, as for sbatch --clusters. Default: every cluster "
                         "listed by 'sacctmgr show cluster' that has GPU nodes (one subfolder each)")
    ap.add_argument("--probe-dir", default="gpu_probe_results",
                    help="directory with gpu_probe.sh results (default: %(default)s)")
    ap.add_argument("--submit-probes", action="store_true",
                    help="submit one short 1-GPU probe job per node type that has no probe yet")
    ap.add_argument("--probe-partition", action="append", default=[], metavar="[GROUP=]VALUE",
                    help="value to pass to sbatch -p for probe jobs instead of the automatic choice "
                         "(the partition with the shortest walltime). Plain VALUE applies to every "
                         "node group; GROUP=VALUE (e.g. G2=gpu_short) to one group, using the IDs of "
                         "the 'GPU node types' table. Repeatable; GROUP=VALUE wins over plain VALUE.")
    ap.add_argument("--probe-time", type=int, metavar="MINUTES",
                    help="time limit of each probe job (default: 5, or 15 with --probe-software). "
                         "Lower it if the partition you chose has a shorter limit; with "
                         "--probe-software the scan stops in time so the hardware results are kept.")
    ap.add_argument("--probe-software", action="store_true",
                    help="also scan the Python environments inside the probe jobs and test the newest "
                         "PyTorch / TensorFlow / JAX on the GPU (off by default; uses more GPU time)")
    ap.add_argument("--sbatch-args", default="",
                    help='extra sbatch options for probe jobs, e.g. "-A myproject --qos=debug"')
    ap.add_argument("--wait-times", type=int, metavar="DAYS", default=0,
                    help="add queue-wait statistics from sacct for the last DAYS days (off by default "
                         "because it queries the accounting database)")
    ap.add_argument("--no-modules", action="store_true",
                    help="skip the module scan and the Python scan of modules (both can be slow)")
    ap.add_argument("--no-python-scan", action="store_true",
                    help="do not load Python modules on the login node to look for PyTorch/TensorFlow/JAX")
    ap.add_argument("--python-scan-budget", type=int, default=300, metavar="SECONDS",
                    help="maximum time for the Python scan on the login node (default: %(default)s)")
    ap.add_argument("--python-scan-max", type=int, default=3, metavar="N",
                    help="check only the newest N versions of each Python/framework module (default: %(default)s)")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="show progress and print the full report (it is always saved to report.txt)")
    # internal: used by gpu_probe.sh inside a probe job
    ap.add_argument("--python-scan-only", metavar="FILE", help=argparse.SUPPRESS)
    ap.add_argument("--gpu-test", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--no-internet-check", action="store_true",
                    help="do not test internet access from the login node")
    ap.add_argument("--na", default="NA", help="placeholder for unknown values (default: NA)")
    # "--sbatch-args --qos=x" would be read as two options: bind the value explicitly
    argv, i = sys.argv[1:], 0
    while i < len(argv) - 1:
        if argv[i] == "--sbatch-args":
            argv[i:i + 2] = ["--sbatch-args=" + argv[i + 1]]
        i += 1
    args = ap.parse_args(argv)
    NA = args.na
    say = (lambda m: print(m, file=sys.stderr)) if args.verbose else (lambda m: None)

    if args.python_scan_only:
        python_scan_only(args)
        return

    if not which("scontrol"):
        print("[gpu_inventory] Slurm's scontrol was not found. This script supports Slurm clusters only.",
              file=sys.stderr)
        sys.exit(1)
    probe_minutes = args.probe_time or (15 if args.probe_software else 5)

    global SLURM_M
    local = slurm_config().get("ClusterName")
    clusters, checked = choose_clusters(args, local)
    # one output folder per run; with several clusters it holds one subfolder per cluster
    parent = args.outdir or "gpu_inventory_%s" % datetime.datetime.now(
        datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    several = len(clusters) > 1
    results = []
    for c in clusters:
        SLURM_M = None if (c is None or c == local) else c
        PROBLEMS[:] = []
        name = SLURM_M or c or local or "cluster"
        results.append(inventory_cluster(args, say, probe_minutes, local, checked,
                                         os.path.join(parent, name) if several else parent))
    SLURM_M = None

    # ---- terminal summary: where the results are, what went wrong
    if several:
        print("Results saved in %s/ (one subfolder per cluster: %s)"
              % (os.path.abspath(parent), ", ".join(os.path.basename(r["outdir"]) for r in results)))
    for res in results:
        head = ("Cluster %s: " % res["cluster"]) if several else ""
        if not several:
            print("Results saved in %s/" % os.path.abspath(res["outdir"]))
        if res["submitted"]:
            print("%sSubmitted %d probe job(s) (%s). Rerun this script after they finish "
                  "(check with: squeue%s -u $USER -n gpu_probe)."
                  % (head, len(res["submitted"]), ", ".join("%s: job %s" % x for x in res["submitted"]),
                     " -M " + res["slurm_m"] if res["slurm_m"] else ""))
        if res["problems"]:
            print("%s%d problem(s), also listed in problems.txt:" % (head, len(res["problems"])),
                  file=sys.stderr)
            for m in res["problems"]:
                print("  - " + m, file=sys.stderr)


def choose_clusters(args, local):
    """Slurm clusters to inventory: those named with --clusters, else every cluster in the accounting
    database that has GPU nodes (the login node's default cluster if none has).
    Also returns a description of what was checked, for the software table."""
    global SLURM_M
    if args.clusters:
        names = [c.strip() for c in args.clusters.split(",") if c.strip()]
        return names, "given with --clusters: " + ", ".join(names)
    out = run(["sacctmgr", "-n", "-P", "show", "cluster", "format=Cluster"], 30)
    names = sorted({l.strip() for l in (out or "").splitlines() if l.strip()}, key=natural_key)
    names = [local] + [n for n in names if n != local]
    counts, unreachable = {}, []
    for c in names:
        SLURM_M = None if (c is None or c == local) else c
        nodes = get_gpu_nodes(what=None)
        if nodes is None:
            unreachable.append(c or "(default)")
        else:
            counts[c] = len(nodes)
    SLURM_M = None
    with_gpus = [c for c in names if counts.get(c)]
    desc = ", ".join("%s: %d" % (c or "(default)", counts[c]) for c in names if c in counts)
    if unreachable:
        desc += "; could not be queried: " + ", ".join(unreachable)
        problem("Cluster detection: could not query cluster(s) %s" % ", ".join(unreachable))
    if not with_gpus:
        problem("No GPU nodes found on any Slurm cluster (checked: %s)" % (desc or "none"))
        return [local], desc
    return with_gpus, desc


def inventory_cluster(args, say, probe_minutes, local, checked, outdir):
    """Collect and write the inventory of one Slurm cluster (the one SLURM_M points to) into outdir."""
    user, my_groups = my_identity()
    cfg = slurm_config()
    cluster = SLURM_M or cfg.get("ClusterName") or local
    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    # probes of clusters other than the login node's default go in a subfolder (node names may repeat)
    probe_dir = os.path.abspath(args.probe_dir if not SLURM_M else os.path.join(args.probe_dir, SLURM_M))
    private = cfg.get("PrivateData", "")

    say("Collecting node information ...")
    nodes = get_gpu_nodes()
    if nodes is None:
        nodes = []
    if not nodes:
        warn("No nodes with GPU GRES were found.")
    groups = group_nodes(nodes)
    parts = get_partitions() or {}
    gpu_parts = sorted({p for n in nodes for p in n["partitions"]}, key=natural_key)

    say("Collecting account and QoS information ...")
    assoc = get_assoc(user, cluster)
    accounts = sorted({a["Account"] for a in assoc}) if assoc is not None else get_sshare_accounts()
    my_qos = sorted({q for a in assoc for q in split_list(a["QOS"])}) if assoc else None
    assoc_parts = ({a["Partition"] for a in assoc} if assoc and all(a["Partition"] for a in assoc)
                   else (set() if assoc is not None else None))
    access = {p: (partition_access(parts[p], my_groups, accounts, my_qos, assoc_parts)
                  if p in parts else NA) for p in gpu_parts}

    probes = load_probes(probe_dir)
    pyenvs = load_pyenvs(probe_dir)
    submitted = []
    if args.submit_probes:
        submitted = submit_probes(groups, access, parts, probe_dir, args.sbatch_args, probes,
                                  parse_partition_overrides(args.probe_partition), probe_minutes,
                                  pyenvs if args.probe_software else None)

    tables = []

    # ---- GPU node types
    H, rows = build_gpu_table(groups, probes)
    tables.append(("gpu_nodes", "GPU node types", H, rows, True))

    # ---- partitions
    counts = None if "jobs" in private.lower() else job_counts(gpu_parts)
    waits = wait_stats(args.wait_times, gpu_parts, user) if args.wait_times > 0 and gpu_parts else None
    wd = args.wait_times
    H = ["Partition", "Default partition", "State", "Accessible to me", "GPU nodes (count)", "GPU node names",
         "GPUs total (count)", "GPU types", "Whole-node allocation only", "Max walltime (h)",
         "Default walltime (h)", "Max nodes per job (count)", "Priority tier", "Preempt mode",
         "Partition QoS", "Allowed accounts", "Allowed groups", "Allowed QoS",
         "Billing weights", "GPUs allocated now (count)", "GPU nodes out of service now (count)",
         "Running jobs now (count)", "Pending jobs now (count)",
         "Median queue wait of GPU jobs, last %s days (h)" % (wd or "N"),
         "90th percentile queue wait (h)", "GPU jobs in wait sample (count)",
         "Wait sample includes other users"]
    rows = []
    for pn in gpu_parts:
        p = parts.get(pn, {})
        pn_nodes = [n for n in nodes if pn in n["partitions"]]
        allocs = [n["alloc_gpus"] for n in pn_nodes if n["alloc_gpus"] is not None or n["ok"]]
        maxt = slurm_hours(p.get("MaxTime"))
        deft = p.get("DefaultTime")
        deft = "same as max" if deft and deft.upper() == "NONE" else slurm_hours(deft)
        maxn = p.get("MaxNodes")
        maxn = UNL if maxn and maxn.upper() == "UNLIMITED" else to_int(maxn)
        os_ = p.get("OverSubscribe", p.get("Shared", ""))
        w = (waits or {}).get(pn)
        rows.append([
            pn, yesno(p.get("Default") == "YES") if p else NA, p.get("State"), access.get(pn),
            len(pn_nodes), hostlist(sorted((n["name"] for n in pn_nodes), key=natural_key)) if pn_nodes else None,
            sum(n["gpu_count"] for n in pn_nodes),
            ", ".join(sorted({gpu_desc(n["gpus"]) for n in pn_nodes})),
            yesno(os_.upper().startswith("EXCLUSIVE")) if os_ else NA,
            None if maxt is None else (maxt if maxt == UNL else round(maxt, 2)),
            None if deft is None else (deft if isinstance(deft, str) else round(deft, 2)),
            maxn, to_int(p.get("PriorityTier")), p.get("PreemptMode"),
            None if p.get("QoS") in (None, "N/A") else p.get("QoS"),
            p.get("AllowAccounts"), p.get("AllowGroups"), p.get("AllowQos"),
            p.get("TRESBillingWeights") or (NA if not p else "default"),
            None if not allocs or any(a is None for a in allocs) else sum(allocs),
            sum(1 for n in pn_nodes if not n["ok"]),
            counts[pn]["RUNNING"] if counts else None, counts[pn]["PENDING"] if counts else None,
            round(w["median"], 2) if w else None, round(w["p90"], 2) if w else None,
            w["n"] if w else (0 if waits is not None else None),
            yesno(w["others"]) if w else None,
        ])
    tables.append(("partitions", "GPU partitions", H, [[fmt(c, 2) for c in r] for r in rows], True))

    # ---- QoS
    qos = get_qos()
    H = ["QoS", "Applies via", "Priority", "Max walltime (h)", "Max GPUs per job (count)",
         "Max nodes per job (count)", "Max GPUs per user (count)", "Max running jobs per user (count)",
         "Max submitted jobs per user (count)", "Max GPUs for whole QoS (count)", "Can preempt QoS",
         "Preempt mode", "Flags"]
    rows = []
    if qos is not None:
        via = {}
        for pn in gpu_parts:
            p = parts.get(pn, {})
            if p.get("QoS") not in (None, "N/A", ""):
                via.setdefault(p["QoS"], []).append("partition QoS of " + pn)
            for q in split_list(p.get("AllowQos", "ALL")):
                if q != "ALL":
                    via.setdefault(q, []).append("allowed in " + pn)
        for q in my_qos or []:
            via.setdefault(q, []).append("my association")
        names = [q for q in qos if q in via] or list(qos)[:30]
        for q in sorted(names, key=natural_key):
            d = qos[q]
            mw = slurm_hours(d["MaxWall"])
            rows.append([
                q, "; ".join(sorted(set(via.get(q, [])))) or NA, to_int(d["Priority"]),
                UNL if mw is None else (mw if mw == UNL else round(mw, 2)),
                tres_limit(d["MaxTRES"], "gpu"), tres_limit(d["MaxTRES"], "node"),
                tres_limit(d["MaxTRESPU"], "gpu"),
                to_int(d["MaxJobsPU"]) if d["MaxJobsPU"] else UNL,
                to_int(d["MaxSubmitPU"]) if d["MaxSubmitPU"] else UNL,
                tres_limit(d["GrpTRES"], "gpu"), d["Preempt"] or "none",
                d["PreemptMode"] or NA, d["Flags"] or "none"])
    else:
        rows.append([NA] * len(H))
    tables.append(("qos", "QoS limits relevant to GPU work", H, [[fmt(c, 2) for c in r] for r in rows], False))

    # ---- my access
    say("Collecting your allocation and usage ...")
    shares = get_sshare(accounts or [], user)
    used30 = get_sreport_gpu_hours(user, 30)
    H = ["Cluster", "Account", "Partition", "Allowed QoS", "Default QoS",
         "Max GPUs per job (count)", "Max GPUs for my association (count)", "Max walltime (h)",
         "Account GPU-hour allocation (GPU-h)", "Account GPU usage, decayed (GPU-h)",
         "Account billing allocation (billing-unit-h)", "Account billing usage, decayed (billing-unit-h)",
         "My GPU usage, last 30 days (GPU-h)", "My fair-share factor (0-1)"]
    rows = []
    src = assoc if assoc else [{"Cluster": cluster, "Account": a} for a in (accounts or [])]
    for a in src or [{}]:
        acct = a.get("Account")
        sh = shares.get(acct, {})
        lim, raw = sh.get("limit"), sh.get("raw")

        def mins(d, k, limit=False):
            if d is None:
                return None
            v = to_float(d.get(k)) if k in d else None
            if v is None:
                return UNL if limit else None
            return round(v / 60.0, 1)

        mw = slurm_hours(a.get("MaxWall")) if "MaxWall" in a else None
        rows.append([
            a.get("Cluster") or cluster, acct, (a.get("Partition") or "all") if "Partition" in a else None,
            a.get("QOS"), a.get("DefaultQOS") or (NA if "DefaultQOS" not in a else "not set"),
            tres_limit(a["MaxTRES"], "gpu") if "MaxTRES" in a else None,
            tres_limit(a["GrpTRES"], "gpu") if "GrpTRES" in a else None,
            (UNL if mw is None else (mw if mw == UNL else round(mw, 2))) if "MaxWall" in a else None,
            mins(lim, "gres/gpu", True), mins(raw, "gres/gpu"),
            mins(lim, "billing", True), mins(raw, "billing"),
            round(used30.get(acct, 0), 1) if used30 is not None and acct else None,
            sh.get("fairshare"),
        ])
    tables.append(("my_access", "My accounts, allocation and usage (personal)", H,
                   [[fmt(c, 3) for c in r] for r in rows], False))

    # ---- storage
    say("Collecting storage information ...")
    tables.append(shared("storage", lambda: storage_table(user)))

    # ---- software / environment
    say("Collecting software information ...")
    sw = []

    def add(k, v):
        sw.append([k, fmt(v)])

    add("Cluster name", cluster)
    add("Login node default cluster", local)
    add("Slurm clusters checked (GPU nodes found)", checked)
    add("Login node", socket.gethostname())
    add("Collected (UTC)", now.strftime("%Y-%m-%d %H:%M"))
    add("Slurm version", cfg.get("SLURM_VERSION") or first_line_version(["sinfo", "--version"]))
    add("Login node OS", os_pretty())
    add("GRES types configured", cfg.get("GresTypes"))
    add("Resource selection", " ".join(x for x in [cfg.get("SelectType"), cfg.get("SelectTypeParameters")] if x) or None)
    add("Scheduling priority plugin", cfg.get("PriorityType"))
    add("Preemption", " / ".join(x for x in [cfg.get("PreemptType"), cfg.get("PreemptMode")] if x) or None)
    add("Max job array size (tasks)", to_int(cfg.get("MaxArraySize")))
    add("Accounting limits enforced", cfg.get("AccountingStorageEnforce"))
    add("Data hidden from regular users (PrivateData)", private or ("none" if cfg else None))
    add("Job container / per-job tmp plugin", cfg.get("JobContainerType"))
    for name, cmd in [("Apptainer version (login node)", ["apptainer", "--version"]),
                      ("Singularity version (login node)", ["singularity", "--version"]),
                      ("Enroot version (login node)", ["enroot", "version"]),
                      ("Podman version (login node)", ["podman", "--version"]),
                      ("Docker version (login node)", ["docker", "--version"]),
                      ("Charliecloud version (login node)", ["ch-run", "--version"])]:
        add(name, first_line_version(cmd) or "not found")
    rc, out = run_rc(["srun", "--help"], 15, merge=True) if which("srun") else (None, None)
    add("Pyxis (srun --container-image)", None if out is None else yesno("--container-image" in out))
    add("Module system", ("Lmod " + os.environ["LMOD_VERSION"]) if os.environ.get("LMOD_VERSION")
        else ("Environment Modules" if os.environ.get("MODULESHOME") else None))
    say("Listing modules ...")
    mod_list = None if args.no_modules else shared("modules", list_modules)
    mods = module_inventory(mod_list)
    for cat, _ in MODULE_CATS:
        add(cat, None if mods is None else mods.get(cat))
    pyscan = None
    if not args.no_python_scan:
        say("Scanning Python environments (at most %d s) ..." % args.python_scan_budget)
        pyscan = shared("pyscan", lambda: scan_python_envs(mod_list, args.python_scan_budget,
                                                           args.python_scan_max))
        st = pyscan["stats"]
        add("Python environment scan, login node", "%d environment(s) checked in %d s; %d module(s) could "
            "not be loaded; %d not checked (time budget); newest %d version(s) per module name"
            % (st["checked"], st["seconds"], st["failed"], st["not_checked"], args.python_scan_max))
        if st["failed"]:
            problem("Python scan: %d module(s) could not be loaded (see the python_envs table)" % st["failed"])
        if st["not_checked"]:
            problem("Python scan: time budget used up, %d module(s) not checked "
                    "(raise --python-scan-budget)" % st["not_checked"])
    else:
        add("Python environment scan, login node", "skipped (--no-python-scan)")
    names = {"torch": "PyTorch", "tensorflow": "TensorFlow", "jax": "JAX", "jaxlib": "jaxlib",
             "transformers": "Transformers"}
    mine = personal_frameworks()
    for ver, found in mine:
        add("My personal packages, ~/.local for Python %s (not counted as installed)" % ver,
            ", ".join("%s %s" % (names[k], v) for k, v in sorted(found.items())) or "no ML frameworks")
    if not mine:
        add("My personal packages in ~/.local", "none found")
    add("conda / mamba on PATH (login node)",
        ", ".join(c for c in ("conda", "mamba", "micromamba") if which(c)) or "not found")
    if not args.no_internet_check:
        for host, url in (("huggingface.co", "https://huggingface.co"), ("pypi.org", "https://pypi.org/simple/"),
                          ("github.com", "https://github.com")):
            add("Internet from login node: " + host, yesno(shared("url " + url, lambda u=url: url_reachable(u))))
    else:
        add("Internet from login node", None)
    add("HTTP proxy configured in environment",
        yesno(any(os.environ.get(v) for v in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"))))
    add("Login node RDMA network", local_rdma())
    add("Site-specific account/quota tools found",
        ", ".join(t for t in SITE_TOOLS if which(t)) or "none found")
    add("Login message: purge / retention notes", motd_notes() or "none found")
    tables.append(("software", "Scheduler, software and environment", ["Item", "Value"], sw, False))

    # ---- Python environments: login node, and GPU nodes when probed with --probe-software
    if pyscan is not None:
        tables.append(("python_envs", "Python environments with ML frameworks (login node)", PY_HEADERS,
                       [[fmt(c) for c in py_table_row(r)] for r in pyscan["rows"]] or [[NA] * len(PY_HEADERS)],
                       False))
    gpu_rows, same = [], {}
    for g in groups:
        data = next((pyenvs[n] for n in g["names"] if n in pyenvs), None)
        if data is None:
            continue
        for pr in data.get("problems", []):
            problem("Probe on %s (%s): %s" % (data.get("node"), g["id"], pr))
        for r in data.get("rows", []):
            gpu_rows.append([g["id"], data.get("node")] + py_table_row(r) + [r.get("gpu_test") or "not tested"])
        if pyscan is not None and data.get("rows"):
            same[g["id"]] = yesno(py_signature(data["rows"]) == py_signature(pyscan["rows"]))
    if gpu_rows:
        tables.append(("python_envs_gpu_nodes", "Python environments on the GPU nodes (probe jobs)",
                       ["Node group", "Probe node"] + PY_HEADERS + ["GPU test"],
                       [[fmt(c) for c in r] for r in gpu_rows], False))
    gt = tables[0]
    gt[2].append("Python environments same as login node")
    for row in gt[3]:
        row.append(same.get(row[0], NA))

    write_outputs(outdir, cluster, now, tables, probes, groups, args.verbose)
    with open(os.path.join(outdir, "problems.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(PROBLEMS) + ("\n" if PROBLEMS else "No problems.\n"))
    return {"cluster": cluster, "outdir": outdir, "submitted": submitted, "problems": list(PROBLEMS),
            "slurm_m": SLURM_M}


def storage_table(user):
    mounts = mounts_device_map()
    gq = gpfs_quotas(user)
    nq = generic_quotas(user)
    seen = {}
    for path, labels in storage_candidates().items():
        info = df_info(path)
        if not info:
            continue
        m = info["mount"]
        refs = [l for l in labels if l not in ("mount", path)] or [path]
        important = any(l.startswith("$") for l in labels) or info["fstype"] in PARALLEL_FS
        if (m in SYSTEM_MOUNTS or info["fstype"] in ("tmpfs", "devtmpfs", "overlay", "squashfs")) \
                and not important:
            continue
        if m in seen:
            seen[m]["refs"].update(refs)
        else:
            seen[m] = {"info": info, "refs": set(refs)}
        if len(seen) >= 25:
            break
    H = ["Mount point", "Referenced as", "Filesystem type", "Size (TiB)", "Used (TiB)",
         "Available (TiB)", "My block quota (GiB)", "My block usage (GiB)",
         "My file quota (files)", "My file usage (files)", "Quota source"]
    rows = []
    kib_tib, kib_gib = 1.0 / 1024 ** 3, 1.0 / 1024 ** 2
    for m, s in sorted(seen.items()):
        info = s["info"]
        q, qsrc = None, None
        if info["fstype"] == "lustre" and which("lfs"):
            q, qsrc = lustre_quota(user, m), "lfs quota (user)"
        elif info["fstype"] == "gpfs":
            dev = mounts.get(m, (info["device"], ""))[0].replace("/dev/", "")
            q, qsrc = gq.get(dev), "mmlsquota (user)"
        else:
            q, qsrc = nq.get(info["device"]), "quota (user)"
        rows.append([
            m, ", ".join(sorted(s["refs"])), info["fstype"],
            round(info["size_k"] * kib_tib, 2) if info["size_k"] is not None else None,
            round(info["used_k"] * kib_tib, 2) if info["used_k"] is not None else None,
            round(info["avail_k"] * kib_tib, 2) if info["avail_k"] is not None else None,
            quota_limit(q, "soft_k", "hard_k", kib_gib),
            round(q["used_k"] * kib_gib, 2) if q and q.get("used_k") is not None else None,
            quota_limit(q, "fsoft", "fhard", 1), q.get("files") if q else None,
            qsrc if q else NA])
    return ("storage", "Storage", H, [[fmt(c, 2) for c in r] for r in rows] or [[NA] * len(H)], False)


# --------------------------------------------------------------------------- output

def clip(s, w):
    s = str(s)
    return s if len(s) <= w else s[:w - 3] + "..."


def text_table(headers, rows, maxw=60):
    cells = [[clip(c, maxw) for c in r] for r in [headers] + rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    line = lambda r: "  ".join(c.ljust(widths[i]) for i, c in enumerate(r)).rstrip()
    return "\n".join([line(cells[0]), "  ".join("-" * w for w in widths)] + [line(r) for r in cells[1:]])


def transpose(headers, rows):
    return [headers[0]] + [r[0] for r in rows], [[h] + [r[i] for r in rows]
                                                 for i, h in enumerate(headers) if i > 0]


def md_table(headers, rows):
    esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
    out = ["| " + " | ".join(esc(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


NOTES = """Notes
- Numeric cells contain only the number; units are in the column/row labels. GiB = 1024^3 bytes.
- "{na}" = could not be determined (not visible to regular users, tool missing, or not probed).
- "unlimited" = no limit configured at that level (a stricter limit may still apply elsewhere,
  e.g. partition vs QoS vs account). "none found" = looked for, nothing there.
- GPU-node details that Slurm does not record (GPU model and memory, NVLink, CPU model, network,
  driver, ...) are measured by a probe job on one node of that group (see "Probe node"). A group
  without a probe shows {na} for them: nothing is copied from other groups or guessed from names.
  The other values come from the Slurm configuration.
- "decayed" usage is Slurm's fair-share usage with its half-life decay applied, not a plain total.
"""


def write_outputs(outdir, cluster, now, tables, probes, groups, verbose=False):
    os.makedirs(outdir, exist_ok=True)
    txt, md = [], []
    title = "GPU resources on %s (collected %s UTC)" % (cluster or "cluster", now.strftime("%Y-%m-%d %H:%M"))
    txt.append(title + "\n" + "=" * len(title))
    md.append("# " + title)
    for key, name, H, rows, tr in tables:
        with open(os.path.join(outdir, key + ".csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(H)
            w.writerows(rows)
        txt.append("\n## %s   [%s.csv]\n" % (name, key))
        md.append("\n## %s\n" % name)
        if tr and rows:
            th, trows = transpose(H, rows)
            md.append(md_table(["Attribute"] + th[1:], trows))
            for i in range(1, len(th), 4):       # 4 groups per block keeps lines readable
                txt.append(text_table(["Attribute"] + th[i:i + 4],
                                      [[r[0]] + r[i:i + 4] for r in trows], 44) + "\n")
        else:
            md.append(md_table(H, rows))
            txt.append(text_table(H, rows, 40 if len(H) > 2 else 110))
    if groups and not any(n in probes for g in groups for n in g["names"]):
        txt.append("\nNo probe results found: GPU memory, NVLink, network, CPU model and driver "
                   "columns are mostly NA. Run with --submit-probes to fill them in.")
    notes = NOTES.format(na=NA)
    txt.append("\n" + notes)
    md.append("\n" + notes)
    with open(os.path.join(outdir, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(txt) + "\n")
    with open(os.path.join(outdir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    if verbose:
        print("\n".join(txt))


if __name__ == "__main__":
    main()
