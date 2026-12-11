#!/usr/bin/env python3
"""
gpu_report.py - pick information out of gpu_inventory.py output and print it to the terminal or
save it as CSV or XLSX. It can also merge XLSX reports made on different systems.

Inputs
    One or more gpu_inventory.py output folders (default: the newest gpu_inventory_* folder here).
    A folder made for several Slurm clusters (one subfolder per cluster) is read as a whole.
    Or: XLSX reports written by this script (--xlsx), to merge them (see "Merging" below).

Every table carries three labels, Contact person, System and Cluster, so several clusters (and,
after a merge, several systems) share the same tables:
    - on screen and in CSV files, tables with one column per node group / partition / QoS /
      software list get three header rows (Contact person, System, Cluster) above those columns;
      tables with one row per entry (storage, Python environments) start with those three columns;
    - in XLSX files every sheet has one row per node group / partition / QoS / cluster /
      environment, with all labels as column headers, starting with Contact person, System, Cluster.
Storage and the login node's Python environments are the same for every cluster of a system:
identical rows are shown once, with all their clusters in the Cluster column.
System is the login node's default Slurm cluster (or the cluster name for inventories made before
cluster detection existed); --system NAME sets it yourself, e.g. the name of the site.
Contact person is empty unless you give --poc "details" (e.g. "Jane Doe, jane@uni.edu"); with
several clusters, --poc "CLUSTER=details" (repeatable) gives a contact for one of them.

Each category has an option that takes:
    all                  every field of that category
    none                 leave the category out
    "field; field; ..."  just these fields, in this order (separate them with ';',
                         or repeat the option). Matching ignores case and the unit in
                         parentheses: "RAM per node" finds "RAM per node (GiB)". A name that
                         is not an exact match selects every field starting with it (or, failing
                         that, containing it): "Internet" selects all the internet fields.
    (option not given)   a default selection (for XLSX inputs: everything in the report)

Categories and options:
    --gpu-nodes        GPU node types       (node groups as columns)
    --partitions       GPU partitions       (partitions as columns; only the ones you can use,
                                             unless --all-partitions)
    --qos              QoS limits           (QoS as columns)
    --storage          filesystems          (only those where you have a quota, unless --all-mounts)
    --software         scheduler, software, network access (one column per cluster)
    --python-envs      Python environments on the login node (environments that could not be
                       loaded are hidden, unless --all-envs)
    --python-envs-gpu  the same, as seen on the GPU nodes (default: none)

Use --list-fields to see every field available.

Output: printed to the terminal, or saved with
    --xlsx FILE     one sheet per category; one row per record
    --csv FILE      all sections in one CSV file, each with a title line (layout as on screen)
    --csv-dir DIR   one CSV file per section (layout as on screen)
(several of them can be given at once). Notes (what is hidden or missing, and why) are printed on
the terminal. --sources-and-notes also puts them, and the list of sources (inventory folders,
collection dates, script versions), in the report itself.

Merging: give XLSX reports instead of folders. Their rows are concatenated in the same sheets,
system after system; fields missing from one report are left empty. The category options can
still select or drop fields. Reports made before the current XLSX layout cannot be merged: make
them again from their inventory folders.
    python3 gpu_report.py --system siteA --poc "Jane Doe, jane@a.edu" --xlsx siteA.xlsx  (on A)
    python3 gpu_report.py --system siteB --poc "Li Wei, li@b.edu" --xlsx siteB.xlsx       (on B)
    python3 gpu_report.py siteA.xlsx siteB.xlsx --xlsx both_sites.xlsx                     (anywhere)

Examples
    python3 gpu_report.py                                   # newest gpu_inventory_* folder here
    python3 gpu_report.py gpu_inventory_20261211-103657     # one or several clusters
    python3 gpu_report.py gpu_inventory_20261211-103657/gpu # just one cluster of it
    python3 gpu_report.py --gpu-nodes all --qos none --software none
    python3 gpu_report.py --gpu-nodes "GPU model; GPU memory per GPU; NVLink"
    python3 gpu_report.py --xlsx summary.xlsx
    python3 gpu_report.py --list-fields

Requires Python >= 3.6, standard library only (XLSX files are written and read without extra
packages). Nothing is queried on the cluster: everything comes from the files given.
"""

import argparse
import csv
import difflib
import glob
import os
import re
import shutil
import sys
import textwrap
import xml.etree.ElementTree as ET
import zipfile
from xml.sax.saxutils import escape

VERSION = "1.0.0"  # version of the whole set (gpu_inventory.py, gpu_probe.sh, gpu_report.py)
FORMAT = 1         # layout of the XLSX reports; changes only when that layout changes, and
                   # reports can be merged only if their format equals this one
NA = "NA"          # placeholder of the inventory being read (from its report.txt)
SYS, CL = "System", "Cluster"
POC = "Contact person"      # always placed just before System

# layout "columns": one column per record (node group / partition / QoS / cluster's software list)
# layout "rows":    one row per record
# items: the CSV is an Item/Value list, turned into one record per cluster
# system_level: the same for every cluster of a system (login-node data): identical rows merged
CATEGORIES = [
    dict(key="gpu_nodes", file="gpu_nodes.csv", title="GPU node types", ids=["Node group"],
         layout="columns", default=[
             "Node names", "GPU model (nvidia-smi)", "GPUs per node", "GPU memory per GPU (GiB)",
             "GPU compute capability", "CPU model", "CPU sockets", "CPU cores per node (physical)",
             "RAM per node (GiB)", "NVIDIA driver version", "Max CUDA version supported by driver",
             "Compute node OS", "Internet: huggingface.co reachable", "Internet: pypi.org reachable"]),
    dict(key="partitions", file="partitions.csv", title="GPU partitions", ids=["Partition"],
         layout="columns", default=[
             "GPU node names", "My allowed QoS", "Max walltime (h)", "Max nodes per job (count)"]),
    dict(key="qos", file="qos.csv", title="QoS limits", ids=["QoS"], layout="columns", default=[
        "Priority", "Max walltime (h)", "Max GPUs per job (count)", "Max nodes per job (count)"]),
    dict(key="storage", file="storage.csv", title="Storage", ids=["Mount point"], layout="rows",
         system_level=True, default=["Size (TiB)", "My block quota (GiB)", "My file quota (files)"]),
    dict(key="software", file="software.csv", title="Software and environment", ids=[],
         layout="columns", items=True, default=[
             "Login node OS", "Slurm version", "GRES types configured", "CUDA toolkit modules",
             "Python / conda modules", "MPI modules", "PyTorch modules", "PyTorch personal packages",
             "TensorFlow modules", "TensorFlow personal packages", "Internet from login node: huggingface.co",
             "Internet from login node: pypi.org", "Internet from login node: github.com"]),
    dict(key="python_envs", file="python_envs.csv", title="Python environments (login node)",
         ids=["Environment"], layout="rows", system_level=True, default=[
             "Python version", "PyTorch version", "PyTorch CUDA build", "TensorFlow version",
             "TensorFlow CUDA build"]),
    dict(key="python_envs_gpu", file="python_envs_gpu_nodes.csv", title="Python environments (GPU nodes)",
         ids=["Node group", "Environment"], layout="rows", default=None),
]
CAT = {c["key"]: c for c in CATEGORIES}

# Fields computed from more than one file
DERIVED = {
    "partitions": ["My allowed QoS"],
    "software": ["PyTorch personal packages", "TensorFlow personal packages"],
}


def die(msg):
    sys.exit("gpu_report: " + msg)


# --------------------------------------------------------------------------- reading inventories

def is_inventory(d):
    return any(os.path.isfile(os.path.join(d, c["file"])) for c in CATEGORIES)


def expand_folder(path):
    """An inventory folder, or a folder with one inventory subfolder per cluster."""
    if is_inventory(path):
        return [path]
    subs = sorted(os.path.join(path, d) for d in os.listdir(path)
                  if os.path.isdir(os.path.join(path, d)) and is_inventory(os.path.join(path, d)))
    if not subs:
        die("%s contains no gpu_inventory.py output" % path)
    return subs


def read_csv(path):
    """(header, list of row dicts) or (None, None) if the file is missing."""
    if not os.path.isfile(path):
        return None, None
    with open(path, newline="", encoding="utf-8") as fh:
        r = csv.DictReader(fh)
        return list(r.fieldnames or []), list(r)


def read_placeholder(inv):
    try:
        with open(os.path.join(inv, "report.txt"), encoding="utf-8") as fh:
            for line in fh:
                m = re.match(r'^- "(.*)" = could not be determined', line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    return "NA"


def is_number(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def split_list(s):
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def poc_lookup(values, clusters):
    """--poc values: 'details' for every cluster, or 'CLUSTER=details' for one of them."""
    general, per = "", {}
    for v in values or []:
        m = re.match(r"^\s*([^=]+?)\s*=\s*(.*)$", v)
        if m and m.group(1) in clusters:
            per[m.group(1)] = m.group(2).strip()
        else:
            general = v.strip()
    return lambda cl: per.get(cl, general)


def load_source(path, system_override):
    """Everything about one cluster's inventory folder."""
    global NA
    src = {"path": path, "data": {}}
    NA = src["na"] = read_placeholder(path)
    for c in CATEGORIES:
        src["data"][c["key"]] = read_csv(os.path.join(path, c["file"]))
    src["data"]["my_access"] = read_csv(os.path.join(path, "my_access.csv"))
    soft = {r["Item"]: r["Value"] for r in (src["data"]["software"][1] or [])}
    ok = lambda v: v if v not in (None, "", NA) else None
    src["cluster"] = ok(soft.get("Cluster name")) or os.path.basename(os.path.normpath(path))
    src["system"] = system_override or ok(soft.get("Login node default cluster")) or src["cluster"]
    src["collected"] = soft.get("Collected (UTC)", "")
    src["inv_version"] = soft.get("gpu_inventory version") or "before 1.0.0"
    add_derived(src["data"])
    return src


# --------------------------------------------------------------------------- derived fields

def add_derived(data):
    """Compute the fields that combine several files."""
    # partitions: QoS I may use there = my associations (all partitions or this one) ∩ AllowQos
    h, rows = data.get("partitions", (None, None))
    _, access = data.get("my_access", (None, None))
    if rows is not None:
        for r in rows:
            r["My allowed QoS"] = my_qos(r.get("Partition"), r.get("Allowed QoS"), access)
    # software: your personal PyTorch / TensorFlow (from ~/.local), each in its own row placed
    # right after the row of the modules available to all users
    h, rows = data.get("software", (None, None))
    if rows is not None:
        items = {r["Item"]: r["Value"] for r in rows}
        checked = any(i.startswith("My personal packages") for i in items)   # older inventories: no
        personal = []
        for item, val in items.items():
            m = re.match(r"^My personal packages, ~/.local for Python (\S+)", item)
            if m:
                personal.append((m.group(1), val))
        for fw, label in (("PyTorch", "PyTorch modules"), ("TensorFlow", "TensorFlow modules")):
            found = ["%s [~/.local, Python %s]" % (ver, pyver) for pyver, val in personal
                     for name, ver in re.findall(r"(PyTorch|TensorFlow|JAX|jaxlib|Transformers) (\S+?)(?:,|$)", val)
                     if name == fw]
            row = {"Item": fw + " personal packages",
                   "Value": "; ".join(found) if found else ("none found" if checked else NA)}
            pos = next((i + 1 for i, r in enumerate(rows) if r["Item"] == label), len(rows))
            rows.insert(pos, row)


def my_qos(part, part_allow, access):
    if access is None:
        return NA
    qos, known = set(), False
    for a in access:
        if a.get("Partition") in ("all", part) and a.get("Allowed QoS") not in (None, "", NA):
            known = True
            qos |= set(split_list(a["Allowed QoS"]))
    if not known:
        return NA
    allow = split_list(part_allow)
    if allow and "ALL" not in allow and part_allow != NA:
        qos &= set(allow)
    return ", ".join(sorted(qos)) or "none"


# --------------------------------------------------------------------------- field selection

def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def strip_unit(s):
    return re.sub(r"\s*\([^)]*\)\s*$", "", s)


def resolve(specs, available, category):
    """Turn the user's field names into field labels. Exits with a message on unknown names."""
    chosen = []
    for spec in specs:
        n = norm(spec)
        exact = [f for f in available if norm(f) == n or norm(strip_unit(f)) == n]
        hits = exact or [f for f in available if norm(f).startswith(n)] or \
            [f for f in available if n in norm(f)]
        if not hits:
            close = difflib.get_close_matches(spec, available, n=3, cutoff=0.4)
            die("--%s: no field matches '%s'.%s\nUse --list-fields to see them all."
                % (category.replace("_", "-"), spec,
                   (" Did you mean: " + "; ".join(close) + "?") if close else ""))
        chosen += [f for f in hits if f not in chosen]
    return chosen


def parse_spec(values):
    """None (option not given), 'all', 'none', or a list of field names."""
    if not values:
        return None
    items = [x.strip() for v in values for x in v.split(";") if x.strip()]
    low = [x.lower() for x in items]
    if low == ["all"]:
        return "all"
    if low == ["none"]:
        return "none"
    if "all" in low or "none" in low:
        die("'all' and 'none' cannot be combined with field names")
    return items


def available_fields(cat, src):
    header, rows = src["data"][cat["key"]]
    if rows is None:
        return None
    if cat.get("items"):
        return [r["Item"] for r in rows]
    return [h for h in header if h not in cat["ids"]] + \
        [d for d in DERIVED.get(cat["key"], []) if d not in header]


def union(lists):
    out = []
    for l in lists:
        out += [x for x in l if x not in out]
    return out


# --------------------------------------------------------------------------- building sections
# A section: {"key", "title", "layout", "ids", "fields", "records"}; every record is a dict with
# System, Cluster, the identifier fields and the selected fields.

def filter_rows(key, rows, args, note):
    if key == "partitions" and not args.all_partitions:
        unknown = [r["Partition"] for r in rows if r.get("Accessible to me") == NA]
        hidden = [r["Partition"] for r in rows if r.get("Accessible to me") == "no"]
        rows = [r for r in rows if r.get("Accessible to me") != "no"]
        if hidden:
            note("Partitions you cannot use are hidden (%s); --all-partitions shows them." % ", ".join(hidden))
        if unknown:
            note("Could not determine whether you can use: %s (shown)." % ", ".join(unknown))
    if key == "storage" and not args.all_mounts:
        n0 = len(rows)
        rows = [r for r in rows if is_number(r.get("My block quota (GiB)")) or
                is_number(r.get("My file quota (files)"))]
        if len(rows) < n0:
            note("Storage: %d filesystem(s) without a quota for you are hidden; --all-mounts shows them."
                 % (n0 - len(rows)))
    if key in ("python_envs", "python_envs_gpu") and not args.all_envs:
        n0 = len(rows)
        rows = [r for r in rows if r.get("Python version") not in (NA, "", None)]
        if len(rows) < n0:
            note("%s: %d environment(s) that could not be loaded are hidden; --all-envs shows them."
                 % (CAT[key]["title"], n0 - len(rows)))
    return rows


def collapse(records, cols):
    """Merge records of the same system that differ only in Cluster (login-node data); their
    clusters, and contact persons if they differ, are listed together."""
    out, index = [], {}
    for r in records:
        k = (r[SYS],) + tuple(r.get(c, "") for c in cols)
        if k in index:
            o = index[k]
            if r[CL] not in o[CL].split(", "):
                o[CL] += ", " + r[CL]
            if r.get(POC) and r[POC] not in o[POC].split("; "):
                o[POC] = (o[POC] + "; " + r[POC]) if o[POC] else r[POC]
        else:
            index[k] = dict(r)
            out.append(index[k])
    return out


def build_from_folders(sources, specs, args, notes):
    global NA
    several = len(sources) > 1
    sections = []
    for cat in CATEGORIES:
        key = cat["key"]
        spec = specs[key]
        if spec == "none" or (spec is None and cat["default"] is None):
            continue
        avail = {id(s): available_fields(cat, s) for s in sources}
        have = [s for s in sources if avail[id(s)] is not None]
        if not have:
            notes.append(("", "", "%s: %s is not in the inventory." % (cat["title"], cat["file"])))
            continue
        allf = union(avail[id(s)] for s in have)
        if spec is None:
            fields = [f for f in cat["default"] if f in allf]
        elif spec == "all":
            fields = allf
        else:
            fields = resolve(spec, allf, key)
        records, n_notes = [], len(notes)
        for s in sources:
            NA = s["na"]

            def note(text, s=s):
                notes.append((s["system"], s["cluster"], text))

            if avail[id(s)] is None:
                if several:
                    note("%s: %s is not in this cluster's folder." % (cat["title"], cat["file"]))
                continue
            if spec is None:
                missing = [f for f in cat["default"] if f not in avail[id(s)]]
                if missing:
                    note("%s: not in this inventory (made by an older gpu_inventory.py, or not "
                         "collected): %s" % (cat["title"], "; ".join(missing)))
            rows = filter_rows(key, s["data"][key][1], args, note)
            if cat.get("items"):
                by = {r["Item"]: r["Value"] for r in rows}
                records.append(dict({POC: s["poc"], SYS: s["system"], CL: s["cluster"]},
                                    **{f: by.get(f, "") for f in fields}))
            else:
                for r in rows:
                    rec = {POC: s["poc"], SYS: s["system"], CL: s["cluster"]}
                    rec.update({c: r.get(c, "") for c in cat["ids"] + fields})
                    records.append(rec)
        if cat.get("system_level"):
            records = collapse(records, cat["ids"] + fields)
        if not records:
            if len(notes) == n_notes:
                notes.append(("", "", "%s: nothing to show." % cat["title"]))
            continue
        sections.append(dict(key=key, title=cat["title"], layout=cat["layout"], ids=cat["ids"],
                             fields=fields, records=records))
    return sections


def merge_notes(notes):
    """Notes identical except for the cluster become one note listing the clusters."""
    out, index = [], {}
    for sy, cl, text in notes:
        k = (sy, text)
        if k in index:
            o = index[k]
            if cl and cl not in o[1].split(", "):
                o[1] = (o[1] + ", " + cl) if o[1] else cl
        else:
            index[k] = [sy, cl, text]
            out.append(index[k])
    return [tuple(n) for n in out]


def select_merged(sections, specs):
    """Field selection on sections read from XLSX reports: default = keep everything."""
    out = []
    for sec in sections:
        spec = specs.get(sec["key"])
        if spec == "none":
            continue
        if spec not in (None, "all"):
            sec = dict(sec, fields=resolve(spec, sec["fields"], sec["key"]))
        out.append(sec)
    return out


# --------------------------------------------------------------------------- grids
# A grid is the table as it is shown and saved: a list of rows (lists of strings).

def to_grid(sec, rows=False):
    """(grid, number of header rows, number of frozen label columns). The terminal and CSV use the
    section's layout; rows=True (XLSX) always gives one row per record, labels as column headers."""
    if sec["layout"] == "columns" and not rows:
        labels = [POC, SYS, CL] + sec["ids"] + sec["fields"]
        return ([[lab] + [r.get(lab, "") for r in sec["records"]] for lab in labels],
                3 + len(sec["ids"]), 1)
    cols = [POC, SYS, CL] + sec["ids"] + sec["fields"]
    return [cols] + [[r.get(c, "") for c in cols] for r in sec["records"]], 1, len(cols) - len(sec["fields"])


def from_grid(key, layout, ids, title, grid, where):
    """Rebuild a section from an XLSX sheet (one row per record, labels in the first row).
    `layout` is how the section is shown on screen and in CSV files."""
    grid = [row for row in grid if any(c != "" for c in row)]
    if not grid:
        return None
    width = max(len(r) for r in grid)
    grid = [r + [""] * (width - len(r)) for r in grid]
    cols = grid[0]
    if cols[:3] != [POC, SYS, CL]:
        die("%s, sheet %s: not in the current report layout (first columns Contact person, System, "
            "Cluster). It was probably made by an older gpu_report.py: make it again from its "
            "inventory folder." % (where, key))
    records = [r for r in (dict(zip(cols, row)) for row in grid[1:]) if any(v != "" for v in r.values())]
    return dict(key=key, title=title, layout=layout, ids=ids, fields=cols[3 + len(ids):], records=records)


def merge_sections(all_sections):
    """Concatenate sections with the same key (records in input order, fields united)."""
    out = {}
    for sec in all_sections:
        if sec["key"] in out:
            o = out[sec["key"]]
            o["fields"] = union([o["fields"], sec["fields"]])
            o["records"] += sec["records"]
        else:
            out[sec["key"]] = dict(sec, records=list(sec["records"]))
    order = [c["key"] for c in CATEGORIES]
    return sorted(out.values(), key=lambda s: order.index(s["key"]) if s["key"] in order else 99)


# --------------------------------------------------------------------------- XLSX (standard library)

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_ILLEGAL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f]")
NUMERIC = re.compile(r"^-?\d+(\.\d+)?$")
NOT_NUMERIC = re.compile(r"contact|version|format|capability|cuda|build|driver|python|node group|partition|qos$|"
                         r"mount point|environment|system|cluster|item", re.I)


def col_letter(i):
    s, i = "", i + 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def col_index(letters):
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n - 1


def _cell(ref, value, style, numeric):
    v = _ILLEGAL.sub("", str(value))
    if numeric and NUMERIC.match(v):
        return '<c r="%s" s="%d"><v>%s</v></c>' % (ref, style, v)
    return '<c r="%s" s="%d" t="inlineStr"><is><t xml:space="preserve">%s</t></is></c>' % (ref, style, escape(v))


def sheet_xml(grid, header_rows, label_cols, numeric_label, first):
    """Worksheet XML. Values become numbers only where the field has a numeric meaning
    (not versions, names...), so that "3.10" or "12.10" are never turned into 3.1 or 12.1."""
    width = max((len(r) for r in grid), default=0)
    widths = []
    for j in range(width):
        longest = max((max((len(x) for x in str(r[j]).split("\n")), default=0)
                       for r in grid if j < len(r)), default=0)
        widths.append(min(60, max(8, longest)) + 2)
    rows = []
    for i, r in enumerate(grid):
        cells = []
        for j, v in enumerate(r):
            if v == "" or v is None:
                continue
            head = i < header_rows or j < label_cols
            # the label of the value: row label (fields down) or column header (fields across)
            label = grid[i][0] if label_cols == 1 and header_rows > 1 else (grid[0][j] if grid else "")
            num = not head and numeric_label(label)
            cells.append(_cell("%s%d" % (col_letter(j), i + 1), v, 1 if head else 2, num))
        rows.append('<row r="%d">%s</row>' % (i + 1, "".join(cells)))
    xs, ys = label_cols, header_rows
    pane = ""
    if xs or ys:
        act = "bottomRight" if xs and ys else ("bottomLeft" if ys else "topRight")
        pane = '<pane %s%stopLeftCell="%s%d" activePane="%s" state="frozen"/>' % (
            'xSplit="%d" ' % xs if xs else "", 'ySplit="%d" ' % ys if ys else "",
            col_letter(xs), ys + 1, act)
    cols = "".join('<col min="%d" max="%d" width="%d" customWidth="1"/>' % (j + 1, j + 1, w)
                   for j, w in enumerate(widths))
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="%s"><sheetViews><sheetView workbookViewId="0"%s>%s</sheetView></sheetViews>'
            '<sheetFormatPr defaultRowHeight="15"/>%s<sheetData>%s</sheetData></worksheet>'
            % (MAIN_NS, ' tabSelected="1"' if first else "", pane,
               "<cols>%s</cols>" % cols if cols else "", "".join(rows)))


STYLES = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<styleSheet xmlns="%s">'
          '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
          '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
          '<fills count="3"><fill><patternFill patternType="none"/></fill>'
          '<fill><patternFill patternType="gray125"/></fill>'
          '<fill><patternFill patternType="solid"><fgColor rgb="FFDDEBF7"/><bgColor indexed="64"/>'
          '</patternFill></fill></fills>'
          '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
          '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
          '<cellXfs count="3"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
          '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1" '
          'applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>'
          '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1">'
          '<alignment horizontal="left" vertical="top" wrapText="1"/></xf></cellXfs>'
          '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
          '</styleSheet>' % MAIN_NS)


def write_xlsx(path, sheets):
    """sheets: list of dicts (name, grid, header_rows, label_cols, hidden)."""
    numeric_label = lambda label: not NOT_NUMERIC.search(label or "")
    ct = ['<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
          '<Default Extension="xml" ContentType="application/xml"/>',
          '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-'
          'officedocument.spreadsheetml.sheet.main+xml"/>',
          '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-'
          'officedocument.spreadsheetml.styles+xml"/>']
    wb_sheets, wb_rels = [], []
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for i, sh in enumerate(sheets, 1):
            z.writestr("xl/worksheets/sheet%d.xml" % i,
                       sheet_xml(sh["grid"], sh["header_rows"], sh["label_cols"], numeric_label, i == 1))
            ct.append('<Override PartName="/xl/worksheets/sheet%d.xml" ContentType="application/'
                      'vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' % i)
            wb_sheets.append('<sheet name="%s" sheetId="%d"%s r:id="rId%d"/>'
                             % (escape(sh["name"][:31]), i, ' state="hidden"' if sh.get("hidden") else "", i))
            wb_rels.append('<Relationship Id="rId%d" Type="%s/worksheet" Target="worksheets/sheet%d.xml"/>'
                           % (i, REL_NS, i))
        n = len(sheets) + 1
        wb_rels.append('<Relationship Id="rId%d" Type="%s/styles" Target="styles.xml"/>' % (n, REL_NS))
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">%s</Types>'
                   % "".join(ct))
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Relationships xmlns="%s"><Relationship Id="rId1" Type="%s/officeDocument" '
                   'Target="xl/workbook.xml"/></Relationships>' % (PKG_NS, REL_NS))
        z.writestr("xl/workbook.xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<workbook xmlns="%s" xmlns:r="%s"><bookViews><workbookView activeTab="0"/></bookViews>'
                   '<sheets>%s</sheets></workbook>' % (MAIN_NS, REL_NS, "".join(wb_sheets)))
        z.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Relationships xmlns="%s">%s</Relationships>' % (PKG_NS, "".join(wb_rels)))
        z.writestr("xl/styles.xml", STYLES)


def _num_text(txt):
    try:
        f = float(txt)
    except ValueError:
        return txt
    return str(int(f)) if f.is_integer() and abs(f) < 1e15 else repr(f)


def read_xlsx(path):
    """{sheet name: grid of strings}. Handles files written here and files re-saved by Excel or
    LibreOffice (shared strings, numbers, cells without explicit references)."""
    m = "{%s}" % MAIN_NS
    try:
        z = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as e:
        die("cannot open %s: %s" % (path, e))
    with z:
        names = set(z.namelist())
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = {r.get("Id"): r.get("Target") for r in rels}
        shared = []
        if "xl/sharedStrings.xml" in names:
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(m + "si"):
                shared.append("".join(t.text or "" for t in si.iter(m + "t")))
        sheets = {}
        for sh in wb.find(m + "sheets"):
            t = target.get(sh.get("{%s}id" % REL_NS), "")
            p = t.lstrip("/") if t.startswith("/") else "xl/" + t
            if p not in names:
                continue
            cells, nrow = {}, 0
            ws = ET.fromstring(z.read(p))
            for ri, row in enumerate(ws.iter(m + "row")):
                r = int(row.get("r", nrow + 1)) - 1
                nrow, col = r + 1, -1
                for c in row.findall(m + "c"):
                    ref = c.get("r")
                    col = col_index(re.match(r"([A-Z]+)", ref).group(1)) if ref else col + 1
                    typ = c.get("t")
                    if typ == "inlineStr":
                        val = "".join(x.text or "" for x in c.iter(m + "t"))
                    else:
                        v = c.find(m + "v")
                        txt = v.text if v is not None and v.text is not None else ""
                        if typ == "s":
                            val = shared[int(txt)] if txt else ""
                        elif typ == "b":
                            val = "TRUE" if txt == "1" else "FALSE"
                        elif typ in ("str", "e"):
                            val = txt
                        else:
                            val = _num_text(txt) if txt else ""
                    cells[(r, col)] = val
            nr = max((k[0] for k in cells), default=-1) + 1
            nc = max((k[1] for k in cells), default=-1) + 1
            sheets[sh.get("name")] = [[cells.get((i, j), "") for j in range(nc)] for i in range(nr)]
        return sheets


def _sheet_records(grid):
    """Rows of a simple sheet (header row + data rows) as dicts keyed by the header."""
    if not grid:
        return []
    head = grid[0]
    return [dict(zip(head, row + [""] * (len(head) - len(row)))) for row in grid[1:]]


def load_xlsx_report(path, notes, sources):
    sheets = read_xlsx(path)
    meta, fmt = {}, None
    for row in sheets.get("_meta", [])[1:]:
        if len(row) >= 4 and row[0]:
            meta[row[0]] = dict(layout=row[1], title=row[2], ids=[x for x in row[3].split(" | ") if x])
            if len(row) >= 5 and row[4]:
                fmt = row[4]
    # reports without a format number were made just before versions existed, in format 1
    try:
        fmt = int(float(fmt)) if fmt else 1
    except ValueError:
        die("%s: unreadable report format '%s'" % (path, fmt))
    if fmt > FORMAT:
        die("%s uses report format %d, made by a newer gpu_report.py; this one (version %s) reads "
            "format %d. Use the newer gpu_report.py." % (path, fmt, VERSION, FORMAT))
    if fmt < FORMAT:
        die("%s uses the older report format %d; this gpu_report.py (version %s) reads format %d. "
            "Make that report again from its inventory folder." % (path, fmt, VERSION, FORMAT))
    sections = []
    for name, grid in sheets.items():
        info = meta.get(name) or (dict(layout=CAT[name]["layout"], title=CAT[name]["title"],
                                       ids=CAT[name]["ids"]) if name in CAT else None)
        if info is None:
            continue
        sec = from_grid(name, info["layout"], info["ids"], info["title"], grid, path)
        if sec and sec["records"]:
            sections.append(sec)
    if not sections:
        die("%s does not look like a report written by gpu_report.py" % path)
    for rec in _sheet_records(sheets.get("notes")):
        if rec.get("Note"):
            notes.append((rec.get(SYS, ""), rec.get(CL, ""), rec["Note"]))
    n_sources = len(sources)
    for rec in _sheet_records(sheets.get("sources")):
        if rec.get(SYS) or rec.get(CL):
            sources.append(dict(poc=rec.get(POC, ""), system=rec.get(SYS, ""), cluster=rec.get(CL, ""),
                                collected=rec.get("Collected (UTC)", ""), path=rec.get("Source", ""),
                                inv_version=rec.get("gpu_inventory version") or "before 1.0.0",
                                report_version=rec.get("gpu_report version") or "before 1.0.0",
                                report=path))
    if len(sources) == n_sources:
        # report made without --sources-and-notes: take its systems and clusters from the tables
        found = {}
        for sec in sorted(sections, key=lambda x: bool(CAT.get(x["key"], {}).get("system_level"))):
            for r in sec["records"]:
                cls = [c for c in r.get(CL, "").split(", ") if c]
                for c in cls:
                    found.setdefault((r.get(SYS, ""), c), r.get(POC, "") if len(cls) == 1 else "")
        for (sy, cl), poc in found.items():
            sources.append(dict(poc=poc, system=sy, cluster=cl, collected="", path="", inv_version="",
                                report_version="", report=path))
    return sections


# --------------------------------------------------------------------------- terminal output

def wrap(s, w):
    s = str(s)
    return (textwrap.wrap(s, w, break_long_words=True, break_on_hyphens=False) or [""]) if s else [""]


def render(grid, widths, header_rows):
    out = []
    for i, r in enumerate(grid):
        cells = [wrap(c, widths[j]) for j, c in enumerate(r)]
        for k in range(max(len(c) for c in cells)):
            out.append("  ".join((c[k] if k < len(c) else "").ljust(widths[j])
                                 for j, c in enumerate(cells)).rstrip())
        if i == header_rows - 1:
            out.append("  ".join("-" * w for w in widths))
    return out


def print_section(sec, term, maxw):
    grid, hr, lc = to_grid(sec)
    print("\n" + sec["title"])
    print("=" * len(sec["title"]))
    natural = lambda j: max(len(str(r[j])) for r in grid)
    if sec["layout"] == "columns":
        lw = min(natural(0), 45)
        cols = list(range(1, len(grid[0])))
        while cols:                      # as many record columns per block as fit the terminal
            block, width = [], lw
            for j in cols:
                w = min(natural(j), maxw)
                if block and width + 2 + w > term:
                    break
                block.append(j)
                width += 2 + w
            for line in render([[r[0]] + [r[j] for j in block] for r in grid],
                               [lw] + [min(natural(j), maxw) for j in block], hr):
                print(line)
            cols = cols[len(block):]
            if cols:
                print()
    else:
        n = len(grid[0])
        ws = [min(natural(j), maxw) for j in range(n)]
        while sum(ws) + 2 * (n - 1) > term and max(ws) > 12:   # shrink the widest until it fits
            ws[ws.index(max(ws))] -= 1
        for line in render(grid, ws, hr):
            print(line)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 epilog=__doc__.split("\n\n", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", metavar="FOLDER_OR_XLSX",
                    help="gpu_inventory.py output folder(s) (default: newest here), or XLSX reports to merge")
    for c in CATEGORIES:
        ap.add_argument("--" + c["key"].replace("_", "-"), action="append", metavar="SPEC",
                        help="%s: all, none, or 'field; field; ...'%s" % (
                            c["title"], "" if c["default"] else " (default: none)"))
    ap.add_argument("--all-partitions", action="store_true", help="also show partitions you cannot use")
    ap.add_argument("--all-mounts", action="store_true", help="also show filesystems without a quota for you")
    ap.add_argument("--all-envs", action="store_true", help="also show Python environments that could not be loaded")
    ap.add_argument("--system", metavar="NAME", help="name of the system in the tables (default: the login "
                    "node's default Slurm cluster); useful before merging reports of different sites")
    ap.add_argument("--poc", action="append", metavar="DETAILS",
                    help="contact person for the system, e.g. \"Jane Doe, jane@uni.edu\", shown in a Contact "
                         "person row/column before System. Use 'CLUSTER=DETAILS' (repeatable) to give a "
                         "different contact for one cluster")
    ap.add_argument("--xlsx", metavar="FILE", help="save as an Excel file, one sheet per category")
    ap.add_argument("--csv", metavar="FILE", help="save all sections in one CSV file")
    ap.add_argument("--csv-dir", metavar="DIR", help="save one CSV file per section")
    ap.add_argument("--sources-and-notes", action="store_true",
                    help="also put the sources (inventory folders, collection dates, script versions) and "
                         "the notes in the report: 'sources' and 'notes' sheets in XLSX, sections or files "
                         "in CSV, a Sources list on screen. Notes are always printed on the terminal")
    ap.add_argument("--list-fields", action="store_true", help="list the fields available in each category")
    ap.add_argument("--width", type=int, default=40, help="max width of a table column on screen (default: 40)")
    ap.add_argument("--version", action="version", version="%(prog)s " + VERSION)
    args = ap.parse_args()
    specs = {c["key"]: parse_spec(getattr(args, c["key"])) for c in CATEGORIES}

    inputs = args.inputs
    if not inputs:
        dirs = [d for d in glob.glob("gpu_inventory_*") if os.path.isdir(d)]
        if not dirs:
            die("no gpu_inventory_* folder here; give a folder (or XLSX reports) as argument")
        inputs = [max(dirs, key=os.path.getmtime)]
    xl = [p for p in inputs if p.lower().endswith(".xlsx")]
    if xl and len(xl) != len(inputs):
        die("give either inventory folders or XLSX reports, not both")
    for p in inputs:
        if not os.path.exists(p):
            die("%s does not exist" % p)

    notes, sources = [], []
    if xl:
        if args.system or args.poc:
            die("--system and --poc apply to inventory folders, not to XLSX reports (set them when "
                "making each report)")
        loaded = []
        for p in xl:
            loaded += load_xlsx_report(p, notes, sources)
        if args.list_fields:
            for sec in merge_sections(loaded):
                print("\n--%s  (%s)" % (sec["key"].replace("_", "-"), sec["title"]))
                for f in sec["fields"]:
                    print("    " + f)
            return
        sections = select_merged(merge_sections(loaded), specs)
        seen = {}
        for s in sources:
            seen.setdefault((s["system"], s["cluster"]), []).append(s["report"])
        for (sy, cl), reports in seen.items():
            if len(reports) > 1:
                notes.append((sy, cl, "This system/cluster is in more than one report (%s); all are kept. "
                              "Use --system when making reports of different sites that share cluster "
                              "names." % ", ".join(reports)))
    else:
        folders = []
        for p in inputs:
            folders += expand_folder(p)
        srcs = [load_source(f, args.system) for f in folders]
        poc = poc_lookup(args.poc, {s["cluster"] for s in srcs})
        for s in srcs:
            s["poc"] = poc(s["cluster"])
        sources = [dict(poc=s["poc"], system=s["system"], cluster=s["cluster"], collected=s["collected"],
                        inv_version=s["inv_version"], report_version=VERSION,
                        path=os.path.abspath(s["path"])) for s in srcs]
        if args.list_fields:
            for c in CATEGORIES:
                fl = [available_fields(c, s) for s in srcs]
                print("\n--%s  (%s)" % (c["key"].replace("_", "-"), c["title"]))
                if all(f is None for f in fl):
                    print("    (%s not in this inventory)" % c["file"])
                    continue
                for f in union(f for f in fl if f is not None):
                    print("    %s%s" % (f, "   [default]" if c["default"] and f in c["default"] else ""))
            return
        sections = build_from_folders(srcs, specs, args, notes)

    notes = merge_notes(notes)
    multi = len({(s["system"], s["cluster"]) for s in sources}) > 1
    note_text = lambda n: ("[%s / %s] " % (n[0], n[1]) if multi and (n[0] or n[1]) else "") + n[2]
    src_grid = [[POC, SYS, CL, "Collected (UTC)", "Source", "gpu_inventory version", "gpu_report version"]] + \
        [[s.get("poc", ""), s["system"], s["cluster"], s["collected"], s["path"],
          s.get("inv_version", ""), s.get("report_version", "")] for s in sources]

    def note_poc(sy, cl):
        """Contact person(s) of the cluster(s) a note is about."""
        cls = [c for c in cl.split(", ") if c]
        found = []
        for s in sources:
            if s["system"] == sy and (not cls or s["cluster"] in cls) and s.get("poc") and s["poc"] not in found:
                found.append(s["poc"])
        return "; ".join(found)

    notes_grid = [[POC, SYS, CL, "Note"]] + [[note_poc(n[0], n[1]) if n[0] else ""] + list(n) for n in notes]
    extra = args.sources_and_notes        # sources and notes go into the files only when asked for
    saved = []
    if args.xlsx:
        sheets = []
        for sec in sections:
            grid, hr, lc = to_grid(sec, rows=True)
            sheets.append(dict(name=sec["key"], grid=grid, header_rows=hr, label_cols=lc))
        if extra:
            sheets.append(dict(name="notes", grid=notes_grid, header_rows=1, label_cols=0))
            sheets.append(dict(name="sources", grid=src_grid, header_rows=1, label_cols=0))
        sheets.append(dict(name="_meta", grid=[["key", "layout", "title", "ids", "format"]] +
                           [[s["key"], s["layout"], s["title"], " | ".join(s["ids"]), str(FORMAT)]
                            for s in sections],
                           header_rows=1, label_cols=0, hidden=True))
        write_xlsx(args.xlsx, sheets)
        saved.append(os.path.abspath(args.xlsx))
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            first = True
            if extra:
                w.writerow(["# Sources"])
                w.writerows(src_grid)
                first = False
            for sec in sections:
                if not first:
                    w.writerow([])
                first = False
                w.writerow(["# " + sec["title"]])
                w.writerows(to_grid(sec)[0])
            if extra:
                w.writerow([])
                w.writerow(["# Notes"])
                w.writerows(notes_grid)
        saved.append(os.path.abspath(args.csv))
    if args.csv_dir:
        os.makedirs(args.csv_dir, exist_ok=True)
        for sec in sections:
            with open(os.path.join(args.csv_dir, sec["key"] + ".csv"), "w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerows(to_grid(sec)[0])
        n_files = len(sections)
        if extra:
            for name, grid in (("sources", src_grid), ("notes", notes_grid)):
                with open(os.path.join(args.csv_dir, name + ".csv"), "w", newline="", encoding="utf-8") as fh:
                    csv.writer(fh).writerows(grid)
            n_files += 2
        saved.append("%s (%d files)" % (os.path.abspath(args.csv_dir), n_files))

    out = sys.stderr if saved else sys.stdout
    if saved:
        for s in saved:
            print("Saved " + s)
    else:
        term = shutil.get_terminal_size((160, 40)).columns
        if extra:
            print("Sources:")
            for s in sources:
                print("  %s / %s, collected %s UTC by gpu_inventory %s: %s" % (
                    s["system"], s["cluster"], s["collected"] or NA, s.get("inv_version", "?"), s["path"]))
                print("      contact person: %s" % (s.get("poc") or "-"))
        for sec in sections:
            print_section(sec, term, args.width)
    if notes:
        print("\nNotes:", file=out)
        for n in notes:
            print("  - " + note_text(n), file=out)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:              # e.g. "gpu_report.py | head": stop quietly
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
