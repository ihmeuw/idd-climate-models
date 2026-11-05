import argparse
import hashlib
import uuid
import numpy as np
import pandas as pd  # type: ignore
from jobmon.client.tool import Tool  # type: ignore
from pathlib import Path

import source_config as src  # CLIMADA_SOURCE: cmip6 (default) or era5

parser = argparse.ArgumentParser(description="Launch stage 4B for one admin level")
parser.add_argument("--admin_level", type=int, required=True, choices=[0, 1],
                    help="Selects the 4A resource parquet, the output root and the "
                         "--admin_level passed to the main and post-processing scripts")
parser.add_argument("--max_concurrent", type=int, default=2500,
                    help="Jobmon max_concurrently_running for the workflow")
parser.add_argument("--timeout_days", type=float, default=12,
                    help="Stop the Jobmon client after this long (resumable); keep it "
                         "below the SLURM time limit of the job running the launcher")
parser.add_argument("--dry_run", action="store_true",
                    help="Group, check sentinels and print the resource summary; "
                         "write nothing and submit nothing")
args = parser.parse_args()

ADMIN_LEVEL = args.admin_level

# ── Completion check ──────────────────────────────────────────────────────────
# True  — skip groups that already have a sentinel on disk (normal resume).
# False — submit all groups; workers overwrite outputs (fresh run / NFS issues).
CHECK_COMPLETION = True

# ── Resource multipliers ──────────────────────────────────────────────────────
# Applied AFTER group assignment and sentinel check so group composition (and
# therefore sentinel hashes) stays identical regardless of multiplier value.
# Set to 1 for normal runs; 2 to double memory/runtime for retry runs.
MEMORY_MULTIPLIER = 1
RUNTIME_MULTIPLIER = 1

# ── Per-group SLURM requests ──────────────────────────────────────────────────
# Keyed by admin level, then 4A's size class (3/4/5/10/29/70 G): (memory GB,
# fraction of the group's packed 4A runtime estimate to request). Groups are
# packed to MAX_GROUP_RUNTIME_MIN of 4A-estimated runtime.
# Timed on the v3 code (2026-10-17, 2 full groups per class per level,
# /mnt/share/homes/mfiking/climada_4b_timing): peak GiB / runtime as a fraction
# of the estimate:
#   admin 0: 3G 2.3/0.01, 4G 2.3/0.02, 5G 7.8/0.05, 10G 9.7/0.15,
#            29G 21.4/0.15, 70G 47.4/0.23 (in wf 640561, 14% of 3G groups
#            hit 3 GiB, so that class asks 4G)
#   admin 1: 3G 1.0/0.01, 4G 1.5/0.01, 5G 3.9/0.03, 10G 8.6/0.12, 29G 18.2/0.11
# Memory: >= 1.25x peak (admin 0 5G and 10G classes would OOM at 4A's value;
# admin 1 no longer holds v2's ~7.3 GB baseline); 29G/70G admin 0 kept.
# Runtime: 3x the measured fraction, at least MIN_RUNTIME_MIN. Retries scale
# memory x3 and runtime x2.5 (default_resource_scales below).
GROUP_RESOURCES = {
    0: {3: (4, 0.03), 4: (4, 0.06), 5: (10, 0.15), 10: (12, 0.45), 29: (29, 0.45), 70: (70, 0.70)},
    1: {3: (3, 0.03), 4: (3, 0.04), 5: (5, 0.09), 10: (12, 0.36), 29: (24, 0.33)},
}
MIN_RUNTIME_MIN = 30

CLIMADA_ROOT = Path("/mnt/team/rapidresponse/pub/tropical-storms/climada/output")
SAVE_ROOT = src.out(f"stage4b_v3_admin{ADMIN_LEVEL}")
SENTINEL_DIR = SAVE_ROOT / "_sentinels"
MAX_GROUP_RUNTIME_MIN = 360
GROUPED_PARQUET_DIR = (
    src.out(f"stage4a_metadata_v3_admin{ADMIN_LEVEL}") / "_workflow_grouped_tasks_4b"
)

_GROUP_KEY_COLS = [
    "source_id", "variant_label", "experiment_id",
    "batch_year", "basin", "draw", "storm_id", "location_id",
]


def _group_hash(group_df: pd.DataFrame) -> str:
    """Stable MD5 hash of a group's sorted task keys. Same tasks → same hash
    across workflow runs, enabling sentinel-based resume."""
    keys = sorted(group_df[_GROUP_KEY_COLS].itertuples(index=False, name=None))
    return hashlib.md5(str(keys).encode()).hexdigest()


def _load_completed_hashes() -> set[str]:
    """Return the set of group hashes that already have a sentinel on disk."""
    if not SENTINEL_DIR.exists():
        return set()
    return {p.stem for p in SENTINEL_DIR.glob("*.done")}


def assign_groups(
    meta_df: pd.DataFrame, max_runtime_min: int = MAX_GROUP_RUNTIME_MIN
) -> pd.DataFrame:
    """
    Greedy bin-pack tasks into groups whose total serial runtime ≤ max_runtime_min
    minutes. Tasks are sorted by memory_gb desc then runtime_min_binned desc so
    that tasks with the same resource class cluster together — all tasks in a
    group share the same memory_gb, avoiding memory over-allocation on the SLURM
    job.

    Each memory_gb value maps to a single runtime_min_binned, so grouping within
    a class reduces to consecutive batching. Fully vectorised — no Python row loop.

    Returns the same DataFrame (reordered) with a new integer `group_id` column.
    """
    # Within a resource class, keep each storm's rows (one per location)
    # together: the worker reads and resamples a storm once for its run of rows.
    storm_cols = ["source_id", "variant_label", "experiment_id", "batch_year", "basin", "draw", "storm_id"]
    df = meta_df.sort_values(
        ["memory_gb", "runtime_min_binned", *storm_cols, "location_id"],
        ascending=[False, False] + [True] * (len(storm_cols) + 1),
    ).reset_index(drop=True)

    # 0-based rank of each task within its memory class.
    df["_rank"] = df.groupby("memory_gb").cumcount()
    # Tasks that fit in one group for this memory class.
    df["_tpg"] = max_runtime_min // df["runtime_min_binned"]
    # Local group ID within the memory class.
    df["_local_group"] = df["_rank"] // df["_tpg"]

    # Global offset: cumulative group count of all higher-memory classes
    # (they appear first in the sort order).
    class_n_groups = (
        df.groupby("memory_gb")["_local_group"]
        .max()
        .add(1)
        .sort_index(ascending=False)
    )
    class_offset = class_n_groups.cumsum().shift(1, fill_value=0).astype(int)
    df["group_id"] = (df["_local_group"] + df["memory_gb"].map(class_offset)).astype(int)
    df = df.drop(columns=["_rank", "_tpg", "_local_group"])
    return df


# Read resource parquet — keep integer columns numeric for grouping.
meta_df = pd.read_parquet(
    src.out(f"stage4a_metadata_v3_admin{ADMIN_LEVEL}") / "resource_estimation_all_storms.parquet"
)

meta_df["basin"] = meta_df["basin"].fillna("NA")
meta_df["num_cores"] = 1

print(f"Total tasks to group: {len(meta_df):,}")

#######################################################################
project = "proj_rapidresponse"
wf_uuid = uuid.uuid4()

MAIN_SCRIPT = Path(__file__).resolve().parent / "04_admin_level_exposure_b_main.py"
POST_PROCESSING_SCRIPT = (
    Path(__file__).resolve().parent / "04_admin_level_exposure_b_post_processing.py"
)

tool = Tool(name=f"CLIMADA_stage4b_admin{ADMIN_LEVEL}")

workflow = tool.create_workflow(
    name=f"CLIMADA_stage4b_admin{ADMIN_LEVEL}_{wf_uuid}",
    max_concurrently_running=args.max_concurrent,
)

workflow.set_default_compute_resources_from_dict(
    cluster_name="slurm",
    dictionary={
        "memory": "5G",
        "cores": 1,
        "runtime": "5m",
        "constraints": "archive",
        "queue": "all.q",
        "project": project,
    }
)


# --- Group assignment ---
meta_df = assign_groups(meta_df, MAX_GROUP_RUNTIME_MIN)

# Compute stable hash per group and embed it in the DataFrame so workers
# can write their sentinel without recomputing it.
meta_df["group_hash"] = (
    meta_df.groupby("group_id", group_keys=False)
    .apply(lambda g: pd.Series(_group_hash(g), index=g.index))
)

############################################################################################
# Sentinel-based completion scan.
# Each completed group writes a tiny {hash}.done file to SENTINEL_DIR.
# Checking N_groups sentinel files is O(thousands) vs O(millions) for output walks.
# CHECK_COMPLETION=False: skip the check entirely — workers overwrite outputs
# (idempotent) and write new sentinels. Use for fresh runs or NFS latency issues.
if CHECK_COMPLETION:
    completed_hashes = _load_completed_hashes()
    before = meta_df["group_id"].nunique()
    meta_df = meta_df[~meta_df["group_hash"].isin(completed_hashes)].reset_index(drop=True)
    remaining_groups = meta_df["group_id"].nunique()
    print(
        f"Sentinel check: {before - remaining_groups} / {before} groups already done; "
        f"{remaining_groups} groups to submit."
    )
else:
    print("Sentinel check skipped — all groups will be submitted.")

grouped_parquet_path = GROUPED_PARQUET_DIR / f"grouped_tasks_{wf_uuid}.parquet"
if not args.dry_run:
    GROUPED_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    meta_df.to_parquet(grouped_parquet_path, index=False)
    print(f"✅ Grouped task list saved → {grouped_parquet_path}")

# Compute per-group SLURM resources.
# All tasks in a group share the same memory_gb (by construction).
# Round group runtime up to the next 10-minute slot, capped at the budget.
group_meta = (
    meta_df
    .groupby("group_id", as_index=False)
    .agg(
        memory_gb=("memory_gb", "max"),
        total_runtime_min=("runtime_min_binned", "sum"),
        n_tasks=("storm_id", "count"),
    )
)
# Apply multipliers after group assignment so group hashes are unaffected.
level_resources = GROUP_RESOURCES[ADMIN_LEVEL]
unknown = set(group_meta["memory_gb"]) - set(level_resources)
if unknown:
    raise ValueError(f"No admin {ADMIN_LEVEL} 4B resources for 4A class(es) {sorted(unknown)}")
runtime_fraction = group_meta["memory_gb"].map(lambda gb: level_resources[gb][1])
group_meta["memory_gb"] = group_meta["memory_gb"].map(lambda gb: level_resources[gb][0])
group_meta["memory_gb"] = (group_meta["memory_gb"] * MEMORY_MULTIPLIER).astype(int)
group_meta["total_runtime_min"] = (
    group_meta["total_runtime_min"] * RUNTIME_MULTIPLIER * runtime_fraction
)
group_meta["runtime_slot_min"] = (
    (np.ceil(group_meta["total_runtime_min"] / 10) * 10)
    .astype(int)
    .clip(lower=MIN_RUNTIME_MIN, upper=MAX_GROUP_RUNTIME_MIN)
)
group_meta["memory_str"] = group_meta["memory_gb"].astype(str) + "G"
group_meta["runtime_str"] = group_meta["runtime_slot_min"].astype(str) + "m"
if MEMORY_MULTIPLIER != 1 or RUNTIME_MULTIPLIER != 1:
    print(f"Resource multipliers applied: memory ×{MEMORY_MULTIPLIER}, runtime ×{RUNTIME_MULTIPLIER}")

print(
    f"\nGroup summary: {len(group_meta):,} groups from {len(meta_df):,} tasks "
    f"(avg {len(meta_df) / max(len(group_meta), 1):.1f} tasks/group)"
)
print("\n=== Tasks per group runtime slot ===")
print(
    group_meta.groupby("runtime_str")["n_tasks"]
    .agg(["count", "sum"])
    .rename(columns={"count": "n_groups", "sum": "n_tasks"})
    .sort_index()
)
print("\n=== Groups and requested memory-hours per memory class ===")
print(
    group_meta.assign(mem_h=group_meta["memory_gb"] * group_meta["runtime_slot_min"] / 60)
    .groupby("memory_gb")
    .agg(n_groups=("group_id", "size"), n_tasks=("n_tasks", "sum"),
         runtime_min=("runtime_slot_min", "max"), requested_gb_h=("mem_h", "sum"))
    .round(0)
)
if args.dry_run:
    raise SystemExit("DRY RUN: nothing written or submitted.")

# One Jobmon task template per unique (memory, runtime) resource combination.
unique_configs = group_meta[["runtime_str", "memory_str"]].drop_duplicates()
tasks = []
task_templates: dict = {}
for _, config in unique_configs.iterrows():
    config_key = f"{config['runtime_str']}_1_{config['memory_str']}"
    task_templates[config_key] = tool.get_task_template(
        template_name=f"CLIMADA_stage4b_admin{ADMIN_LEVEL}_{config_key}",
        default_cluster_name="slurm",
        default_compute_resources={
            "queue": "all.q",
            "cores": 1,
            "memory": config["memory_str"],
            "runtime": config["runtime_str"],
            "project": project,
        },
        default_resource_scales={
            "memory": 2.0,
            "runtime": 1.5,
        },
        max_attempts=3,
        command_template=(
            f"{src.PYTHON} {MAIN_SCRIPT} "
            f"--grouped_tasks_parquet {grouped_parquet_path} "
            "--group_id {group_id} "
            f"--admin_level {ADMIN_LEVEL}"
        ),
        node_args=["group_id"],
    )

# One Jobmon task per group.
# Create tasks in a shuffled (seeded) order. Jobmon launches roughly in creation
# order, and groups are numbered by memory class (largest first), so in group
# order the first wave would be all 70G admin 0 groups. Shuffled, the running
# mix settles at the job-hour-weighted average (~18 GB admin 0, ~4.5 GB admin 1)
# and one workflow-wide --max_concurrent bounds total memory.
for _, grp in group_meta.sample(frac=1, random_state=0).iterrows():
    config_key = f"{grp['runtime_str']}_1_{grp['memory_str']}"
    task = task_templates[config_key].create_task(
        name=f"CLIMADA_stage4b_admin{ADMIN_LEVEL}_group_{int(grp['group_id'])}",
        group_id=int(grp["group_id"]),
    )
    tasks.append(task)

print(f"\nNumber of group tasks: {len(tasks)}")
print(f"Number of task templates created: {len(task_templates)}")


# Post-processing downstream task: a single task that builds the expected
# 4B output paths from 4A's compiled metadata, parallel-reads every
# per-(storm × loc) parquet, and writes one consolidated parquet.
# Depends on every per-group task so it only fires once 4B is done.
post_processing_template = tool.get_task_template(
    template_name=f"CLIMADA_stage4b_admin{ADMIN_LEVEL}_post_processing",
    default_cluster_name="slurm",
    default_compute_resources={
        "queue": "all.q",
        "cores": 40,
        "memory": "100G",
        "runtime": "240m",
        "project": project,
    },
    default_resource_scales={
        "memory": 1.5,
        "runtime": 2.0,
    },
    max_attempts=2,
    command_template=(
        f"{src.PYTHON} {POST_PROCESSING_SCRIPT} "
        f"--admin_level {ADMIN_LEVEL}"
    ),
    node_args=[],
)

post_processing_task = post_processing_template.create_task(
    name=f"CLIMADA_stage4b_admin{ADMIN_LEVEL}_post_processing",
    upstream_tasks=tasks,
)

workflow.add_tasks(tasks)
workflow.add_tasks([post_processing_task])
print(f"✅ {len(tasks)} group tasks + post-processing task added to workflow.")

try:
    workflow.bind()
except Exception as e:
    print(f"❌ Workflow binding failed: {e}")
    raise SystemExit(1)

print("✅ Workflow successfully bound.")
print(f"Running workflow with ID {workflow.workflow_id}.")
print("For full information see the Jobmon GUI:")
print(f"https://jobmon-gui.ihme.washington.edu/#/workflow/{workflow.workflow_id}")

try:
    # Jobmon's default (10 h) stopped the first stage 1 run mid-way, and v2
    # admin 0 4B alone took ~6 days.
    status = workflow.run(seconds_until_timeout=int(args.timeout_days * 24 * 3600))
    print(f"Workflow {workflow.workflow_id} completed with status {status}.")
except Exception as e:
    print(f"❌ Workflow submission failed: {e}")
