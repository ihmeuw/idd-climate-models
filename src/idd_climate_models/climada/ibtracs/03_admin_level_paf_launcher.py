"""IBTrACS CLIMADA stage 3 launcher: one task per (year, basin), both causes per task (each population window read once).

Usage: python 03_admin_level_paf_launcher.py [--admin_level 0|1] [--max_concurrent N] [--dry_run]
"""
import argparse
import getpass
import uuid
from pathlib import Path

import pandas as pd  # type: ignore
from jobmon.client.tool import Tool  # type: ignore
import ibtracs_run_config as cfg  # IBTRACS_VARIANT: official (default) or all_agencies

parser = argparse.ArgumentParser(description="IBTrACS CLIMADA stage 3 launcher")
parser.add_argument("--admin_level", type=int, default=0, choices=[0, 1])
parser.add_argument("--max_concurrent", type=int, default=300)
parser.add_argument("--dry_run", action="store_true", help="Print the tasks that would be submitted and exit")
args = parser.parse_args()

YEARS = cfg.YEARS  # official 1970-2025, all_agencies 1950-2025
BASINS = cfg.BASINS
RELATIVE_RISKS = ["indirect_resp_draw", "indirect_cvd_draw"]

PAF_ROOT = cfg.stage_root("stage2")
SAVE_ROOT = cfg.stage_root("stage3" if args.admin_level == 0 else "stage3_admin1")
SOURCE_ID = cfg.SOURCE_ID
VARIANT_LABEL = cfg.VARIANT_LABEL
EXPERIMENT_ID = cfg.EXPERIMENT_ID
SAMPLE_NAME = "mean"


def _raw_paf_path(year: int, basin: str, relative_risk: str) -> Path:
    """Mirror `raw_paf_path` in 03_admin_level_paf_main.py (the stage 2 output)."""
    return (
        PAF_ROOT / SOURCE_ID / VARIANT_LABEL / EXPERIMENT_ID / str(year) / basin / "raw_paf"
        / f"draw_mean_raw_paf_{relative_risk}_{basin}_{SOURCE_ID}_{EXPERIMENT_ID}_{VARIANT_LABEL}_{year}.tif"
    )


def _stage3_paf_path(year: int, basin: str, relative_risk: str) -> Path:
    """Mirror `stage3_paf_path` in 03_admin_level_paf_main.py."""
    return (
        SAVE_ROOT / SOURCE_ID / VARIANT_LABEL / EXPERIMENT_ID / str(year) / basin / "paf_df"
        / f"paf_{relative_risk}_{SAMPLE_NAME}_{basin}_{SOURCE_ID}_{EXPERIMENT_ID}_{VARIANT_LABEL}_{year}.parquet"
    )


def cause_done(year: int, basin: str, rr: str) -> bool:
    """A cause is done when its parquet exists (>= 1 KB) or the main recorded that its raster touches no admin."""
    p = _stage3_paf_path(year, basin, rr)
    return (p.exists() and p.stat().st_size >= 1024) or p.with_suffix(".no_intersection").exists()


rows = []
no_input = 0
for year in YEARS:
    for basin in BASINS:
        rrs = [rr for rr in RELATIVE_RISKS if _raw_paf_path(year, basin, rr).exists()]
        if not rrs:  # stage 2 wrote nothing: no storms in this basin-year
            no_input += 1
            continue
        rows.append(dict(year=year, basin=basin, done=all(cause_done(year, basin, rr) for rr in rrs)))
tasks_df = cfg.filter_tasks(pd.DataFrame(rows, columns=["year", "basin", "done"]))
print(f"Stage 3 admin {args.admin_level} ({cfg.IBTRACS_VARIANT}): {no_input} basin-years without stage 2 rasters skipped; "
      f"{int(tasks_df.done.sum())} / {len(tasks_df)} done on disk")
remaining_meta = tasks_df[~tasks_df["done"].astype(bool)].copy()  # bool: an empty object mask would select columns

# Peak memory is set by the largest 100 m population window (big admin 0s: US/Canada/Mexico in NA, India in NI).
# Before the to_pm180 and per-piece cleanup fixes, peaks reached ~62G; after them, 11-13G (2026-11-05 tests: 1992/1998
# SP, 2016 WP, 2010 NA). Retries scale memory and runtime by 1.5.
remaining_meta["memory"] = [("30G" if b in ("NA", "NI") else "20G") for b in remaining_meta.basin]
remaining_meta["runtime"] = "20m"
print(f"{len(remaining_meta)} tasks to submit")

if args.dry_run:
    print(remaining_meta.to_string(index=False) if len(remaining_meta) else "(none)")
    raise SystemExit(0)

project = "proj_rapidresponse"
user = getpass.getuser()
wf_uuid = uuid.uuid4()

MAIN_SCRIPT = Path(__file__).resolve().parent / "03_admin_level_paf_main.py"

tool = Tool(name="CLIMADA_stage3_ibtracs")

workflow = tool.create_workflow(
    name=f"CLIMADA_stage3_ibtracs_admin{args.admin_level}_{wf_uuid}",
    max_concurrently_running=args.max_concurrent,
)

workflow.set_default_compute_resources_from_dict(
    cluster_name="slurm",
    dictionary={
        "memory": "10G",
        "cores": 1,
        "runtime": "60m",
        "constraints": "archive",
        "queue": "all.q",
        "project": project,
    }
)

task_templates = {}
for config in remaining_meta[["runtime", "memory"]].drop_duplicates().itertuples():
    config_key = f"{config.runtime}_{config.memory}"
    task_templates[config_key] = tool.get_task_template(
        template_name=f"CLIMADA_stage3_ibtracs_admin{args.admin_level}_{config_key}",
        default_cluster_name="slurm",
        default_compute_resources={
            "queue": "all.q",
            "cores": 1,
            "memory": config.memory,
            "runtime": config.runtime,
            "project": project,
        },
        default_resource_scales={
            "memory": lambda x: int(x * 1.5),
            "runtime": lambda x: int(x * 1.5),
        },
        max_attempts=5,
        command_template=(
            f"{cfg.task_command(MAIN_SCRIPT)} "
            "--year {year} "
            "--basin {basin} "
            "--admin_level {admin_level}"
        ),
        node_args=["year", "basin", "admin_level"],
        task_args=[],
        op_args=[],
    )

tasks = []
for row in remaining_meta.itertuples():
    template = task_templates[f"{row.runtime}_{row.memory}"]
    tasks.append(template.create_task(
        name=f"CLIMADA_stage3_ibtracs_admin{args.admin_level}_yr{row.year}_{row.basin}",
        year=row.year,
        basin=row.basin,
        admin_level=args.admin_level,
    ))

print(f"Number of tasks: {len(tasks)}")
print(f"Number of task templates created: {len(task_templates)}")

if tasks:
    workflow.add_tasks(tasks)
    print("✅ Tasks successfully added to workflow.")
else:
    print("ℹ️ No tasks to submit (all complete on disk).")
    raise SystemExit(0)

try:
    workflow.bind()
    print("✅ Workflow successfully bound.")
    print(f"Running workflow with ID {workflow.workflow_id}.")
    print("For full information see the Jobmon GUI:")
    print(f"https://jobmon-gui.ihme.washington.edu/#/workflow/{workflow.workflow_id}")
except Exception as e:
    print(f"❌ Workflow binding failed: {e}")
    raise SystemExit(1)

try:
    status = workflow.run(seconds_until_timeout=432000)  # 5 days (jobmon default is 10 h)
    print(f"Workflow {workflow.workflow_id} completed with status {status}.")
except Exception as e:
    print(f"❌ Workflow submission failed: {e}")
    raise SystemExit(1)
