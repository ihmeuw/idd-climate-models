import argparse
import getpass
import uuid
from pathlib import Path

import pandas as pd  # type: ignore
from jobmon.client.tool import Tool  # type: ignore
import ibtracs_run_config as cfg  # IBTRACS_VARIANT: official (default) or all_agencies

parser = argparse.ArgumentParser(description="Launch IBTrACS CLIMADA stage 2 (one task per basin-year)")
parser.add_argument("--memory_gb", type=int, default=3, help="memory per task (x1.5 on retry)")
parser.add_argument("--runtime_min", type=int, default=10, help="runtime per task (x1.5 on retry)")
parser.add_argument("--max_concurrent", type=int, default=300, help="max tasks running at once")
parser.add_argument("--dry_run", action="store_true",
                    help="build the task list and print it; do not create, bind or submit a workflow")
args = parser.parse_args()

YEARS = cfg.YEARS  # official 1970-2025, all_agencies 1950-2025
BASINS = cfg.BASINS
RELATIVE_RISKS = ["indirect_resp_draw", "indirect_cvd_draw"]

STAGE1_ROOT = cfg.stage_root("stage1")
SAVE_ROOT = cfg.stage_root("stage2")
SOURCE_ID = cfg.SOURCE_ID
VARIANT_LABEL = cfg.VARIANT_LABEL
EXPERIMENT_ID = cfg.EXPERIMENT_ID


def _stage1_dir(year: int, basin: str) -> Path:
    return STAGE1_ROOT / SOURCE_ID / VARIANT_LABEL / EXPERIMENT_ID / str(year) / basin


def _stage2_paf_path(year: int, basin: str, relative_risk: str) -> Path:
    """Mirror `save_raster` / `check_if_draw_complete` in 02_relative_risk_main.py."""
    save_dir = (
        SAVE_ROOT / SOURCE_ID / VARIANT_LABEL / EXPERIMENT_ID
        / str(year) / basin / "raw_paf"
    )
    filename = (
        f"draw_mean_raw_paf_{relative_risk}_{basin}_{SOURCE_ID}_"
        f"{EXPERIMENT_ID}_{VARIANT_LABEL}_{year}.tif"
    )
    return save_dir / filename


def _tif_is_valid(path: Path) -> bool:
    """Exists and is a readable GeoTIFF. Only files under 1 KB are opened:
    a basin-year with one small storm gives a valid ~790-byte TIF, which a
    plain size cutoff would resubmit (and the worker delete) on every run."""
    if not path.exists():
        return False
    size = path.stat().st_size
    if size >= 1024:
        return True
    if size == 0:
        return False
    try:
        import rasterio  # type: ignore
        with rasterio.open(path) as src:
            src.read(1)
        return True
    except Exception:
        return False


def task_is_complete(row) -> bool:
    """A stage-2 ibtracs basin-year is complete iff the draw-mean PAF TIF of
    every cause exists and is valid (mirrors `check_if_draw_complete` in the
    main script, which also loads files of 1 KB and over)."""
    return all(
        _tif_is_valid(_stage2_paf_path(int(row.year), row.basin, relative_risk))
        for relative_risk in RELATIVE_RISKS
    )


# One task per (year, basin): it reads each storm once and writes both causes.
year_basin = pd.DataFrame(
    [(year, basin) for year in YEARS for basin in BASINS],
    columns=['year', 'basin'],
)
year_basin = cfg.filter_tasks(year_basin)


############################################################################
# Completion derivation (filesystem-based, not Jobmon-based).
#
# A task writes one draw-mean raw_paf TIF per cause. Basin-years with a
# missing or < 1KB TIF get submitted; otherwise we skip them.
############################################################################
completed_mask = year_basin.apply(task_is_complete, axis=1)
remaining_meta = year_basin[~completed_mask].copy()
print(
    f"Completion scan: {completed_mask.sum()} / {len(year_basin)} "
    f"basin-years already done on disk; {len(remaining_meta)} not done."
)

# Stage 1 writes one netCDF per storm, so a basin-year read before stage 1
# finished it would be saved without its later storms and never recomputed.
# Refuse to submit until stage 1 has its completion flag for every one.
no_flag = [
    (int(r.year), r.basin) for r in remaining_meta.itertuples(index=False)
    if not (_stage1_dir(int(r.year), r.basin) / "_task_complete.flag").exists()
]
if no_flag:
    print(
        f"❌ Stage 1 is incomplete: {len(no_flag)} of {len(remaining_meta)} basin-years to submit "
        f"have no _task_complete.flag under {STAGE1_ROOT}, e.g. {no_flag[:5]}.\n"
        f"   Finish stage 1 first."
    )
    raise SystemExit(1)

# Basin-years with no storm files (stage 1 finished, nothing to rasterize)
# write no raster, so they would be resubmitted on every launch; skip them.
has_storms = remaining_meta.apply(
    lambda r: any((_stage1_dir(int(r.year), r.basin) / "intensity").glob("*.nc")), axis=1
).astype(bool)
print(f"Skipping {(~has_storms).sum()} basin-years whose stage 1 has no storm files.")
remaining_meta = remaining_meta[has_storms]
print(f"{len(remaining_meta)} tasks to submit.")

if args.dry_run:
    print(f"DRY RUN: not creating, binding or submitting a workflow "
          f"({args.runtime_min} min, {args.memory_gb}G, at most {args.max_concurrent} at once). "
          f"Basin-years that would run:")
    if len(remaining_meta):
        print(remaining_meta.groupby(["basin"])["year"].apply(lambda s: sorted(s.tolist())).to_string())
    raise SystemExit(0)

if remaining_meta.empty:
    print("ℹ️ No tasks to submit (all complete on disk).")
    raise SystemExit(0)


project = "proj_rapidresponse"
user = getpass.getuser()
wf_uuid = uuid.uuid4()

MAIN_SCRIPT = Path(__file__).resolve().parent / "02_relative_risk_main.py"

tool = Tool(name="CLIMADA_stage2_ibtracs")

workflow = tool.create_workflow(
    name=f"CLIMADA_stage2_ibtracs_{wf_uuid}",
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

RUNTIME = f"{args.runtime_min}m"
MEMORY = f"{args.memory_gb}G"
task_template = tool.get_task_template(
    template_name=f"CLIMADA_stage2_ibtracs_yb_{RUNTIME}_{MEMORY}",
    default_cluster_name="slurm",
    default_compute_resources={
        "queue": "all.q",
        "cores": 1,
        "memory": MEMORY,
        "runtime": RUNTIME,
        "project": project,
    },
    default_resource_scales={
        "memory": 1.5,
        "runtime": 1.5,
    },
    max_attempts=5,
    command_template=(
        f"{cfg.task_command(MAIN_SCRIPT)} "
        "--year {year} "
        "--basin {basin}"
    ),
    node_args=["year", "basin"],
    task_args=[],
    op_args=[],
)


tasks = []
for row in remaining_meta.itertuples():
    task = task_template.create_task(
        name=(
            f"CLIMADA_stage2_ibtracs_"
            f"yr{row.year}_"
            f"{row.basin}_"
            f"rt{RUNTIME}_"
            f"mem{MEMORY}"
        ),
        year=row.year,
        basin=row.basin,
    )
    tasks.append(task)


print(f"Number of tasks: {len(tasks)} ({RUNTIME}, {MEMORY}, at most {args.max_concurrent} at once)")

workflow.add_tasks(tasks)
print("✅ Tasks successfully added to workflow.")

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
