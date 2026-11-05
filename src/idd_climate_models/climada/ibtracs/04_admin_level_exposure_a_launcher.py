import argparse
import getpass
import uuid
from pathlib import Path

import pandas as pd  # type: ignore
from jobmon.client.tool import Tool  # type: ignore
import ibtracs_run_config as cfg  # IBTRACS_VARIANT: official (default) or all_agencies


parser = argparse.ArgumentParser(description="Launch IBTrACS stage 4A for one admin level")
parser.add_argument("--admin_level", type=int, default=0, choices=[0, 1])
parser.add_argument("--max_concurrent", type=int, default=300,
                    help="max tasks running at once (caps the load on the shared filesystem)")
parser.add_argument("--dry_run", action="store_true",
                    help="scan and print the tasks, then exit before creating/binding the workflow")
args = parser.parse_args()
ADMIN_LEVEL = args.admin_level
YEARS = cfg.YEARS  # official 1970-2025, all_agencies 1950-2025
BASINS = cfg.BASINS

STAGE1_ROOT = cfg.stage_root("stage1")
SAVE_ROOT = cfg.stage_root(f"stage4a_metadata_admin{ADMIN_LEVEL}")
SOURCE_ID = cfg.SOURCE_ID
VARIANT_LABEL = cfg.VARIANT_LABEL
EXPERIMENT_ID = cfg.EXPERIMENT_ID

# Resources: a (year, basin) task needs at most ~2.5 min of compute in the
# official run (sum of per-storm times, admin 0 and 1); 15 min leaves room for
# start-up and filesystem load. Retries scale both by 1.5 and resume from the
# last saved storm.
TASK_RUNTIME = "15m"
TASK_MEMORY = "15G"
RESOURCE_RETRY_SCALE = 1.5
MAX_ATTEMPTS = 5


def _year_basin_dir(root: Path, year: int, basin: str) -> Path:
    return root / SOURCE_ID / VARIANT_LABEL / EXPERIMENT_ID / str(year) / basin


def stage1_is_complete(year: int, basin: str) -> bool:
    """Stage 1 writes `_task_complete.flag` once a (year, basin) is finished, storms or not."""
    return (_year_basin_dir(STAGE1_ROOT, year, basin) / "_task_complete.flag").exists()


def stage1_has_storms(year: int, basin: str) -> bool:
    """Stage 1 writes intensity files only for landfalling storms."""
    intensity_dir = _year_basin_dir(STAGE1_ROOT, year, basin) / "intensity"
    return intensity_dir.is_dir() and any(intensity_dir.glob("*.nc"))


def task_is_complete(row) -> bool:
    """A stage-4A task is complete iff its `_task_complete.flag` exists (mirrors
    `task_flag_path` in 04_admin_level_exposure_a_main.py; written only when every
    storm of the year finished, including years whose storms produced no records and
    so no parquet), or stage 1 is complete with no landfalling storms (nothing to do)."""
    if (_year_basin_dir(SAVE_ROOT, int(row.year), row.basin) / "_task_complete.flag").exists():
        return True
    return stage1_is_complete(int(row.year), row.basin) and not stage1_has_storms(int(row.year), row.basin)


year_basin_combinations = pd.DataFrame(
    [(year, basin) for year in YEARS for basin in BASINS],
    columns=['year', 'basin'],
)
year_basin_combinations = cfg.filter_tasks(year_basin_combinations)

# A missing stage 1 folder reads as "no storms", so refuse to submit until
# stage 1 has finished every (year, basin) we are about to process.
stage1_missing = [
    (int(r.year), r.basin) for r in year_basin_combinations.itertuples()
    if not stage1_is_complete(int(r.year), r.basin)
]
if stage1_missing:
    print(
        f"❌ Stage 1 is not complete for {len(stage1_missing)} (year, basin) task(s) "
        f"(no _task_complete.flag under {STAGE1_ROOT}): {stage1_missing[:20]}"
        f"{' ...' if len(stage1_missing) > 20 else ''}"
    )
    raise SystemExit(1)


############################################################################
# Completion derivation (filesystem-based, not Jobmon-based).
############################################################################
completed_mask = year_basin_combinations.apply(task_is_complete, axis=1).astype(bool)
remaining_meta = year_basin_combinations[~completed_mask].copy()
print(
    f"Completion scan ({SAVE_ROOT}): {completed_mask.sum()} / {len(year_basin_combinations)} "
    f"tasks already done on disk or without storms; {len(remaining_meta)} tasks to submit."
)

MAIN_SCRIPT = Path(__file__).resolve().parent / "04_admin_level_exposure_a_main.py"
COMMAND_TEMPLATE = (
    f"{cfg.task_command(MAIN_SCRIPT)} "
    "--year {year} "
    "--basin {basin} "
    "--admin_level {admin_level}"
)

if remaining_meta.empty:
    print("ℹ️ No tasks to submit (all complete on disk).")
    raise SystemExit(0)

if args.dry_run:
    print(f"Dry run: {len(remaining_meta)} task(s), {TASK_RUNTIME} / {TASK_MEMORY}, "
          f"x{RESOURCE_RETRY_SCALE} per retry, {MAX_ATTEMPTS} attempts, "
          f"max {args.max_concurrent} concurrent.")
    print(remaining_meta.to_string(index=False, max_rows=40))
    first = remaining_meta.iloc[0]
    print("Example command: " + COMMAND_TEMPLATE.format(
        year=int(first.year), basin=first.basin, admin_level=ADMIN_LEVEL))
    print("Dry run: exiting before the workflow is created or bound.")
    raise SystemExit(0)


project = "proj_rapidresponse"
user = getpass.getuser()
wf_uuid = uuid.uuid4()

tool = Tool(name="CLIMADA_stage4a_ibtracs")

workflow = tool.create_workflow(
    name=f"CLIMADA_stage4a_ibtracs_admin{ADMIN_LEVEL}_{wf_uuid}",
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

# All stage-4A tasks share one resource class — a single template suffices.
task_template = tool.get_task_template(
    template_name=f"CLIMADA_stage4a_ibtracs_{TASK_RUNTIME}_{TASK_MEMORY}",
    default_cluster_name="slurm",
    default_compute_resources={
        "queue": "all.q",
        "cores": 1,
        "memory": TASK_MEMORY,
        "runtime": TASK_RUNTIME,
        "project": project,
        # NA admin 1 reads the LBD shapefile from /snfs1, which only archive nodes mount
        "constraints": "archive",
    },
    default_resource_scales={
        "memory": RESOURCE_RETRY_SCALE,
        "runtime": RESOURCE_RETRY_SCALE,
    },
    max_attempts=MAX_ATTEMPTS,
    command_template=COMMAND_TEMPLATE,
    node_args=["year", "basin", "admin_level"],
    task_args=[],
    op_args=[],
)


tasks = []
for row in remaining_meta.itertuples():
    task = task_template.create_task(
        name=(
            f"CLIMADA_stage4a_ibtracs_"
            f"yr{row.year}_"
            f"{row.basin}_"
            f"admin{ADMIN_LEVEL}"
        ),
        year=row.year,
        basin=row.basin,
        admin_level=ADMIN_LEVEL,
    )
    tasks.append(task)


print(f"Number of tasks: {len(tasks)}")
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
    raise SystemExit(1)
