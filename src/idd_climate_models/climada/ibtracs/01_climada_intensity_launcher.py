import argparse
import getpass
import subprocess
import sys
import uuid
from pathlib import Path

import pandas as pd  # type: ignore
from jobmon.client.tool import Tool  # type: ignore
import ibtracs_run_config as cfg  # IBTRACS_VARIANT: official (default) or all_agencies

parser = argparse.ArgumentParser(description="Launch IBTrACS CLIMADA stage 1 (intensity / exposure hours) tasks")
parser.add_argument("--dry_run", action="store_true",
                    help="build the task list and templates, print them, and exit before binding the workflow")
parser.add_argument("--max_concurrent", type=int, default=300,
                    help="max tasks of this workflow running at once (default 300)")
args = parser.parse_args()


YEARS = cfg.YEARS  # official 1970-2025, all_agencies 1950-2025
BASINS = cfg.BASINS

SAVE_ROOT = cfg.stage_root("stage1")
SOURCE_ID = cfg.SOURCE_ID
VARIANT_LABEL = cfg.VARIANT_LABEL
EXPERIMENT_ID = cfg.EXPERIMENT_ID


def _task_complete_marker_path(year: int, basin: str) -> Path:
    """Mirror `_task_complete_marker_path` in 01_climada_intensity_main.py."""
    return (
        SAVE_ROOT / SOURCE_ID / VARIANT_LABEL / EXPERIMENT_ID
        / str(year) / basin / "_task_complete.flag"
    )


def task_is_complete(row) -> bool:
    """A stage-1 ibtracs task is complete iff the main script wrote its
    `_task_complete.flag` sentinel after finishing the (year, basin)."""
    return _task_complete_marker_path(int(row.year), row.basin).exists()


# Build (year, basin) combinations
year_basin_combinations = pd.DataFrame(
    [(year, basin) for year in YEARS for basin in BASINS],
    columns=['year', 'basin'],
)
year_basin_combinations = cfg.filter_tasks(year_basin_combinations)


# Per-basin runtime budget (rough, basin-traffic-dependent). Memory starts at a
# flat 7G for every task; tasks that run out of memory or time are retried up to
# 5 attempts with memory and runtime scaled by 1.5x each time (7G -> 10G -> 15G ...).
def assign_runtime(basin):
    if basin in ['NA', 'WP']:
        return '60m'
    elif basin == 'SP':
        return '20m'
    elif basin == 'SI':
        return '15m'
    elif basin in ['EP', 'NI']:
        return '25m'
    else:
        return '15m'


year_basin_combinations['runtime'] = year_basin_combinations['basin'].apply(assign_runtime)
year_basin_combinations['memory'] = '7G'


############################################################################
# Completion derivation (filesystem-based, not Jobmon-based).
#
# A stage-1 ibtracs task writes its `_task_complete.flag` sentinel at the
# end of main() — both for years with storms and for empty years (where
# the early "No storms found" path also touches the flag). Tasks whose
# flag is missing get submitted; otherwise we skip them.
############################################################################
completed_mask = year_basin_combinations.apply(task_is_complete, axis=1)
remaining_meta = year_basin_combinations[~completed_mask].copy()
print(
    f"Completion scan: {completed_mask.sum()} / {len(year_basin_combinations)} "
    f"tasks already done on disk; {len(remaining_meta)} tasks to submit."
)


# Tasks run this launcher's python (cfg.task_command uses sys.executable). From an
# environment without CLIMADA every task would fail on import within seconds, so
# check before submitting anything.
if subprocess.run([sys.executable, "-c", "import climada"], capture_output=True).returncode != 0:
    raise SystemExit(f"❌ {sys.executable} cannot import climada. Run the launcher with climada_env's python.")
print(f"Tasks will run with {sys.executable}")

user = getpass.getuser()
project = "proj_rapidresponse"
wf_uuid = uuid.uuid4()

# Path to the worker script (resolved relative to this launcher so the repo
# can be moved without breaking the command).
MAIN_SCRIPT = Path(__file__).resolve().parent / "01_climada_intensity_main.py"

# Create a tool
tool = Tool(name="IBTracs")
print(f"IBTrACS variant: {cfg.IBTRACS_VARIANT}; years {YEARS[0]}-{YEARS[-1]}; save root {SAVE_ROOT}")


workflow = tool.create_workflow(
    name=f"IBTracs_{wf_uuid}",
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

unique_configs = remaining_meta[['runtime', 'memory']].drop_duplicates()

task_templates = {}
for _, config in unique_configs.iterrows():
    config_key = f"{config['runtime']}_{config['memory']}"
    task_templates[config_key] = tool.get_task_template(
        template_name=f"CLIMADA_stage1_{config_key}",
        default_cluster_name="slurm",
        default_compute_resources={
            "queue": "all.q",
            "cores": 1,
            "memory": config['memory'],
            "runtime": f"{int(config['runtime'].replace('m', ''))}m",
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
            "--basin {basin}"
        ),
        node_args=["year", "basin"],
    )


tasks = []
for row in remaining_meta.itertuples():
    config_key = f"{row.runtime}_{row.memory}"
    template = task_templates[config_key]
    task = template.create_task(
        name=(
            f"ibtracs_stage1_"
            f"year{row.year}_"
            f"basin{row.basin}_"
            f"rt{row.runtime}_"
            f"mem{row.memory}_"
        ),
        year=row.year,
        basin=row.basin,
    )
    tasks.append(task)


print(f"Number of tasks: {len(tasks)}")

if args.dry_run:
    print(f"Dry run: {len(tasks)} tasks in {len(task_templates)} templates (max_concurrent {args.max_concurrent}); "
          f"not binding or running the workflow.")
    for t in tasks[:10]:
        print(f"  {t.name}: {t.command}")
    if len(tasks) > 10:
        print(f"  ... and {len(tasks) - 10} more")
    raise SystemExit(0)

if tasks:
    workflow.add_tasks(tasks)
    print("✅ Tasks successfully added to workflow.")
else:
    print("ℹ️ No tasks to submit (all complete on disk).")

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
