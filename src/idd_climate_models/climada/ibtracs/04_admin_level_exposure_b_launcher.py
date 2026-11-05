import re
import getpass
import uuid
from pathlib import Path

import pandas as pd  # type: ignore
from jobmon.client.tool import Tool  # type: ignore
import ibtracs_run_config as cfg  # IBTRACS_VARIANT: official (default) or all_agencies


import argparse as _argparse
_ap = _argparse.ArgumentParser(description="Launch IBTrACS stage 4B (one task per storm) for one admin level")
_ap.add_argument("--admin_level", type=int, required=True, choices=[0, 1])
_ap.add_argument("--max_concurrent", type=int, default=300,
                 help="Jobmon max_concurrently_running for the workflow")
_ap.add_argument("--timeout_days", type=float, default=5,
                 help="Stop the Jobmon client after this long (resumable)")
_ap.add_argument("--dry_run", action="store_true",
                 help="Build the task list and print the summary; submit nothing")
_args = _ap.parse_args()
ADMIN_LEVEL = _args.admin_level

META_ROOT = (cfg.stage_root(f"stage4a_metadata_admin{ADMIN_LEVEL}")
             / cfg.SOURCE_ID / cfg.VARIANT_LABEL / cfg.EXPERIMENT_ID)
SAVE_ROOT = cfg.stage_root(f"stage4b_pafs_admin{ADMIN_LEVEL}")
SOURCE_ID = cfg.SOURCE_ID
VARIANT_LABEL = cfg.VARIANT_LABEL
EXPERIMENT_ID = cfg.EXPERIMENT_ID


def gather_completed_tasks(meta_df: pd.DataFrame) -> set:
    """
    Walk the stage 4B output tree once per (year, basin) combo and return a set
    of `(year, basin, storm_id)` tuples representing completed per-storm
    parquets. Files smaller than 1 KB are treated as incomplete.

    Stage 4B's save function writes each task's output as
    `storm_<storm_id>_<basin>_..._<year>.parquet` under
    `<year>/<basin>/storm_paf/`.
    """
    completed: set = set()
    filename_re = re.compile(r"^storm_(.+?)_")

    for combo in meta_df[["year", "basin"]].drop_duplicates().itertuples(index=False):
        storm_paf_dir = (
            SAVE_ROOT / SOURCE_ID / VARIANT_LABEL / EXPERIMENT_ID
            / str(int(combo.year)) / combo.basin / "storm_paf"
        )
        if not storm_paf_dir.exists():
            continue
        for parquet in storm_paf_dir.glob("storm_*.parquet"):
            if parquet.stat().st_size < 1024:
                continue
            m = filename_re.match(parquet.name)
            if not m:
                continue
            completed.add((int(combo.year), combo.basin, m.group(1)))
    return completed


# Inventory: union of every per-storm metadata parquet 4A wrote.
parquet_files = list(META_ROOT.glob("**/*.parquet"))
dfs = []
for pf in parquet_files:
    try:
        dfs.append(pd.read_parquet(pf))
    except Exception as e:
        print(f"Error reading {pf}: {e}")
# 4A writes an empty parquet for a storm that meets no admin; those carry no columns.
dfs = [d for d in dfs if not d.empty and {"storm_id", "year", "basin"} <= set(d.columns)]
if dfs:
    full_df = pd.concat(dfs, ignore_index=True)
    full_df = full_df[["storm_id", "year", "basin"]].drop_duplicates()
else:
    print(f"No stage 4A storm metadata with rows under {META_ROOT}")
    full_df = pd.DataFrame(columns=["storm_id", "year", "basin"])
full_df = cfg.filter_tasks(full_df)

# Flat 20-min / 5G defaults: most historical storms are small, but every task
# reads the whole admin shapefile (NA admin 1: a 641 MB .shp).
full_df['runtime'] = '20m'
full_df['memory'] = '5G'


############################################################################
# Completion derivation (filesystem-based, not Jobmon-based).
#
# A stage-4B ibtracs task writes one per-storm parquet. We pre-walk the
# output tree once per (year, basin) combo, build a set of done
# (year, basin, storm_id) keys, then filter full_df with a single
# set-membership pass.
############################################################################
_completed_keys = gather_completed_tasks(full_df)
_meta_keys = list(zip(
    full_df["year"].astype(int),
    full_df["basin"],
    full_df["storm_id"].astype(str),
))
_completed_mask = pd.Series([k in _completed_keys for k in _meta_keys], index=full_df.index)
print(
    f"Completion scan: {_completed_mask.sum()} / {len(full_df)} tasks "
    f"already done on disk; {(~_completed_mask).sum()} tasks to submit."
)
full_df = full_df[~_completed_mask].copy()

if _args.dry_run:
    print(f"Admin level {ADMIN_LEVEL}: {len(full_df)} storm tasks would be submitted to {SAVE_ROOT}")
    if len(full_df):
        print(full_df.groupby("basin").size().rename("n_tasks").to_string())
    print("DRY RUN: nothing submitted.")
    raise SystemExit(0)

if full_df.empty:
    # run_ibtracs_chain.sbatch treats this line as success
    print("ℹ️ No tasks to submit (all complete on disk).")
    raise SystemExit(0)


project = "proj_rapidresponse"
user = getpass.getuser()
wf_uuid = uuid.uuid4()

MAIN_SCRIPT = Path(__file__).resolve().parent / "04_admin_level_exposure_b_main.py"

tool = Tool(name="CLIMADA_stage4b_ibtracs")

workflow = tool.create_workflow(
    name=f"CLIMADA_stage4b_ibtracs_{wf_uuid}",
    max_concurrently_running=_args.max_concurrent,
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


unique_configs = full_df[['runtime', 'memory']].drop_duplicates()

task_templates = {}
for _, config in unique_configs.iterrows():
    config_key = f"{config['runtime']}_{config['memory']}"
    task_templates[config_key] = tool.get_task_template(
        template_name=f"CLIMADA_stage4b_ibtracs_{config_key}",
        default_cluster_name="slurm",
        default_compute_resources={
            "queue": "all.q",
            "cores": 1,
            "memory": config['memory'],
            "runtime": f"{int(config['runtime'].replace('m', ''))}m",
            "project": project,
        },
        default_resource_scales={
            "memory": lambda x: int(x * 6),
            "runtime": lambda x: int(x * 1.25),
        },
        max_attempts=5,
        command_template=(
            f"{cfg.task_command(MAIN_SCRIPT)} "
            "--year {year} "
            "--basin {basin} "
            "--storm_id {storm_id} "
            "--admin_level {admin_level}"
        ),
        node_args=["year", "basin", "storm_id", "admin_level"],
        task_args=[],
        op_args=[],
    )


tasks = []
for row in full_df.itertuples():
    config_key = f"{row.runtime}_{row.memory}"
    template = task_templates[config_key]
    task = template.create_task(
        name=(
            f"CLIMADA_stage4b_ibtracs_"
            f"yr{row.year}_"
            f"{row.basin}_"
            f"st{row.storm_id}_"
            f"admin{ADMIN_LEVEL}_"
            f"rt{row.runtime}_"
            f"mem{row.memory}"
        ),
        year=row.year,
        basin=row.basin,
        storm_id=row.storm_id,
        admin_level=ADMIN_LEVEL,
    )
    tasks.append(task)


print(f"Number of tasks: {len(tasks)}")
print(f"Number of task templates created: {len(task_templates)}")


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
    status = workflow.run(seconds_until_timeout=int(_args.timeout_days * 24 * 3600))  # jobmon default is 10 h
    print(f"Workflow {workflow.workflow_id} completed with status {status}.")
except Exception as e:
    print(f"❌ Workflow submission failed: {e}")
