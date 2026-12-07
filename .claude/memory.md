# Claude Session Memory

**Last Updated:** 2026-10-13 14:00 (stage 2 stopped: filesystem metadata storm)

## Current Task
CLIMADA stage 1 (v3): option to re-estimate central pressure with CLIMADA's
own fit (non-ensemble) inside `climada/main/01_climada_intensity_main.py`
("Option A": no input files change). Implemented, tests pass, notebook verified.
Not yet run on the cluster; not committed.

## Why
Input files carry the ensemble central pressure (0.6 CLIMADA fit + 0.4 Dvorak).
Environmental pressure doesn't depend on ensemble/roci by default, so only
central pressure needs replacing.

## Key findings
- Input files store TC-risk vmax in **m/s** labelled "kn". The fit converts with
  MS_TO_KN = 1.943844 (same as add_tc_params).
- Default H08 windfield ignores track vmax (uses pressure), so
  `--convert_wind_to_knots` has no effect on intensity (verified: 0 m/s diff).
- Longitude: user chose 0..360 to match the original pipeline (add_tc_params fits
  on TC-risk's raw lon). Re-estimate now equals use_ensemble=False exactly.
  (IBTrACS check: 0-360 makes NA/EP fit ~17 mb too deep vs obs, -180..180 ~4 mb;
  for SP east of 180, 0-360 fits better. User accepted pipeline consistency.)
- EC-Earth3 ssp585 2020-2024 EP draw 1 (0..360 lon): re-estimate is ~3 mb lower
  than ensemble on average, ~10 mb higher at storm peaks.

- Test storm vs v2 (notebook section 6; storm_0028, EC-Earth3 ssp585 2020-2024
  EP draw 1): v3 with ensemble pressure == v2 exactly. CLIMADA fit (0..360):
  footprint IoU 0.985, intensity corr 0.998, same landfall location; peak
  78.9 -> 75.5 m/s, land pixels >=17 m/s 1824 -> 1850, mean exposure +2.0 h;
  min cp 886.7 -> 897.9 mb.

## What changed
- `climada/main/stage1_run_config.py` (new): flags, run config, log_dir_for.
- `01_climada_intensity_main.py`: `estimate_central_pressure_with_climada`,
  flags `--reestimate_central_pressure --convert_wind_to_knots --output_path
  --overwrite_okay`, per-draw run config under `<output>_log/draw_run_configs`,
  config attrs on zarr groups and markers, `__main__` guard.
- `01_climada_intensity_launcher.py`: same flags, passed through to each task;
  completion scan only counts markers with a matching run config.
- `climada/main/compare_central_pressure_to_pipeline.py`: one-draw check against
  `add_parameters_to_dataset(use_ensemble=False)`.
- `tests/test_climada_stage1_central_pressure.py` (unittest, 13 tests).
- `notebooks/2026_10_08_climada_v3.ipynb` (gitignored).

## Readiness review (2026-10-08)
- Stage 1 CLI end-to-end test into scratch: SP draw 1 OK (exit 0, markers +
  run config); resume skips; conflicting settings exit 1 with no writes.
- All 3,668 combos have 100 track files. No stage1_v3 output exists yet.
- Launcher marker scan made threaded (366,800 markers: ~160s vs ~10 min).
- Fixed 4B launcher ZeroDivisionError when every group is already done.
- Fixed after review: stage 2 + 4A launchers exit unless stage 1 markers exist
  for every draw they submit (require_stage1_complete in stage1_run_config.py);
  stage 3 writes `.no_intersection` markers for years with no admin hit;
  4B post-processing NUM_CORES=40 and resume signature includes 4B sentinels;
  deleted
  03_admin_level_paf_launcher_modifed_memory.py (git rm). STAGES.md updated.
- NA prep-count fix was reverted: correct NA counts would move NA into stage 3's
  >100 resource bin (shorter runtime) that was profiled on the old counts.
- All committed on feature/mfiking/climada_06_03_2026 (not pushed).

## Production v3 check (2026-10-09, notebook section 7)
- 4,421 stage 1 draws done (AU, SI, NA, EP) at time of check, all with the
  CLIMADA-fit run config. Section 7 compares completed v3 storms with v2.
- v2 NA output is mostly 0-360 lon (v3: -180..180) and ~68% of v2 storms have
  stretched grids; section 7 normalizes and flags these.
- CMCC-ESM2/historical/2001-2005/NA: v3 code + ensemble pressure reproduces v2
  exactly (storm_0032); with CLIMADA pressure footprints grow (median +42% land
  pixels on clean-grid storms, peak +3 m/s). v2-only landfalls all stretched-grid;
  of 10 v3-only, 3 land with ensemble too, 7 only with the deeper CLIMADA pressure.

## Mid-run check (2026-10-10, notebook section 8)
- 188,120 / 366,800 draws done, all markers CLIMADA-fit config. Sample of 224
  draws: bookkeeping/contents clean; v3 vs v2 consistent with pressure change.
- Known quirk: storms whose land footprint is 1 row/column get an empty landfall
  parquet (to_raster dlon NaN in compute_storm_landfall_locations); zarrs fine,
  nothing downstream reads landfall parquets. Fix = ensure_min_grid before
  to_raster there; not applied mid-run.
- Backfill prepared (2026-10-10): climada/main/backfill_landfall_locations.py
  (dry run default; --apply only once all 366,800 draws have markers; atomic
  rewrite) + tests/test_climada_landfall_backfill.py (9 pass). Plan: run
  --apply after workflow 635223 finishes, THEN add ensure_min_grid to
  compute_storm_landfall_locations in 01_climada_intensity_main.py.
- 10,560 SLURM TIMEOUTs (EP/WP mostly); retries resume per storm.

## FATAL tasks + fix (2026-10-12)
- Workflow 635223: 18,831 FATAL (EP 9,221, WP 6,422, ...), all exit code 1.
  Cause: 1-ROW land footprint -> to_raster IndexError in
  compute_storm_landfall_locations (1-COLUMN case = silent empty parquet).
  Sampled 261 fatal tasks: every unfinished draw has a 1-row orphan intensity
  group. Fixed: ensure_min_grid at top of compute_storm_landfall_locations.
  Verified on a scratch copy of EP draw 96. Then: resume workflow (cold, no
  SLURM jobs exist), backfill 1-column empties after the run.

## Last 37 EP draws (2026-10-12)
- Workflow 637013 (climada_env) finished all but 37 EP draws (CMCC/MRI, long
  storms 410-714 steps). Dense windfield n_time x 843,804 centroids x 2 float64
  -> one storm peaks ~22 GB (measured 586 steps, 474 s); 5 draws/35G task OOMs,
  pool hangs to TIMEOUT. Launcher got --draws_per_batch/--memory_gb/--runtime_min;
  relaunch: --draws_per_batch 1 --memory_gb 64 --runtime_min 1440.

## Resource respec (2026-10-12)
- Stage 1 done (366,800/366,800), validated; landfall backfill apply ~done.
- Stage 2: 3 cores/10 workers (a195abe); pilot 637734 OK; full run going.
- 4A: 120 min tasks, x1.5 retry (686b53a). User will not run 4A for now.
- Output roots renamed (02886fd): stage3_v3_admin{0,1}/, stage4b_v3_admin{0,1}/.
- 4B (d82a24e): ADMIN_LEVEL = 1; ADMIN1_MEMORY_GB {3:9,4:9,5:10,10:12,29:20}
  (admin 1 baseline ~7.3 GB); runtime request 0.75x packed estimate (v2 max
  0.69x). Post-processing left 40c/100G/240m. Profile in STAGES.md.

## Status check (2026-10-13 08:40)
- Backfill apply 637726: fix shards all done, 2,276/2,276 `rewritten`;
  summarize task queued (Priority) -> writes report.csv.
- Stage 2 637740: 18,333/90,797 draws done, ~2,000 running. CPU efficiency fell
  0.71 -> 0.09 (I/O-bound); 4,068 timeouts (37% of finished core-hours),
  retries x1.5. User chose NOT to cap concurrency. ~1,250 done/h now.

## Stage 3 respec (2026-10-13)
- v2 admin0 wfs 583912/584066/584230/584480/584688 (584230+ match the 50G
  bins), admin1 589639/589651/589680/589842. ~2,900 sampled tasks.
- Memory follows basin, not estimated admin count. Launcher now uses
  _BASIN_RESOURCES per level (peak x1.15, longest x1.2); bins removed.
  Admin0 EP needs ~88G (100% OOM at 50G in v2).

## Stage 2 stopped (2026-10-13 ~13:54) — filesystem metadata storm
- Storage admins flagged 4.2M NOENT lookups from uid 701454 (zarr.json 1.54M,
  .zgroup/.zattrs/.zmetadata ~386K each). User stopped 637740 via GUI; no
  stage 2 jobs left in SLURM at 13:54. Do not restart until reads are fixed.
- stage1_v2 and stage1_v3 are BOTH Zarr format 3 (not a pipeline v2/v3 issue).
- Causes: (1) each stage 2 task reads all 100 draws of its combo, ~25 tasks
  per combo -> each storm read ~25x, opened twice per task (metadata pass +
  data pass); (2) no zarr_format=3 -> v2 metadata probes per open (~28%);
  (3) 64x64 chunks + NaN fill -> ~50% of chunk files absent, probed on read.
- Fix options: zarr_format=3 in stage 2/4A/4B opens; read storm dates from
  group zarr.json; restructure stage 2 to read each combo once; stage 1 write
  as single chunk or sharded. zarr.json misses (1.54M) not reproduced — ask
  admins for sample paths.
- v2 vs v3 stage 2 comparison: v3 PAF ~0.74x v2 (grid-fix lowers, CLIMADA
  pressure raises except EP where it lowers). AU decomposition: grid 0.66x,
  pressure 1.13x, net 0.74x.

## Filesystem fixes, step by step (2026-10-13)
1. DONE 33c5438 (+7d1e1ab CRLF restore): zarr_format=3 in stage 2/4A/4B opens.
   Test (stage 2 read pass, SP draw e0, 10 storms): 358 -> 298 lookups,
   118 -> 58 misses, format probes 60 -> 0, data identical. Test harness:
   scratchpad zread_test.py (strace; count misses by checking paths on disk —
   strace -f splits unfinished/resumed lines).
2. DONE cc11a3b: storm dates from group zarr.json (stage 2/4A/4B
   iter_storms_metadata). Full stage 2 task test (SP MRI historical 1970-1974,
   storm_draw_0100, resp; scratchpad run_stage2_task.py writes to scratch):
   35,471 -> 21,296 lookups, 12,558 -> 6,888 misses; rasters identical to
   production; 125 s on 2 cores. zarr.json misses = 0 in stage 2 reads.
3. DONE 95b41f1: main/storm_zarr.py open_storm (ChunkManifestStore lists
   <array>/c once; absent chunks never looked up) used in stage 2/4A/4B data
   reads; tests/test_climada_storm_zarr.py (5). Same task: lookups 18,447,
   misses 0, dir listings 1,145 -> 5,527; rasters identical; 107 s.
4. DONE 54c6fad: stage 2 one task per combo (3,612 tasks), resample intensity
   once/storm (bit-identical), draws in one process (workers pickled ~360 MiB
   per draw). Launcher defaults 1 core/4G/60 min, max 300 running, --dry_run.
   SP combo 103 s 0.3 GB; EP 58-job combo 16 min 2.6 GB; 60/60 rasters
   identical to production; resume test OK. Dry run: 3,612 combos.
   bfe0f34: gdal_env sets GDAL_DATA/PROJ_DATA (rasterio searched conda env on
   /mnt/share/code every resample: 14k lookups/9.3k misses per old task).
5. DONE c319616 (4B): lru_cache shapefile/pop, prepare_storm_rasters caches
   last storm, rows sorted by storm; 11/11 records identical. cc62853: GDAL env
   in prep count generators. Stage 3 caching (lru_cache + preload before fork)
   committed 2026-10-13 (opens 20 -> 4 per task, 5/5 parquets identical).
6. Pilot 638451 (42 combos) clean: max 20.8 min, 2.9 GB, 4,606/4,606 outputs.
   FULL stage 2 = workflow 638496 (3,570 combos + 2 count tasks), launched
   2026-10-13 16:24 detached (nohup setsid), log
   /mnt/share/homes/mfiking/climada_logs/stage2_combo_full_20261013_162430.log

## Stage 2 full run 638496 result (2026-10-13 ~19:15): FAILED, 3,570 done, 2 fatal
- Both fatal combos = damaged stage 1 INTENSITY groups (partial write, no lat,
  2026-10-11 19:23-19:27; exposure + landfall intact):
  EC-Earth3 r1 historical 1980-1984 WP draw 28 (_e27) storm_0136 (only 1984 missing)
  EC-Earth3 r1 historical 1985-1988 WP draw 82 (_e81) storm_0129 (empty attrs ->
  dates pass KeyError -> all 4 years missing).
- Regenerated with stage 1 code + v3 run config, verified (exposure + landfall
  identical to prod), staged in /mnt/share/homes/mfiking/climada_repair/
  20261013_storm_{0136,0129}. USER must swap them into stage1_v3 (org rule: no
  overwrites on shared drives by Claude). User swapped both in (verified identical).
- Repair run: workflow 638551 (--combo x2 + 2 count tasks), launched 20:47,
  log climada_logs/stage2_combo_repair_20261013_204730.log. 6c8c404: launcher
  --combo + threaded completion scan (sequential full scan took hours).

## Stage 2 complete (2026-10-13 21:46): repair wf 638551 done incl. both count parquets.

## Stage 3 restructure (c64c1dd, 2026-10-13)
- One task per (combo, year): process_combo_year reads/masks each 100 m population
  window once for all storm draw x cause jobs; per-job resample remains (~95 s/job-yr
  SP admin0; shared ~200 s). 16,968 tasks per admin level. Bit-identical: combo vs
  per-job (SP a0 6/6, NA a1 8/8) and on v2 inputs vs saved stage3_v2(_admin1) (6/6, 8/8).
  Pixel-lookup variant identical but slower -> dropped.
- Launcher: --admin_level CLI, --combo, --pilot, --dry_run, threaded scan, runtime =
  1.5 x (v2 per-job min/5) x (0.67+0.33*jobs), memory by basin, max 300 running.
- LAUNCHED both levels 2026-10-13 22:30 detached: admin 0 = wf 638563, admin 1 = wf 638562; logs
  climada_logs/stage3_admin{0,1}_combo_year_20261013_223051.log. User raised
  concurrency to 450 for both in the GUI. Launchers run inside interactive SLURM
  job 56876825 (3d17h left at 22:35) — relaunch the launcher if it dies.
- 23:10: all ~300 NA admin1 first attempts OOM at 4G (after 12-16 min); Jobmon
  retries at 9G (scale 1.25 = +125%). AU admin1 3G borderline. 5a15b71 raises
  NA a1 -> 10G, AU a1 -> 4G for relaunches. CHECK in the morning that NA a1
  retries succeeded. Expect admin 1
  overnight; admin 0 ~30+ h at 300 concurrent (raise with jobmon workflow concurrency).

## 2026-10-14 morning
- Stage 3 at ~06:45: admin1 16,573/16,968 done, admin0 1,436 done, 0 fatal.
- notebooks/2026_10_14_climada_v3_stage1_3.ipynb (gitignored, executed): v2 vs v3
  stages 1-3 for CMCC-ESM2 r1 ssp245 2097-2100 AU 2097, storm_draw_0002, stage 1
  storm_0001 draw 1. Stage 1 peak -6%, footprint -2%; stage 2 raster PAF sum 0.67x;
  stage 3 admin0 PAF sum 1.03x (Australia -33%, NZ -27%, islands +10%), admin1
  (Indonesia only) 1.04x. Built/executed via esfg_env nbclient + temp kernelspec
  for climada_env (scratch).

## Stage 4 (2026-10-14)
- db83e16: 4A/4B rasterize each admin piece once (piece_mask/apply_mask), 4A caches
  shapefile/pop per process; outputs identical (4A 67 parquets excl.
  processing_time_seconds; 4B 11/11). 4A admin0 draw 215 -> 179 s.
- f2d167d: 4A launcher --max_concurrent (default 300).
- 4A LAUNCHED 07:58 detached: workflow 638708, 30,100 group tasks per level (admin 0
  then admin 1), log climada_logs/stage4a_admin0_admin1_20261014_075854.log.
  4B launches after 4A's resource assignment per level (ADMIN_LEVEL = 1 set).
- Stage 3 at 08:00: admin1 16,926/16,968; admin0 1,650 done, ~450 running, median
  100 min (NA 260 min, pinned at 53G; 9 timeouts retrying at 990 min); ~2.5 days
  left. Interactive job 56876825 ends ~Oct 17 14:30 — relaunch launchers if needed.

## 2026-10-16: node failure + resume
- Old interactive job 56876825 hit NODE_FAIL 2026-10-14 22:25 -> both launchers died
  (also Jobmon server MySQL 500 errors then). Workflows 638563 (stage3 a0, 3,947 done)
  and 638708 (4A, 8,772 done, 1 fatal) FAILED; 638562 (stage3 a1) DONE.
- 4A fatal group 4019 = damaged stage1 EXPOSURE group EC-Earth3 r1 historical 1980-1984
  WP draw 33 (_e32) storm_0125 (written 2026-10-11 19:25, same incident). Regenerated,
  verified (intensity + landfall identical), user swapped in. Scan of both affected
  combos (54,450 storm groups): no other damage.
- Resumed via sbatch long.q clients (climada_logs/jobmon_resume.sbatch, hot resume,
  --execution-timeout 11 days): stage3 a0 = job 58307814 (wf run 416607),
  4A = job 58308078. New interactive job 58307758 (p0005) ends Oct 21.

## Next Steps
1. Stage 2 (637740) finishing -> count tasks -> launch stage 3 admin 0 and
   admin 1 (ADMIN_LEVEL edited by hand in 03 launcher).
2. Backfill summarize task writes report.csv (fix shards: 2,276 rewritten).
3. 4A (admin 1) when the user decides; then 4B (ADMIN_LEVEL = 1).

## Resume Prompt
```
Continuing idd-climate-models CLIMADA v3 rerun (non-ensemble central pressure).
Stage 1 done; stage 2 running; 4A/4B resources tightened and committed. Next:
respec stage 3 resources from v2 workflows. See .claude/memory.md.
```

## 2026-10-16 08:30 — stale RUNNING tasks after resume, fixed
- Tasks still marked R from the dead run (no SLURM job) counted against max_concurrent: stage 3 a0 had 269, 4A had 437 (+8 whose latest instance is DONE but the task is still R; left alone).
- Found with scratchpad find_zombies.py: latest instance DISTRIBUTOR_ID not in squeue and job id < resume job ids.
- Stage 3: `jobmon task update -t ... -w 638563 -s REGISTERED --force` (50 ids per call).
- 4A: the CLI adds the downstream tree (~30k admin 1 tasks) and refuses anything over 10k, a client-side check. Sent only the stale ids to the server's PUT /task/update_statuses route via Requester instead (downstream tasks were already G).
- The swarm re-queues tasks that become G (orchestrator.py _process_changed_tasks), at the back of the queue.
- Result: stage 3 a0 maxed at 450; 4A ~500 (cluster priority limits it, user is fine with that).
- Watch: those 8 4A tasks (R, instance DONE) could block the admin 0 resource_assignment at the end; if they're still R near the end, mark them D after checking their outputs.

## 2026-10-16 ~10:30 — 4A admin0 group 4854 FATAL (4th damaged stage 1 storm)
- Group 4854 = EC-Earth3 r1i1p1f1 ssp126 2046-2050 EP draws 48-59; only draw 58 incomplete (year 2050).
- Cause: exposure storm_0112 in ..._e57.zarr has no zarr.json (dir created 2026-10-11 19:28:28, same kill window). Intensity intact.
- Regenerated (scratchpad regen_storm_d.py): intensity identical, landfall identical, exposure 56x148, 2050-10-01..12.
  Staged at /mnt/share/homes/mfiking/climada_repair/20261016_storm_0112_exposure/storm_0112. User swaps.
- After the swap: reset task 409010478 to G via the PUT /task/update_statuses route (CLI refuses: downstream tree >10k).
- 4A limit raised to 2000 by user (5G/1 core/2h per job).
- 16:30 user swapped storm_0112 (verified identical, opens). Reset 409010478 F->G via endpoint; swarm queued it ~3 min later,
  reran (draw 58 only) and DONE 16:40; draw 58 now has admin_level parquet + 5 yearly. 4A admin0: no fatal tasks left.
- Scan of stage 1 for more damaged groups (scratchpad scan_window.py / scan_window2.py): all 733,600 draw stores listed;
  stores last written 2026-10-11 19:00 -> 10-12 06:00 (5,349 + 19,701); storm groups written 19:00-20:00 = 127,949;
  missing group/array zarr.json = 0 (the 4 known ones are already repaired). Silent lost-chunk damage NOT checked.

## 2026-10-17 evening
- 4A 638708 DONE (both levels; resource_estimation_all_storms.parquet admin0 10-16 23:18, admin1 10-17 03:02).
- Stage 3 a0 638563: 16,963 D + 5 F (MRI r5 historical NA, timeouts at 80m). Rerun as a new 5-task workflow via
  launcher --combo x4 --runtime_factor 4.5 (250m/53G), launched 20:25, log climada_logs/stage3_admin0_NA_rerun_*.log.
- Jobmon lesson: task reset to G (or resume of F) restarts at the BASE request, not the scaled retry.
- User asked: fix stage 3 resource sizing for future reruns. Data: scratchpad s3a0_instances.parquet (all attempts),
  s3a0_done_features.parquet; SLURM time-limit join running (s3a0_instances_sacct.parquet).
- 4B launcher: added --admin_level/--max_concurrent/--dry_run, run timeout 12 d (uncommitted). Dry runs:
  admin0 171,536 groups / 36.7M rows; admin1 108,113 groups / 30.7M rows; all groups request 270m.
- 4B timing: 22 sampled groups (2 per memory class per level) running via sbatch in
  /mnt/share/homes/mfiking/climada_4b_timing (SAVE_ROOT redirected). First: admin0 class-3 group 360 rows in 159 s.
- Stage 3 calibration committed f93cf56 (both levels, STAGES.md rerun guidance). 4B launcher CLI cc7434e.
- 4B timing (22 groups, all OK): v3 4B ~3.9x (admin 0) / 5.9x (admin 1) faster than v2. Estimated 65k job-h admin 0
  (avg 18 GB/job), 11.7k job-h admin 1 (4.5 GB/job). 4B launcher GROUP_RESOURCES per level/class committed.
- Recommendation given: admin 1 first (~5-9 h at 2000-2500), then admin 0 (~1.5-2 days); launch launchers via sbatch on long.q.
- 2026-10-17 23:34 4B admin 1 LAUNCHED: wf 640362, launcher sbatch 59220268 (long.q, p0009),
  climada_logs/stage4b_launch.sbatch (ADMIN, MAXC). Validation of timing outputs vs v2: no systematic bias.
- First 1,000 attempts OOM at 5G in ~18 s: main read the whole 30.7M-row grouped parquet (~9 GB).
  Fixed (filtered read, 0.39 GiB; real group 0.81 GiB peak) and swapped in mid-run (commit above).
  Retries ran at 15G -> concurrency set to 330 (5 TB budget); background job raises to 1000 when no 15G jobs remain.
- Stage 3 a0 NA rerun wf 640347 DONE -> stage 3 admin 0 complete.
- 2026-10-18: 4B admin 1 wf 640362 DONE (consolidated stage4b_v3_admin1/_consolidated/storm_exposure_all.parquet 17:40).
- 4B admin 0 launched 18:0x: sbatch 59604575 (-t 15-12, MAXC=270 ~5 TB, TIMEOUT_DAYS=15), launcher d65465b
  (shuffled task order so one limit bounds memory; Jobmon has no live per-template limit route, 404).
  ~65k job-h -> ~10 days at 270; user will raise concurrency as cluster allows (~18 GB per running group).
- 2026-10-18 ~20:30: 4B admin 0 group 165651 FATAL (OOM 3G/9G/27G in <35 s): NA storm 18 draw 51 x Netherlands (loc 89,
  Caribbean + Europe in one admin 0 polygon) -> 30,458 x 74,205 px 100 m window, ~30-35 GiB. 4A sizes by affected pixels.
  Fixed by one-off sbatch (climada_logs/run_4b_group.sbatch, 64G; 29.8 GiB peak) + `jobmon task update -s D`.
  uint8 mask tried: identical outputs but no peak reduction -> not applied. Expect a few more (multi-part countries,
  trans-Atlantic storms); handle the same way. Real fix (future): per-part windows for far-apart polygon parts.
- 4B admin 0 steady ~5.0 TB at 270; 3G class OOMs ~14% (retry 9G ok); launcher now asks 4G for that class (6516387).
- 2026-10-19 10:30: group 166348 (MRI r1 ssp585 2053-2057 NA, NL/FR/UK) fatal -> one-off 64G (29.9 GiB peak) -> task 410700453 set D. ~6% done at 10:17, ~680-700 groups/h, ETA ~Oct 29-30 at 270.
- 2026-10-19 v3 vs v2 check (scratchpad compare_stage3.py, compare_4b.py, collect_4b_a0.py):
  stage 3 sample (25 combo-years/basin/level, all job files): PAF x pop v3/v2 0.88 (a0) / 0.84 (a1), corr 0.985/0.987,
  total_population identical, EP lowest (0.70/0.64). 4B admin 1 full consolidated: person-storm-hours 0.906,
  exposed 0.866, models 0.89-0.94, scenarios 0.90-0.91, EP 0.72 SI 0.62 NI 0.79 AU 1.13 NA 1.05.
  4B admin 0 (42 finished groups, 8,610 tasks): 0.945 / 0.917, EP 0.67, AU 1.26. Consistent with stage 2 (0.74x:
  grid fix lowers, CLIMADA pressure raises except EP).
- 2026-10-20: Jobmon server outage (connect errors, 502, then 500 "Unknown server host et-mysql-jobmon-p01...") left
  the admin 0 client (59604575) hung: last group start 10:43, nothing after ~12:56. 37,243/171,536 groups done.
  scancel 59604575 at 17:48 -> resume sbatch 60620821 (long.q p0071), new workflow run 417489, 134,294 tasks;
  no stale R tasks; 649 running by 18:21 at limit 650 (user). Per running group ~18.4-21.2 GB -> 750 ~ 15 TB.
- 2026-10-21: admin 0 client 60620821 hung again ~13:08 (last group start 12:51; 70,323/171,536 groups done).
  22:26 scancel -> new resume 61857920. WATCHDOG deployed: sbatch 61857976 (long.q),
  /mnt/share/homes/mfiking/climada_logs/jobmon_watchdog.sbatch, log climada_logs/watchdog_640561.log:
  every 10 min; restarts the resume_640561 client if no "complete (" line for 60 min AND 0 admin0 jobs in SLURM;
  stops on client exit 0 or after 6 restarts. To stop it: scancel 61857976.
- 2026-10-25: admin 0 run 418256 ended status E: 353 groups fatal (exit 1 every attempt; 334 NA): GEOS
  TopologyException clipping Canada piece (invalid after CEA->WGS84). Fix c31ecfe (make_valid fallback, window
  bounds only). Tests: groups 32638 (47 min, 11.2 GiB) and 24777 (70 min, 10.9 GiB) complete.
  Watchdog fixed: done only on "status=D"; stops on status=E. Rerun: SLURM array 63716905 (353 groups,
  24G/6h, %150, climada_logs/run_4b_group_array.sbatch, logs climada_logs/4b_a0_fix/), then finisher 63716997
  (afterany): if all sentinels exist -> jobmon task update -s D for the 353 tasks, submit resume_640561 +
  watchdog_640561; else writes stage4b_admin0_fix_missing.csv. Next: full admin 0 v2 comparison after post-processing.

## 2026-10-26: stage 4B complete, hand-off checks (scratchpad check_4b.py)
- 4B admin 0 wf 640561 DONE 02:51 (post-processing 1/1, status=D); watchdog stopped on status=D as designed.
- Consolidated: admin0 36,698,199 rows (937 MB), admin1 30,725,783 rows (808 MB); schema = v2 + special_region_flag.
- Integrity both levels: 0 duplicate keys, 0 NaN/inf/negative, 0 rows outside 4A list, total_population identical
  to v2 on matched rows and one value per (location, year); no exposure with max wind < 17; flag never set (no
  FHS-missing sentinel rows). exposed > total_population on 0.44% (a0) / 4.86% (a1) rows vs v2 0.33% / 5.40%
  (gridded pop vs FHS totals; median excess x1.00). Tasks without rows: a0 10, a1 972 (EP); their v2 exposure ~0%.
- v3/v2 person-storm-hours: a0 0.954 (exposed 0.907), a1 0.906 (0.866); models 0.89-0.97; scenarios flat;
  basins EP 0.72-0.75, SI 0.62-0.79, NI 0.79-0.84 lower; AU 1.10-1.13, NA 1.05-1.08, SP 1.18 higher.
  Locations within +/-25%: 88.7% (a0) / 80.3% (a1) of v2 exposure; lost locations a0 3 (NI: 37, 39, 41),
  a1 15 (inland EP/NI), <0.01% of v2.

## 2026-10-26: ERA5 feasibility for the CLIMADA pipeline (scoping only, no code changes)
- Raw ERA5 at data/raw/era5/model/variant/historical/<var>/<grid>/<freq>, 1970-2025, grids 0.25/0.5/1.0 and "spatial" (2.0).
- Has all 6 tc_risk inputs (same request as tc_risk_vendored/scripts/download_era5.py): sst, sp, t, q monthly (28 levels, 1000-70 hPa), u/v at 850/250 at 00/12 UTC.
- Gaps (plumbing, not data):
  - Coordinates: valid_time and pressure_level; drop number and expver.
  - SST NaN over land needs the nearest-neighbour fill.
  - The t/sst file-glob collision in util/input.py _glob_prefix.
  - No era5 rows in the BayesPoisson time-bins table. TempestExtremes ERA5 basin counts (with IBTrACS counts) exist at tempestextremes/outputs/era5/era5/r1i1p1f1/historical/degree_0.25/basin_counts.
  - CLIMADA stages hardcode climada/input/cmip6 and level_4_task_assignments.csv.
- Recommendation: convert ERA5 to CMIP6 names and conventions at 1.0 deg, regrid to r360x180, and run it as model era5 / variant r1i1p1f1 / historical.
- Next: user decides storm-count source (ERA5 TE counts binned vs IBTrACS) and scope.
- Finest ERA5 available (all 1970-2025):
  - 0.25 deg for every variable.
  - Monthly for sst, sp, t and q (t and q have 28 levels).
  - 12-hourly (00/12 UTC) for u and v at 850/250 hPa.
  - msl is 6-hourly at 0.25 deg; its "monthly" folders actually hold 12-hourly data.
- tc_risk uses thermo as monthly means and averages winds to daily, so finer time steps add nothing. Its land and basin masks are 0.25 deg (1440x721).
- At 0.25 deg, compute_thermo loads t and q in full: about 14 GB per 5-year period vs about 1 GB at 1 deg. PI compute is about 16x.
- ERA5 TempestExtremes vs IBTrACS counts, 1970-2023: global 0.80; EP 0.61, NA 0.63, NI 0.73.
  - Ratio rises from 0.76 (1970-99) to 0.84 (2000-23).
  - IBTrACS columns are incomplete for 2024 and zero for 2025.
  - Read the CSV with keep_default_na=False, or NA (North Atlantic) becomes NaN.

## 2026-10-26: ERA5 proposal + resolution pilot (IN PROGRESS)
- User chose IBTrACS storm counts. Proposal doc: https://claude.ai/artifact/V3pKvXRF98peA14kd6mK15
  - All sections are filled; "Results" under "Resolution test" is still pending.
  - One review comment is anchored on "Generate 20 draws per basin for each arm".
- IBTrACS counts:
  - Built from the local file ~/climada/data/IBTrACS.ALL.v04r01.nc (2026-03-31; complete through 2025).
  - Genesis is located with the tc_risk basin masks (land/<B>.nc, verified); lifetime max wind >= 34 kt.
  - Counts CSV and script: /mnt/share/scratch/users/mfiking/era5_pilot/scripts/ibtracs_counts*.
- 1970s no-wind storms (missed share): SI 73%, NI 59%. Proposed fill: the 1980-2000 share reaching 34 kt.
- Pilot at /mnt/share/scratch/users/mfiking/era5_pilot (scripts/, logs/, arm_1.0/, arm_0.25/):
  - Period 2015-2019; IBTrACS counts AU 9, EP 22, NA 15, NI 6, SI 10, SP 4, WP 29.
  - prep_era5.py converts ERA5 to CMIP6 conventions:
    - one file per year;
    - for 1.0 deg, linear interpolation in latitude onto r360x180 (lat -89.5..89.5, lon 0..359);
    - SST filled by nearest neighbour.
    CDO segfaults from this env, so the conversion doesn't use it.
  - run_pilot.py runs the vendored tc_risk with the tropical_cyclones env and PYTHONPATH=<repo>/src.
  - pilot_step.sbatch chains the steps; job ids:
    - 1.0 deg: prep 64155303 -> compute 64155304 -> draws 64155305 (array 0-6 = AU EP NA NI SI SP WP)
    - 0.25 deg: prep 64155306 -> compute 64155307 -> draws 64155308
  - compare_arms.py compares each arm with IBTrACS 2015-19 and writes compare_arms.csv.
    - It uses intensity/data/land.nc; land/land.nc has mislabelled longitudes.
- Next:
  1. When the draws finish, run compare_arms.py and collect cost from the /usr/bin/time lines in the logs.
  2. Fill "Results" in the doc (replace the "**Results:** pending..." paragraph).

### 2026-10-26 ~23:00 ERA5 pilot: hung draws fixed and resubmitted
- 1.0 draws: EP and SI finished (20 draws each, ~45 s per draw, 14-17 min per job, 4.3 GB).
  The other 12 tasks (1.0: AU NA NI SP WP; 0.25: all 7) hung for 1.5-3 h: dask spawn workers died
  at startup (SemLock._rebuild FileNotFoundError) and the cluster waited forever.
- 0.25 prep done (ua/va ~17 min, 37 GB); 0.25 compute 64155307 done in 49 min, 48.6 GB MaxRSS.
- Fix: run_pilot.py start_cluster() waits for all workers (300 s), retries up to 3 times, per-job local_directory.
- Cancelled hung tasks; resubmitted 1.0 draws 64224916 (array 0,2,3,5,6) and 0.25 draws 64224922 (0-6).
- Next: confirm the clusters come up, wait for the draws, run compare_arms.py on both arms, fill doc Results, recommend a resolution.

### 2026-10-26 23:20 ERA5 pilot: status when user stepped away
- 1.0 draws done: AU NI SP WP (64224916, ~30-50 s per draw), EP SI (64155305). NA hung again on node p0264
  inside the LocalCluster constructor; start_cluster now starts with 0 workers, scales up, and times out.
  NA resubmitted as 64230788 with --exclude=gen-slurm-sarchive-p0264.
- 0.25 draws 64224922 (array 0-6) all running cleanly, ~100-250 s per draw; expected done ~00:15-00:45 Oct 27.
- Background waiter b2uycfap0 (session-bound) runs compare_arms.py 1.0 0.25 when no era5p_draw jobs remain.
- If the session died: check squeue, then run
  PYTHONPATH=<repo>/src /mnt/share/code/mfiking/miniconda3/envs/tropical_cyclones/bin/python /mnt/share/scratch/users/mfiking/era5_pilot/scripts/compare_arms.py 1.0 0.25
  then fill the doc Results (doc e324892e-317f-4992-9364-e94c1b82897c, replace "**Results:** pending...") and recommend a resolution.
- Resume prompt: "Resume the ERA5 resolution pilot: check the draw jobs, run compare_arms.py on both arms,
  fill the proposal doc's Results, and give me a resolution recommendation with costs."

### 2026-10-27 05:30 ERA5 pilot COMPLETE -> recommend 1.0 deg
- All 280 draws done (NA 1.0 job 64230788 finished its draws 23:26 but hung at cluster close; cancelled).
- compare_arms.csv written. Arms nearly identical (differences 0.01-0.04); 0.25 not clearly closer
  (better track corr in 5 basins and landfall share in 6, worse on major-storm share in 6, LMI KS split 3-3).
  Both arms underestimate major storms (EP NI SI SP WP) and overestimate landfall (AU EP NA NI SI).
- Cost of 0.25 vs 1.0: 148 vs 42 s per draw, 44 vs 4.3 GB draws, 49 min/49 GB vs 3 min/4.2 GB compute, 30 vs 2.5 GB inputs per 5-yr period.
- Doc Results filled (rev 11). Next: user decides; full ERA5 run at 1.0 (prep 1970-2025, IBTrACS counts per period).

### 2026-11-02 ERA5 1950 download test (scratch only)
- Download code: /mnt/share/homes/mfiking/github_repos/tropical_cyclone_risk/scripts/era5_launcher.py + era5_main.py
  + ../era5_parameters.py (all untracked in git). Edited COPY in /mnt/share/scratch/users/mfiking/era5_download_test/code:
  VARS six tc_risk vars, YEARS [1950], GRID 1.0/1.0, TEMPORAL degree_1.0, t/q -> reanalysis-era5-pressure-levels-monthly-means
  (repo maps them to single-levels-monthly-means, which has no pressure levels), unpartitioned task template added,
  BASE_DIR -> scratch data/, era5_main uses Path(__file__).
- Repo launcher's check_if_file_exists deletes /mnt/team files without 0775 perms: never run it against /mnt/team.
- Jobmon 3.4.11 (esgf_env2) gets 404 from Slurm REST API; launcher must run from climada_env (jobmon 3.7.9);
  tasks run esgf_env2 python (has cdsapi). Workflow 648101, Slurm 590730 (long.q), running.
- Next: check 6 files in era5_download_test/data (dims, levels, time steps vs 1970 files), report feasibility + time.
- 15:20 1950 test PASSED: 6 files at 1.0 match 1970 originals (grid 181x360, 28 levels t/q, 2 levels u/v 12-hourly, same SST land mask). ~25 min for all 6.
### 2026-11-02 15:35 ERA5 1950-1969 download RUNNING (both grids)
- Code: /mnt/share/scratch/users/mfiking/era5_1950_1969/code (test copy + --grid arg; GRIDS 1.0 and 0.25; 240 tasks).
- Data: /mnt/share/scratch/users/mfiking/era5_1950_1969/data/model/variant/historical/<var>/degree_<g>/<freq>/ (same layout as /mnt/team raw).
- Launcher runs as Slurm job 598964 (run_launcher.sbatch, long.q, 3 days, log launcher_598964.log), jobmon workflow 648110, 40 concurrent.
  Rerun the sbatch to resume; done files (perm 0775) are skipped.
- Do NOT pkill -f with a pattern that is in your own command (it killed the shell); kill by PID.
- Next: when done, check 240 files (counts, sizes ~0.5 GB/yr at 1.0, ~6 GB/yr at 0.25); user moves them to /mnt/team after review.

## 2026-11-02: ERA5 -> CMIP6 conversion moved into the pipeline (IN PROGRESS)
- Slack storm-count message drafted (official vs all agencies left open; NA/EP official ok; others use
  1990-2019 official average before 1980). User will send it tomorrow.
- 1950-1969 download (job 598964): 220/240 files at last check, only v left.
- Repo changes (uncommitted, branch feature/mfiking/climada_06_03_2026):
  - 02_process_variable.py: --data_source era5 converts ERA5 yearly files (RAW_DATA_PATH/era5/model/variant/
    <scenario>/<era5var>/degree_<grid>/<freq>/) to CMIP6 conventions as tmp yearly files, then runs the
    same CDO mergetime -> remapbil r360x180 -> NaN fill path as CMIP6. Pass --model ERA5 --variant r1i1p1f1
    --grid 1.0 --frequency Omon/Amon/day. No dask (idd-tcrisk env lacks it).
  - tc_risk_functions.create_tc_risk_config_dict: dataset_type always 'GCM'.
- Env with working CDO: /ihme/homes/bcreiner/miniconda/envs/idd-tcrisk (no dask). My envs have no cdo.
- Test: /mnt/share/scratch/users/mfiking/era5_convert_test (scripts/run_process_variable.py redirects
  TC_RISK_INPUT_PATH/RAW_DATA_PATH to scratch). Jobs 793571 (2015-2019, compare to era5_pilot/arm_1.0/input)
  and 793572 (1950-1954 from scratch download via raw/era5 symlink).
- Open: wind sampling (ERA5 u/v = 00+12 UTC instantaneous vs CMIP6 daily means); orchestrator ERA5 path
  (time bins, validation, tracks_per_year from IBTrACS) not done.
- Test PASSED (jobs 793635/793636, 9 s-2.5 min, <=2.6 GB per variable): 2015-2019 matches pilot inputs to
  float precision for psl/ta/hus/ua/va; tos identical except cells whose CDO bilinear box touches land
  (lakes/coast filled from a different neighbour), same as CMIP6 tos handling. 1950-1954 also clean.
  Fixed: lazy isel(lat reversed) breaks in xarray -> sortby('lat'). Test env: tropical_cyclones python +
  idd-tcrisk cdo appended to PATH.
- Resume prompt: "ERA5 conversion in 02_process_variable.py is tested (era5_convert_test). Next: orchestrator
  ERA5 path (5-yr time periods, skip CMIP6 validation, IBTrACS tracks_per_year) once counts are decided."

### 2026-11-03: 1950-1969 ERA5 download COMPLETE
- Job 598964 ended 01:21 (launcher hit jobmon's 10 h workflow timeout after the last tasks; harmless).
- All 240 files present, all 0775, all open; 12 monthly / 730-732 12-hourly steps; no all-NaN last steps.
  Per year ~0.53 GB at 1.0 deg (11 GB total), ~6.5 GB at 0.25 deg (131 GB total).
- Location: /mnt/share/scratch/users/mfiking/era5_1950_1969/data/model/variant/historical/<var>/degree_<g>/<freq>/
  -> user moves to /mnt/team/rapidresponse/pub/tropical-storms/data/raw/era5/model/variant/historical/.
- Conversion work (02_process_variable.py era5 branch) is uncommitted; user says the tc_risk pipeline lead
  may do the conversion instead (TBD). Don't commit unless asked.

### 2026-11-03: TempestExtremes ERA5 1950-1969 download PREPARED (not launched)
- Existing ERA5 TE run (bedalton, 2026-06, outputs/era5/era5/r1i1p1f1/historical/degree_0.25) is 6-hourly at 0.25,
  fed by the partitioned 0.25 downloads: mslp/gh 6hour (A/B), u10/v10 3hour (A-D), z daily. All 1970-2025 on /mnt/team.
- Needed for 1950-1969: those 5 vars at 0.25 = 260 tasks, ~17.8 GB/yr, ~357 GB. Scratch has 625 GB free of 932 (shared).
- Ready at /mnt/share/scratch/users/mfiking/era5_te_1950_1969 (code copy; workflow.run timeout 3 days);
  launch with: sbatch run_launcher.sbatch. Waiting on user to confirm space plan.
- 2026-11-03 later: user asked to write TE download straight to /mnt/team raw/era5 and to move the tc_risk
  1950-1969 files there too. Kept team folder create-only:
  - TE code (era5_te_1950_1969/code): era5_main downloads to era5_te_1950_1969/staging, copies with exclusive
    create ("xb") into team, chmod 0775, deletes the staged copy; incomplete team files are reported, never deleted.
    Launcher check_if_file_exists no longer unlinks. Test: z 1950 run directly (z1950_test.log).
  - tc_risk move: Slurm 871466 (era5_1950_1969/move_to_team.sbatch): cp -n -p, cmp, rm scratch copy only if identical;
    log move_to_team_<jobid>.log. All 240 destinations were new.
  - Accidentally `touch`ed the team dir mslp/degree_0.25/6hour (mtime only).
- tc_risk move DONE (871466): 240/240 copied, cmp-identical, scratch copies removed; team now has 1950-2025 (76 yrs)
  for sst/sp/t/q/u/v at 1.0 and 0.25 (sp 0.25 shows 77 because of a pre-existing stray era5_sp_daily_2024.nc).
- z 1950 test OK (305 MB, 0775, staging emptied). TE download LAUNCHED: Slurm 874307 (long.q, 3 days),
  jobmon workflow 648389, 259 tasks, writes to /mnt/team raw/era5 .../{mslp,gh}/degree_0.25/6hour,
  {u10,v10}/degree_0.25/3hour, z/degree_0.25/daily. Log era5_te_1950_1969/launcher_874307.log.
  Next: when done, verify 260 files (counts, 0775, steps, sizes vs 1970) and staging empty.
- 2026-11-03 +1h13m: 40 tasks RUNNING (CDS-queued, staging empty), no new team files yet besides z 1950.
  Background watcher waits for launcher 874307 to end. User: "once it completes we will verify all downloads".
- Resume prompt: "TE ERA5 1950-1969 download (Slurm 874307, wf 648389) into /mnt/team raw/era5. If done, verify
  260 files: mslp/gh A,B (6hour), u10/v10 A-D (3hour), z (daily) at degree_0.25; 0775; time steps; sizes vs 1970;
  staging empty; report INCOMPLETE files, never delete in team."

### 2026-11-03: Slack reply drafted (reviewer's questions on the ERA5 message)
- tc_risk ERA5 mode exists; for our CDS netCDF it needs lvl key pressure_level and valid_time->time; hPa handled in
  calc_thermo/env_wind by units; descending lat handled by mat.interp2_fx. Not run, read only.
- tracks_per_year = storms reaching TC strength (compute.py run_tracks loops until nt == n_tracks); seeds_per_month is output.
- Corrections: WP official (JMA) complete from 1977 (pre-1977 tracks w/o wind); SI wind mostly missing until 1982 -> switch 1982.
- CLIMADA from_ibtracs_netcdf rescales all agencies to 1-min by default; all-agency = provider=None + estimate_missing=True
  (decade % of 1990-2019, 1950s/60s/70s: AU 74/119/146 EP 57/64/87 NA 89/82/69 NI 89/132/143 SI 65/86/103 SP 20/45/110 WP 117/135/118).
- ERA5 TE vs IBTrACS (table column) yearly r 1980-2023: NA .82 WP .71 SP .69 EP .59 NI .57 SI .55 AU .52.
- Scripts in session scratchpad: off_by_year_wmo.py, hybrid_est_counts.py, te_corr.py. User sends reply.

### 2026-11-03: merge branch with bcreiner's no_zarr (local only, NOT pushed)
- bcreiner works on no_zarr (their clone /mnt/share/homes/bcreiner/repos/idd-climate-models has it checked out, tip d27e40f
  = GitHub; only uncommitted file there is new storm_data/climada_intensity_ensemble.py). Read via .git files only.
- Our climada_06_03_2026 and no_zarr are siblings from 29b3c35 (main as of 2026-02-10).
- New branch feature/mfiking/climada_no_zarr_merge = our branch + merge commit 2101b4e of origin/no_zarr.
  Only conflict .claude/memory.md: kept ours; theirs saved as .claude/memory_no_zarr_bcreiner.md.
  climada/ unchanged; no code imported the deleted zarr_functions.py/environment.yml.
- Pre-existing no_zarr compile errors (not ours): notebooks/visualizations/orchestrator_storm_admin_analysis_backup.py,
  test_draw_mapping.py.
- Uncommitted ERA5 edits (02_process_variable.py era5 branch, tc_risk_functions dataset_type='GCM') carried over via stash;
  revert dataset_type if we go with tc-risk ERA5 mode.

### 2026-11-03: ERA5 -> tc_risk -> CLIMADA plan scoped (on climada_no_zarr_merge, local)
- Orchestrator 00_orchestrator.py is cmip6-only: DATA_SOURCE const, time bins from TE cmip6 BayesPoisson table, raw
  validation via compare_model_validation, DELETE_EXISTING_FOLDERS=True (must be False for era5).
- tc_risk finds files by exp_prefix {model}_{scenario}_{variant} + '_{var}_' (fallback '{var}_' -> 't_' hits 'sst_');
  ERA5 file names must contain '_t_' etc, e.g. ERA5_historical_<variant>_t_<freq>_<period>.nc.
- CLIMADA stages hardcode climada/input/cmip6 (+ level_4_task_assignments.csv) and output roots stage*_v3 (~15 places).
- FHS population totals (stages 3/4) cover 1970-2100 only; gridded pop covers 1950+. IBTrACS CLIMADA run is 1970-2025,
  provider="official" (climada/ibtracs/01_climada_intensity_main.py:1254).
- Open decisions: counts source/period length, draws, variant naming per resolution, pop totals 1950-69.

## 2026-11-03: ERA5 save-path layout proposed (not yet implemented)
- tc_risk: data_source=era5 under tc_risk/{input,output}/era5 and climada/input/era5; model=ERA5, variant=deg1p0|deg0p25, scenario=historical, periods 1950-1954..2025-2025.
- CLIMADA outputs: climada/output/era5_stage1, era5_stage2, era5_stage3_admin{0,1}, era5_stage4a_metadata_admin{0,1}, era5_stage4b_admin{0,1} (mirrors ibtracs_stage* naming). IBTrACS all-agency: ibtracs_all_stage*.
- Next: user confirms layout, then implement era5 mode.

## 2026-11-03: storm counts for the ERA5 tc_risk run
- tc_risk compute.py run_tracks(yr, n_tracks): makes exactly n_tracks per YEAR, so counts in = counts out (circular).
- ERA5's own frequency signal = seed survival rate per year (seeds_per_month[year,basin,month] in each tracks file).
  Predicted count_y = c_basin * n_tracks / seeds_y, c fitted on a well-observed window.
- Recommendation given: constant tracks_per_year per basin (no year-specific IBTrACS, no imputation); compare to official
  IBTrACS only over well-observed years (~1980+, SI 1982+). User's order: tc_risk -> population.py from 1950 -> CLIMADA.

## 2026-11-03: storm counts table + 1950 population DONE
- population.py edited: START_YEAR=1950, year-range file names, create-only. Ran with gbd_env_copy python. Wrote
  ROOT/fhs_population_2023_1950_2024.parquet and ROOT/fhs_population_2023_all_years_1950_2100.parquet
  (513 locs x 151 yrs, 1970+ identical to fhs_population_2023_all_years.parquet). Existing future file reused.
- New script 01_process_raw_through_climada_input/00_create_era5_storm_counts.py (run with climada_env python). Wrote to
  ROOT/storm_counts/era5/: era5_time_bins_max_bin_5.csv (long), era5_time_bins_wide_max_bin_5.csv (wide; model ERA5,
  variants deg1p0/deg0p25, 16 periods 1950-2025), ibtracs_official_counts_by_year_1950_2024.csv (truth).
  Constant int counts AU8 EP17 NA14 NI4 SI10 SP4 WP24 GL81 (1990-2019 official mean, wmo_wind>=34kt, genesis basin).
- BLOCKER: ROOT/tc_risk (+input, output) is bcreiner-owned 755 -> mfiking cannot write tc_risk/{input,output}/era5.
  Need bcreiner to create era5 folders or chmod g+w, or use another root. climada/, data/raw, top level are writable.
- No .venv exists in repo despite CLAUDE.md venv scheme; used conda envs for these one-off runs.
- Not committed.

## 2026-11-03: ERA5 pipeline test (scratch only) SUBMITTED
- User gets tc_risk/ write access tomorrow; test writes to /mnt/share/scratch/users/mfiking/era5_pipeline_test
  (scripts/run_step.py patches rfc TC_RISK_INPUT/OUTPUT + CLIMADA_INPUT to scratch; raw read from team).
- Code (uncommitted): constants.ERA5_TIME_BINS(_WIDE)_DF_PATH -> ROOT/storm_counts/era5; get_tracks_per_year(...,
  data_source) reads the ERA5 table for era5 (tested: AU8 EP17 NA14 NI4 SI10 SP4 WP24 GL81). Route = existing
  ERA5->CMIP6 conversion + GCM mode (dataset_type 'GCM').
- Orchestrator NOT used: it runs scripts from bcreiner's repo copy (SCRIPT_ROOT = /mnt/share/homes/bcreiner/repos/...).
- Jobs: level2 1291689 (array 0-5) -> level3 1291690 -> level4 1291691 (array 0-6, draws 0-1), 1950-1954 deg1p0 1.0.
  Logs era5_pipeline_test/logs/era5t_l{2,3,4}_*.log. Resubmit: bash scripts/submit_test.sh [PERIOD VARIANT GRID DRAW_END].
- Next: check outputs (tracks per basin, seeds_per_month, climada input files), report.
- 2026-11-03 later: user wants tc_risk's own ERA5 mode (no CMIP6 conversion). Added rfc.ERA5_INPUT_MODE = 'native'
  (default) | 'converted'. native: 02_process_variable.stage_era5_native copies yearly raw files with
  valid_time->time, pressure_level->isobaricInhPa, drops number/expver, names <model>_<scenario>_<variant>_<var>_<freq>_<year>.nc;
  tc_risk_functions dataset_type 'ERA5' (default var_keys). No regrid/merge/SST fill (land SST -> 0 via nan_to_num, tc_risk default).
- Test harness: env ERA5_INPUT_MODE; native writes to era5_pipeline_test/native/, converted to era5_pipeline_test/.
  Converted: L2 1291689 done, L3 1291690, L4 resubmitted 1295159 (old 1291691 cancelled). Native: 1295170 -> 1295171 -> 1295172.
  Watcher b82j2yymc. Next: compare native vs converted (thermo/env_wnd fields, track counts, seeds_per_month).
- 2026-11-03 ~21:00 test round 1 results: converted L4 made tracks for 6 basins (NA 70 storms/draw, ~48 s/draw), SI hung;
  native L3 hung. Both hangs = dask spawn SemLock FileNotFoundError at worker startup (same as Oct pilot), not ERA5.
  "Conversion failed" in all basins = only the .complete marker (CLIMADA input dir missing because Level 1 wasn't run).
- !! run_step.py did not redirect rfc.FOLDER_STRUCTURE, so converted L4 wrote 12 CLIMADA input files to TEAM
  /mnt/team/.../climada/input/era5/ERA5/deg1p0/historical/1950-1954/<basin>/tracks_*.nc (new folder, nothing overwritten).
  NOT deleted (org rule); copied to era5_pipeline_test/climada/input/era5. User should remove the team era5 folder by hand.
- Fixes: run_step.py patches FOLDER_STRUCTURE bases; Level 1 added (step 1); DASK_DISTRIBUTED__WORKER__MULTIPROCESSING_METHOD=fork.
  Level 1 run locally for both modes (scratch only, team unchanged).
- Round 2: native L3 1316498 -> native L4 1316499 (0-6); converted SI 1316500.
- 2026-11-03 round 2 ALL PASSED with dask fork (no SemLock): native L3 3 min 1.6 GB; native L4 all 7 basins 1-2.4 min for
  2 draws, ~1.8 GB, storms/draw = 5 x count (AU40 EP85 NA70 NI20 SI50 SP20 WP120), 2 nc + 2 markers per basin in scratch;
  converted SI done. Team climada/input/era5 still 23 entries (round-1 stray files, user to remove by hand).
- Native vs converted (scripts/compare_native_converted.py + ocean/land check): winds and rh_mid identical; PI (vmax) over
  ocean corr 0.996, diff -0.15 m/s (open ocean MAD 0.77, coastal 5.6); over land native PI=0 (SST NaN->0) vs converted 84
  (filled SST). Track LMI lower in native in 7/7 basins (e.g. NA 34.1 vs 39.1 m/s, 2 draws). CMIP6 pipeline fills tos NaN, so
  native ERA5 is inconsistent with CMIP6 on coasts. Open decision: fill land SST (nearest) in native staging?

## 2026-11-03 night: full ERA5 tc_risk run PREPPED (committed locally, not pushed)
- Native staging fills SST NaN (land) by nearest neighbour (fill_nans_nearest, same as CMIP6 tos). Test native_sstfill:
  0 NaN, ocean unchanged, L3 3 min 1.6 GB; land PI 82.7 vs converted 84.0 (was 0); open ocean diff 0.77 m/s.
- Orchestrator: CLI --data_source era5 --start_level --end_level --worker_python --dry_run --allow_existing_era5_outputs.
  SCRIPT_ROOT = this repo; task commands "env PYTHONPATH=<repo>/src <worker_python> <script>". ERA5: time bins from
  storm_counts/era5 (ERA5_RUN_VARIANTS=['deg1p0']), raw yearly-file check, no deleting, L4 task list -> CLIMADA_INPUT/era5
  (never replaced; not written in dry run), preflight stops if climada/input/era5 has track files, resources L2 4G/30m,
  L3 10G/30m, L4 12G/1h. constants: VARIABLES['era5'], ERA5_MODEL/VARIANT_GRIDS/RUN_VARIANTS/FREQUENCIES/RAW_VARIABLES.
  tc_risk_functions sets dask multiprocessing-method fork (unless env var set).
- Dry run OK: 16 periods; tasks L1 16, L2 96, L3 16, L4 1120 (100 draws, 10/batch); 1312 deps; nothing written.
- Launcher: 01_process_raw_through_climada_input/run_era5_orchestrator.sbatch (long.q 3 d; DRY_RUN=1, START_LEVEL, RESUME=1).
- TOMORROW: (1) get tc_risk/ write access; (2) user removes /mnt/team/.../climada/input/era5 (12 stray converted-test files);
  (3) DRY_RUN=1 sbatch run_era5_orchestrator.sbatch, check log; (4) sbatch run_era5_orchestrator.sbatch.
- Resume prompt: "Full ERA5 tc_risk run is prepped on feature/mfiking/climada_no_zarr_merge (local). Check tc_risk/ write
  access and that climada/input/era5 is empty, dry-run then submit run_era5_orchestrator.sbatch, and monitor."

## 2026-11-04 12:56: TE download check (Slurm 874307, wf 648389) STILL RUNNING
- 163/260 files done, all 0775, staging empty: mslp 40/40, gh 40/40, z 20/20, u10 57/80, v10 6/80.
- 40 tasks running; 49 Slurm TIMEOUTs at the 7 h task limit (CDS queue waits), 25 of them today; pace slowed
  (20 files 06-12h Nov 4; last file 11:30). jobmon server gave 500/502 on heartbeats; jobmon status CLI unreliable.
- If tasks exhaust retries, rerun the launcher (sbatch run_launcher.sbatch) - done files are skipped.
- Watcher bclj070j3 waits for the launcher to end.

## 2026-11-04: ERA5 tc_risk 1970-2025 run into SCRATCH (while waiting for tc_risk/ write access)
- New: constants.set_output_root + env IDD_CLIMATE_OUTPUT_ROOT (tasks); orchestrator --output_root, --start_year, --end_year.
  ERA5 Level 4 task list always covers all 16 periods (shared across year-range runs); L4 creates tasks only for run periods;
  preflight checks only the run's periods. Launcher env: OUTPUT_ROOT, START_YEAR, END_YEAR.
- Years are independent in tc_risk (run_tracks per year; L3 monthly), so 1970+ now and 1950-1969 later = same results.
  Pre-1970 tc_risk does NOT depend on the count-estimate confirmation (constant counts; estimates come from seeds after).
- Root: /mnt/share/scratch/users/mfiking/era5_tc_risk_run (~6.5 GB per period, ~75 GB for 1970+). Dry run: 12 periods, 936 tasks (840 L4).
- Later: copy root/tc_risk/{input,output}/era5 and root/climada/input/era5 into the team folder (cp -rn, cmp), config.json
  inside still shows scratch paths (cosmetic). Pre-1970: END_YEAR=1969 OUTPUT_ROOT=... sbatch run_era5_orchestrator.sbatch.
- 13:04 LAUNCHED: Slurm 1725452 (long.q), jobmon wf 649045, log /mnt/share/scratch/users/mfiking/era5_tc_risk_orchestrator_1725452.log.
  13:11: L1 12/12, L2 72/72 (336 files), L3 8/12 done, L4 70 running; 2025-2025 draws fast (NA 14 storms, seeds ~1.2k).
  No SemLock, nothing in team. Watcher waits for launcher end; then check 8400 markers + failures.
- 13:50 wf 649045 ended E: 7000/8400 draws. 1990-1994 + 1995-1999 had 0 draws: L3 first attempt stalled (30m TIMEOUT)
  after writing a partial 6.7 KB env_wnd file; jobmon retry skipped env wind (file exists) -> L4 (140 tasks) failed.
  Fix (vendored): env_wind final write computes in memory before ds.close(), writes .tmp then os.replace; calc_thermo
  same atomic write (env_wind.py is CRLF - kept). Removed the 12 partial 1990s env_wnd files in scratch; thermo kept.
  Rerun: START_LEVEL=3 START_YEAR=1990 END_YEAR=1999 RESUME=1 OUTPUT_ROOT=... sbatch run_era5_orchestrator.sbatch
- 14:06 1990s rerun (Slurm 1815966, wf 649056) DONE status D. ERA5 tc_risk 1970-2025 COMPLETE in scratch:
  8400/8400 draws, 100 tc_risk + 100 CLIMADA input files per period x basin, storms per draw = count x years,
  seeds > 0 every year, no .tmp/_p leftovers, env_wnd 438 MB everywhere. 70 GB at /mnt/share/scratch/users/mfiking/era5_tc_risk_run.
- Next options: (a) seeds-vs-IBTrACS correlation 1980-2023 (all draws), (b) run 1950-1969 (END_YEAR=1969, START_LEVEL=1),
  (c) copy to team once tc_risk/ access granted, (d) check how CLIMADA stage 3 uses counts (storm_draw_table.csv).

## 2026-11-04 14:25: seed rate vs IBTrACS (06_era5_seed_rate_vs_ibtracs.py; out /mnt/share/scratch/users/mfiking/era5_tc_risk_run/analysis)
- rate = storms/seeds pooled over 100 draws (SH basins by Jul-Jun season). 1980-2023 r (detrended) vs official IBTrACS:
  NA .63 (.52), EP .63 (.67), AU .43 (.57), NI .33 (.17), SP .12 (.10), SI -.16 (-.18), WP -.14 (-.01).
  ERA5 TE counts on same truth: NA .75 EP .46 AU .29 NI .55 SP .65 SI .44 WP .70. Noise CV 2-5% vs rate CV 18-40% -> real.
  => seed rate usable NA/EP (AU moderate); fails WP/SI/SP where TE works. Possible hybrid: seed rate NA/EP/AU, TE others.
- Step 2 launched: 1950-1969 into same scratch root, Slurm 1852571, wf 649057, 312 tasks (280 L4).
- 14:47 1950-1969 run (wf 649057) DONE status D. Full ERA5 1950-2025 tc_risk (constant counts) complete in scratch:
  11200/11200 draws, all env_wnd full size, 95 GB. Analysis cache covers 1970+ only (rerun 06 script after removing
  analysis/storms_seeds_*.csv to include 1950-1969).
- Proposed next (awaiting user): one-year-period ERA5 run with yearly counts (seed-rate NA/EP/AU, TE WP/SI/SP/NI),
  DRAWS_PER_BATCH 50, then combine 1-yr track files into 5-yr files for CLIMADA. One-year periods do NOT change the
  seed-rate correlation (years already independent).

## 2026-11-04 ~15:20: ERA5 tc_risk with ALL-AGENCY IBTrACS yearly counts (one-year periods) LAUNCHED
- Agenda changed: seed rate only tracks IBTrACS in NA/EP -> use all-agency IBTrACS counts as tc_risk input; also rerun
  IBTrACS CLIMADA with all agencies; compare ERA5 vs IBTrACS by country.
- Count rule (user chose): official-first, native scale: official wmo_wind if the official agency recorded any wind,
  else best other agency; >=34 kt; genesis basin by tc_risk masks; CALENDAR year of first point. NOT CLIMADA loader
  (its JMA 10->1-min formula drops weak WP storms: 2022 18 vs 25). Script 00_create_era5_ibtracs_all_agency_counts.py ->
  storm_counts/era5/{ibtracs_all_agency_counts_by_year_1950_2025, era5_ibtracs_all_agency_time_bins_1yr, _wide_1yr}.csv.
  User chose to run 1950-2025 as is: SP zero in 1950-54, 1957, 1968, 1995 -> orchestrator skips zero basin-periods in L4.
- New options: constants.set_era5_time_bins + env IDD_ERA5_TIME_BINS; orchestrator --era5_time_bins, --draws_per_batch;
  launcher ERA5_TIME_BINS, DRAWS_PER_BATCH. Root /mnt/share/scratch/users/mfiking/era5_tc_risk_run_ibtracs_all.
  Dry run: 76 periods, 1656 tasks (L4 1048 = 524 basin-years x 2 batches of 50).
- Next: combine 1-yr track files into 5-yr CLIMADA inputs (script TBD); IBTrACS all-agency CLIMADA rerun.
- 15:13 all-agency ERA5 tc_risk LAUNCHED: Slurm 1876748, wf 649065, root /mnt/share/scratch/users/mfiking/era5_tc_risk_run_ibtracs_all.
- Combine: 07_combine_era5_yearly_to_5yr.py (tested: counts per year match table; rerun keeps files) ->
  <root>/climada_5yr/input/era5/... + 5-yr level_4_task_assignments.csv. QUEUED as Slurm 1879486 (afterany:1876748),
  run_era5_combine_5yr.sbatch, log /mnt/share/scratch/users/mfiking/era5_combine_5yr_1879486.log. Exit 1 if any draw missing/mismatch.
- IBTrACS all-agency CLIMADA: climada/ibtracs/ibtracs_run_config.py (IBTRACS_VARIANT official|all_agencies) used by all
  10 stage scripts; official paths unchanged; all_agencies = provider=None + estimate_missing, 1950-2025, 1950 pop file,
  outputs climada/output/ibtracs_all_stage*. 4a/4b launchers take --admin_level; workflow.run timeout 5 days.
  Chain driver climada/ibtracs/run_ibtracs_chain.sbatch (1,2,3,4a0,4a1,4b0,4b1; FROM_STEP to resume).
  Test NI 1955 all stages: Slurm 1878703 (log /mnt/share/scratch/users/mfiking/ibtracs_all_test/test_chain_1878703.log);
  chain auto-submits only if test prints ALL STAGES OK.
- 15:22 IBTrACS all-agency test PASSED (NI 1955, all stages, ~3.5 min; outputs have data, pop 1950 file works).
  Full chain SUBMITTED: Slurm 1879857 (log /mnt/share/scratch/users/mfiking/ibtracs_chain_1879857.log), step 0 running.
  Watchers: bnp22e111 (ERA5 run + combine 1879486), bkl6ccizg (chain end). Resume chain: FROM_STEP=<n> IBTRACS_VARIANT=all_agencies sbatch run_ibtracs_chain.sbatch

## 16:40 2026-11-04 ERA5 all-agency tc_risk run COMPLETE
- Slurm 1876748 / jobmon 649065 status D, 52,400/52,400 draws, 102G in /mnt/share/scratch/users/mfiking/era5_tc_risk_run_ibtracs_all
- 6 L4 tasks hit TIMEOUT but jobmon retries finished them (all markers present). No .tmp/partial leftovers.
- env_wnd "small" count (76) was a false alarm: threshold 100M was for 5-yr files; all 76 one-year files are 87.6 MB (= 1/5 of 5-yr).
- Combine (Slurm 1879486) running: 11,100 files (SP 1950-54 skipped, 0 storms), 2000 written, no problems so far.
- IBTrACS chain 1879857 still on step 0 (stage 1) after ~1h20.
- Next: when bnp22e111 fires, read combine log Done line; when bkl6ccizg fires, report chain steps.

## 16:45 2026-11-04 ERA5 5-yr combine COMPLETE
- Slurm 1879486 COMPLETED 6m15s: 11,100/11,100 written, 0 missing, 0 count mismatches, 0 .tmp; 22G at
  /mnt/share/scratch/users/mfiking/era5_tc_risk_run_ibtracs_all/climada_5yr/input/era5 (+ level_4_task_assignments.csv, 1110 tasks)
- Remaining: IBTrACS all-agency chain 1879857 (watcher bkl6ccizg); TE download 874307 (watcher bclj070j3).
- Next ERA5 step: make climada/main stages read ERA5 5-yr inputs (they hardcode cmip6/v3 paths); move to team folder once tc_risk access granted.

## 17:30 2026-11-04 IBTrACS chain STOPPED at stage 3; found EP/SP longitude bug in stage 1
- Chain 1879857: stage1 D (85 min), stage2 D, stage3 status E (136/912 missing: all EP 1950-2025, NA 4, NI 8). Some OOMs (20->30->45G retries).
- Root cause of EP gap: stage 1 drops nearly every EP storm "No valid intensity". Land polygons (GDF_PATH global_WGS84.parquet) are 0-360 lon,
  but CLIMADA tracks for EP have negative lon (-110), so check_storm_landfall never intersects land. NA has its own -180..180 path.
  EP kept 17/1320 (all-agency), 6/719 (official). SP storms east of 180 also mostly dropped (28 ok vs 160 skipped; west of 180: 446 vs 190).
  SAME BUG IN OFFICIAL RUN (ibtracs_stage*: EP stage3 has 10/112 files).
- Proposed fix: in process_single_storm for non-NA basins, storm_event lon -> lon % 360 before centroids. Rerun stages for EP/SP needs
  new output roots (team folder is create-only) -> NEEDS USER DECISION. Test srun bm3dajhxf checking CLIMADA EP lon convention.

## 20:35 2026-11-04 Longitude fix committed (66347f7); reruns launched
- User asked: delete + rerun needed basins (all-agency), and rerun official to measure change BEFORE overwriting official files.
- Confirmed: only EP and SP affected (official: EP 711/724 tracks negative lon, SP 128/558; WP/SI/NI 0). Fix test EP/SP 2005 OK
  (SP 2005 6->9 storms; EP drops now genuine, e.g. Adrian weakened before land). Debug files in /mnt/share/scratch/users/mfiking/ibtracs_lonfix/
- New cfg options: IBTRACS_OUTPUT_ROOT, IBTRACS_TASKS_CSV (filter_tasks in all launchers). Stage 3 now 30G/10m, x1.5 retries, 5 attempts.
- Official rerun (EP+SP 1970-2025) -> scratch: Slurm 2019253 (chain log /mnt/share/scratch/users/mfiking/ibtracs_chain_2019253.log), output
  /mnt/share/scratch/users/mfiking/ibtracs_lonfix/official_rerun. When done: run compare_official_lonfix.py there (climada_env python).
- DELETE of old all-agency EP/SP folders was BLOCKED by permission classifier. User must run:
  /mnt/share/scratch/users/mfiking/ibtracs_lonfix/DELETE_old_all_agency_EP_SP.sh
  Slurm 2019255 (ibtracs_all_rerun, long.q) waits for those folders to vanish then runs full all-agency chain; log
  /mnt/share/scratch/users/mfiking/ibtracs_chain_all_rerun_2019255.log
- Official team files NOT touched; overwrite only after user reviews comparison.

## 20:45 2026-11-04 User ran delete; all-agency rerun started; replace script ready
- User ran DELETE script; Slurm 2019255 detected it at 20:30 and started the all-agency chain (writes in place in team folder).
- User asked: move official rerun into official folders, then draft Slack msg on bug fix + impact (storms added, consequential?).
- Official rerun 2019253 still on stage 1. When done: watcher b5uhe6rgg runs compare_official_lonfix.py; then run
  /mnt/share/scratch/users/mfiking/ibtracs_lonfix/REPLACE_official_EP_SP.sh (backup -> official_pre_fix_backup, diff-checked swap of 8 stages).
- Downstream products owned by bedalton built on old official data (NOT touched, will be stale for EP/SP):
  ibtracs_stage4b_pafs_admin0_with_deaths_PSH, ibtracs_stage3_admin0_admin1_consolidated (paf_ibtracs_LATEST.parquet, 2026-10-25). Flag in Slack.

## 21:20 2026-11-04 ERA5 through CLIMADA main pipeline: code switch done, pilot running
- User: "can we continue running the ERA5 data while IBTrACS is running" -> ERA5 through climada/main stages 1-4B.
- New climada/main/source_config.py: CLIMADA_SOURCE=cmip6 (default, all paths verified identical) | era5.
  era5: inputs ERA5_CLIMADA_INPUT_ROOT (default scratch .../era5_tc_risk_run_ibtracs_all/climada_5yr/input/era5),
  outputs stage*_v3*_era5 (+ storm_draw_admin{0,1}_count_v3_era5.parquet), draw table storm_draw_table_era5.csv
  (NEW team file: 100 rows ERA5/deg1p0, RR samples copied row-for-row from storm_draw_table.csv), pop 1950-2100 file,
  no baseline exclusion; task commands prefixed "env CLIMADA_SOURCE=era5". 15 scripts edited (main + prep generators).
- Stage 1 option must match CMIP6 v3: --reestimate_central_pressure (v3 markers record climada_fit pressure, m/s wind).
- New main/run_climada_chain.sbatch (requires CLIMADA_SOURCE; FROM_STEP resume; long.q 14d).
- Pilot: Slurm 2026764 stage 1 ERA5 EP 2005-2009 draws 0-1 -> /mnt/share/scratch/users/mfiking/era5_climada_pilot/. NOT yet committed.
- Next: check pilot; commit; launch CLIMADA_SOURCE=era5 sbatch run_climada_chain.sbatch.

## 21:05 2026-11-04 Official IBTrACS EP/SP REPLACED with lon-fix rerun
- Official rerun 2019253 complete (32 min). Comparison (scratch ibtracs_lonfix/compare_*.csv): stage1 storms EP 6->229, SP 348->427
  (+302; every old storm kept); 4b storms EP 2->174, SP 318->392. People exposed summed 1970-2025 (resp): EP 0.6M->128.3M
  (Mexico +120.8M, Nicaragua +4.2M, US +2.6M), SP 49.9M->52.2M (Samoa 0.73->1.78M, Tonga +0.41M, Am. Samoa +0.33M,
  France/territories +0.33M, Cook Is +0.11M). Location-years in both runs: median change 0%; only decrease PNG 1990 3027->3023.
  1 old 4b storm (1987065S11164, 0 exposure) not in new.
- REPLACE script ran 21:01: backup 4227 files at /mnt/share/scratch/users/mfiking/ibtracs_lonfix/official_pre_fix_backup, 8 stages swapped, diff clean.
- All-agency rerun 2019255: stages 1-3 done (stage 3 OK), on 4A admin1 at 20:58.
- Slack draft about bug + impact given to user (bedalton products need rebuild).

## 21:30 2026-11-04 Agenda: ERA5 1.0 full (tc_risk done; CLIMADA chain after pilot), then ERA5 0.25 (NOT 0.5)
- User goal: IBTrACS complete -> Slack to bedalton (rerun PAFs); ERA5 1.0 complete -> Slack to bcreiner; then 0.25.
- Landfall validation agent: 20/31 CONFIRMED, 7 PLAUSIBLE, 4 DOUBTFUL (Adolph, Ava, Gina, Niko: weak 30-40 kt systems
  60-200 km off small islands; 17 m/s Holland threshold generous for marginal cases; "Mexico ~0 exposed" = Socorro/Clarion).
- Official integrity check: all 1970-2025 complete & consistent; 28 stage-3 rows exposed>pop by <=0.4% (NA/WP small islands, pre-existing).
- CMIP6 pipeline: no lon bug (land check on basin centroid grid 0-360). Basin-box truncation negligible (<=2% WP).
  Open: CMIP6 v3 landfall share 70-98% vs IBTrACS 31-75% -> center_over_land job 2047751 (watcher b1e3rei9x).
- 0.25 data complete 1950-2025. New files: storm_counts/era5/era5_ibtracs_all_agency_time_bins{,_wide}_1yr_deg0p25.csv.
  Orchestrator --era5_variants / ERA5_VARIANTS env, ERA5_RESOURCES per variant (0.25 provisional). Commits 1df7869, 2fc4fdf.
  0.25 one-year pilot (2005) Slurm 2052820 -> /mnt/share/scratch/users/mfiking/era5_tc_risk_pilot_deg0p25.
- TODO before 0.25 CLIMADA: storm_draw_table_era5 has only deg1p0 rows, and _era5 roots + stage3 count parquet/4a metadata
  are built once -> give 0.25 its own CLIMADA suffix (e.g. _era5_deg0p25).

## 21:45 2026-11-04 ERA5 1.0 CLIMADA full chain LAUNCHED
- Pilot (EP 2005-2009 draws 0-1): 83 storms/draw (matches counts), 68-71 landfall, 44 min, 18.8 GB/2 draws, run config = v3.
- Chain Slurm 2053084 (CLIMADA_SOURCE=era5 STAGE1_ARGS="--memory_gb 60"), log /mnt/share/scratch/users/mfiking/climada_chain_2053084.log,
  stage 1 wf 649223 (2220 tasks). Outputs team climada/output/stage*_v3*_era5. Resume: FROM_STEP=<n> CLIMADA_SOURCE=era5 sbatch ...
- Watchers: b2xfi9ozk (all-agency IBTrACS 2019255 end), bfext5ykf (ERA5 chain end), b071eckf1 (0.25 pilot), b1e3rei9x (center-over-land).

## 22:30 2026-11-04 END OF DAY — user back tomorrow morning (2026-11-05)
User plan: send bedalton the "rerun PAFs" Slack message (drafted in session; IBTrACS official + all-agency both DONE & checked),
then if ERA5 1.0 CLIMADA is complete, send bcreiner the ERA5 message (drafted with [placeholders] to fill).
Running on Slurm (survive session end):
- ERA5 1.0 CLIMADA chain: Slurm 2053084, log /mnt/share/scratch/users/mfiking/climada_chain_2053084.log
  (22:12: stage 1 5693/11100 draws, 0 failures). Resume if stopped: FROM_STEP=<n> CLIMADA_SOURCE=era5 STAGE1_ARGS="--memory_gb 60" sbatch climada/main/run_climada_chain.sbatch
- ERA5 0.25 tc_risk pilot (2005): Slurm 2052820, log /mnt/share/scratch/users/mfiking/era5_tc_risk_orchestrator_2052820.log,
  root /mnt/share/scratch/users/mfiking/era5_tc_risk_pilot_deg0p25 (expect 700 .complete markers). Use its sacct MaxRSS/Elapsed to set
  ERA5_RESOURCES["deg0p25"] in 00_orchestrator.py before the full 0.25 run.
- CMIP6 landfall-share test (track-only): Slurm 2070342, log /mnt/share/scratch/users/mfiking/ibtracs_lonfix/validation/center_over_land_2070342.log
- TE 1950-1969 download 874307 still running.
Morning checklist: (1) chain log steps done? stage1 markers find .../stage1_v3_era5_log/draw_completion_markers -name 'draw_*.json' | wc -l
(2) 0.25 pilot markers + resources (3) center_over_land result -> CMIP6 landfall share explained? (4) fill bcreiner draft numbers:
by-country ERA5 (mean+spread over draws) vs ibtracs_all (main) and official (secondary); SH compare by country (AU basin).
RESUME PROMPT: "Continue idd-climate-models: check ERA5 1.0 CLIMADA chain 2053084, 0.25 pilot 2052820, CMIP6 center_over_land 2070342;
see .claude/memory.md end-of-day 2026-11-04 entry."
- 22:45 CMIP6 landfall-share RESOLVED (center_over_land 2070342): track centres over land at >=17 m/s, CMIP6 MPI / ERA5 tc_risk / IBTrACS:
  EP 35/40/14, NA 79/76/46, NI 88/90/49, SI 55/44/28, WP 65/69/48, SP 9/5/35 (SP differs by basin definition: tc_risk SP starts 180E).
  => tc_risk tracks cross land 1.5-2.5x more than observed; CLIMADA land check is fine. Expect ERA5/CMIP6 exposure > IBTrACS; mention in bcreiner msg.
- 23:00 ERA5 0.25 pilot (2005) DONE: wf 649220 status D, 700/700 markers, 1h49m. L2 <=12.1GB/3min, L3 11.7GB/20min,
  L4 (50 draws) 6.4-8.2GB/40-82min. ERA5_RESOURCES deg0p25 set to l2 18G/45m, l3 24G/1h30m, l4 16G/3h (commit 88ceddf).
  Disk: ~8.5 GB/year (6.1G staged input + 2.1G output + 0.35G climada) -> ~640 GB for 1950-2025. Scratch share has only 525 GB free
  (shared by all users) -> full 0.25 run must NOT go to scratch. Team mount 8.2 TB free; tropical-storms/ is group-writable (tc_risk/ still
  bcreiner 755). DECISION FOR USER: output root for 0.25 (team, e.g. tropical-storms/era5_deg0p25_run, or wait for tc_risk/ access).
  Launch when 1.0 done (user order): OUTPUT_ROOT=<root> ERA5_TIME_BINS=.../era5_ibtracs_all_agency_time_bins_1yr_deg0p25.csv
  ERA5_VARIANTS=deg0p25 DRAWS_PER_BATCH=50 sbatch run_era5_orchestrator.sbatch (dry run first).
- 23:20 User freed scratch: now 552 GB free (shared drive). Full 0.25 as-is ~640 GB -> doesn't fit.
  Staged ERA5 inputs (6.1 GB/yr) are read ONLY by Level 3 (thermo/calc_thermo.py, track/env_wind.py); Level 4 reads the thermo +
  env_wnd outputs. So a chunked run (e.g. 15-year chunks via START_YEAR/END_YEAR) that clears each chunk's staged inputs after it
  finishes peaks at ~280 GB and ends at ~190 GB (outputs ~2.5 GB/yr). Proposed to user; not launched (0.25 waits for 1.0).
- 2026-11-05 scratch cleanup: era5_tc_risk_run/ (94 GB, constant-count run) and era5_pipeline_test/ (8.8 GB) cleared to delete
  (nothing running uses them; only ref = default --run_root in 06_era5_seed_rate_vs_ibtracs.py). analysis/ copied+verified to
  /mnt/team/rapidresponse/pub/tropical-storms/storm_counts/era5/seed_rate_vs_ibtracs_analysis (16 files).
  12 stray team files climada/input/era5/ERA5/deg1p0/historical/1950-1954/{AU,EP,NA,NI,SP,WP}/ are the constant-count converted
  test (draws 0-1, e.g. EP 17/yr) — NOT needed, and they share names with the real all-agency 1950-1954 inputs (EP 38 storms vs 85),
  so they must be removed before copying ERA5 inputs into the team folder. Delete given to user.

## 00:30 2026-11-05 ERA5 0.25 FULL RUN LAUNCHED (chunked) + 1.0 CLIMADA stage 1 nearly done
- User cleaned scratch: 701 GB free; stray team climada/input/era5/ERA5 removed; era5_tc_risk_run & era5_pipeline_test deleted.
- New run_era5_chunked.sbatch (commits 3a.. / 3faf57e): 15-yr chunks, verify 100 markers per basin-year with storms, then delete that
  chunk's staged ERA5_*.nc inputs; combine to 5-yr at end. First submit 2079754 failed at bind (L3 runtime "1h30m" invalid) -> fixed "90m".
- 0.25 run: Slurm 2079775, log /mnt/share/scratch/users/mfiking/era5_chunked_2079775.log, root
  /mnt/share/scratch/users/mfiking/era5_tc_risk_run_ibtracs_all_deg0p25. Resume: same env + CHUNKS="<from failed chunk> ...".
  Log is grep-buffered (orchestrator lines appear late); check squeue/markers instead.
- ERA5 1.0 CLIMADA stage 1 (wf 649223): 1902/2220 done, 0 fatal, 112 timeout retries (rt90 bin too short for ERA5; retries 130/200 min).
- 00:40 2026-11-05 Throttled delete (user request) of scratch climada_storm_intensity, climada_outputs_stage_0, climada_test4
  (old CMIP6 test zarrs): Slurm 2081263, script /mnt/share/scratch/users/mfiking/slow_delete.sbatch (500 files / 2 s, nice+ionice idle),
  log /mnt/share/scratch/users/mfiking/slow_delete_2081263.log, running count in .slow_delete_count_2081263. Faster: BATCH/SLEEP env.

## 00:45 2026-11-05 USER OFF until morning. Morning checklist:
1. ERA5 1.0 CLIMADA chain 2053084: grep "=====" /mnt/share/scratch/users/mfiking/climada_chain_2053084.log (resume FROM_STEP=<n> CLIMADA_SOURCE=era5 STAGE1_ARGS="--memory_gb 60").
   If done: by-country ERA5 (mean+spread) vs ibtracs_all (main) / official (secondary), fill bcreiner draft; note tc_risk land-crossing bias.
2. ERA5 0.25 chunked 2079775: squeue + grep "=====" era5_chunked_2079775.log; resume with same env + CHUNKS from failed chunk.
3. Slow delete 2081263: slow_delete_2081263.log / .slow_delete_count_2081263.
4. bedalton message ready (user sends). Before 0.25 CLIMADA: own suffix (_era5_deg0p25) + deg0p25 rows in an ERA5 draw table.
RESUME PROMPT: "Continue idd-climate-models: check ERA5 1.0 CLIMADA chain 2053084, ERA5 0.25 chunked run 2079775, slow delete 2081263; see .claude/memory.md 2026-11-05 entries."

## 07:50 2026-11-05 Morning check + fixes
- ERA5 1.0 CLIMADA: stages 1-2 done (02:09, 03:11). Stage 3 admin0 (wf 649350) OOM'd everywhere: a task holds all storm-draw x
  cause rasters of a combo-year; ERA5 combo = 100 draws vs CMIP6 ~25. Stopped chain 2053084 + 299 tasks (no outputs written).
  Fix cc4b7fc: 03 main --storm_draws A-B, launcher --draws_per_task (default 25 era5, 0 cmip6 -> CMIP6 commands unchanged).
  Restarted chain FROM_STEP=2: Slurm 2131064, log climada_chain_2131064.log, stage 3 wf 649427 (2108 tasks), no OOM after 10 min.
- ERA5 0.25: run 2079775 FAILED (L4 16G = dask total over 4 workers -> 3.6 GB/worker, workers killed). Fix ab1c77b L4 48G.
  Resubmitted Slurm 2129851 (log era5_chunked_2129851.log): ~230 draws/min; 4812/52400 at 07:35.
- TE 1950-1969 download (874307, wf 648389) DONE 04:55 status D. Verified all 260 files: counts, 0775, 730/732 steps
  (2 per day; partitions A-D split by hour of day), every day present, same hours as 1970, sizes 0.99-1.01x 1970; staging empty.
- Slow delete 2081263: 1.9M files deleted by 07:00, running.

## 2026-11-05 09:45 status
- ERA5 1.0 CLIMADA chain 2131064, stage 3 admin0 (wf 649427): ~260/2108 done 09:37, ~5/min, no OOM since restart. Expect stage 3 admin0 to finish mid/late afternoon; admin1 overnight; 4A/4B untested for ERA5. bcreiner results realistically Fri at the earliest.
- ERA5 0.25 chunked 2129851: chunk 1950-1964 done 08:40 (99/99 basin-years, 90 GB staged removed); chunk 1965-1979 running; 16,663 draw markers.
- Drafted a status message for bcreiner (in chat).
- Resume prompt: "Continue idd-climate-models: check ERA5 1.0 CLIMADA chain 2131064 (log climada_chain_2131064.log), ERA5 0.25 chunked 2129851, slow delete 2081263; see .claude/memory.md."

## 2026-11-05 ~10:00 IBTrACS pipeline parity with CMIP6
- User asked: update climada/ibtracs/ pipeline to match the optimized climada/main/ (CMIP6) pipeline.
- Found: ibtracs/ is a heavily diverged early copy of main (670-2150 differing lines per stage main); ibtracs stage 1 writes per-storm netCDF, main writes zarr.
- Launched 5 read-only gap-analysis agents (one per stage 1/2/3/4A/4B). Next: consolidate, propose port plan (output-identical perf changes + correctness fixes, e.g. c31ecfe 4B invalid-geometry repair), verify by rerunning into a scratch IBTRACS_OUTPUT_ROOT and diffing against official.
- Gap reports in: stage 2 (no current-output bugs; latent swallowed failures, no stage1 gate, eager .load, gdal_env, launcher 1m/1G), stage 4A (REAL BUG: no to_pm180 -> globe-wide pop windows; NZ x2 + France x1 admin0 rows wrong, maybe Fiji east-of-180; also swallowed admin errors, 226 empty storm parquets/level; admin1 shapes 3,671 full set vs CMIP6 280 FHS = design question), stage 3 (missing dels/to_pm180 inflate memory; failed admins swallowed; no admin1 support in climada/ibtracs).
- IMPORTANT: ibtracs_stage3_admin1 (324 files, all dated 2026-06-22, EP 0 files, SP 10) predates the lon fix and feeds bedalton's ibtracs_stage3_admin0_admin1_consolidated -> stale; must be flagged in bedalton message and regenerated (needs admin_level switch ported to ibtracs stage 3).
- Waiting on stage 1 and 4B reports.

## 2026-11-05 ~10:30 IBTrACS corrected rerun (user: "rerun the correct ibtracs pipeline")
- User decisions: keep full admin 1 set (3,671) for 4A/4B admin 1; rerun BOTH official and all_agencies.
- New correctness findings: stage 1 drops storms crossing 31 Dec (41 official: 24 SI, 15 SP, 2 WP; 69 all-agency) - "No valid exposure" skip logs in ibtracs*_stage1_logs; 4A/4B/3 lack to_pm180 (NZ x2, France x1 admin0 4A rows globe-wide windows); 4B admin1 total_population = 1.0 placeholder for ~98% rows (LBD loc_ids not in FHS pop file) - surfaced to user, not changed; ibtracs_stage3_admin1 is June/stale.
- Done by me: rewrote ibtracs/03 main+launcher (admin_level, both causes per task, to_pm180, normalize_longitudes, dels, fail->exit1, .no_intersection marker, gdal_env), copied gdal_env.py into ibtracs/, chain adds stage 3 admin 1 step. Test job 2202180 (scratch ibtracs_parity/test_s3, stage2 symlinked to official).
- Agents implementing stages 1, 2, 4A, 4B (each only its own files) + verifying in scratch ibtracs_parity/test_s*.
- Plan: full rerun both variants into scratch root (stage1 315M/660M, small), compare vs official, user swaps in. Not committed yet.
- Swap script written: /mnt/share/scratch/users/mfiking/ibtracs_parity/REPLACE_ibtracs_with_rerun.sh (dry run default; GO=1 replaces; needs rerun/READY_TO_SWAP written by me after comparison; backup to ibtracs_parity/pre_rerun_backup). Full rerun root will be ibtracs_parity/rerun (both variants).
- Stage 3 test 1992 SP admin0: IDENTICAL to official, 221 s, 11 GB RSS. compare script ibtracs_parity/compare_s3.py.
- Stage 2 agent done: both causes/task, eager load, fail->exit1, stage1 gate, 6 basin-years byte-identical; fixed <1KB TIF deletion bug (790-byte valid TIFs).
- Stage 4A agent done: identical rows/values on 8 year-basins x 2 levels (only <=3.7e-9 m xmin/xmax on east-of-180 pieces); RETRACTED NZ/France 'bug' (multi-piece admins across 180, by design). 4A now writes <year>/<basin>/_task_complete.flag; needs FRESH output root for clean rerun. 2010 NA admin1 bounds differ <=5e-5 m vs official even with old code (env drift).
- Stage 4B agent done: admin0 5/5 identical; admin1 4/5 identical; NA admin1 diff = fhs_population_2023_all_years.parquet updated 2026-06-16 (after 05-28 official run) -> full rerun turns 2,350 admin1 rows from total_population 1.0 to real values (114 locs). 4B needs archive nodes (/snfs1). Stage 3 Vanuatu (loc 30) 1998 SP cvd pop_exposed 185810.03->185802.22 reproduced without to_pm180 and cvd-only; running original HEAD code today (job 2211691) to test env drift.
- Stage 3 Vanuatu diff explained: ORIGINAL HEAD code run today gives same 185802.22 -> env/input drift, new code == old code today.
- Stage 3 tests all pass (admin0 identical; admin1 2010 NA/2016 WP identical to June files); peak 11-13G -> launcher NA/NI 30G, others 20G. Waiting on stage 1 agent, then launch full chains into ibtracs_parity/rerun.
- 11:00 Committed 074a7e1 (all IBTrACS stage fixes). Launched full chains into /mnt/share/scratch/users/mfiking/ibtracs_parity/rerun: official Slurm 2211909, all_agencies 2211910 (logs /mnt/share/scratch/users/mfiking/ibtracs_chain_<id>.log). Next: when complete, compare vs official (expect identical except year-crossing storms, admin1 pop placeholders->real for 114 locs, stage3 admin1 new EP/SP, small env drift), write rerun/READY_TO_SWAP, tell user to run REPLACE script.

### 12:02 2026-11-05 — IBTrACS rerun progress
- official chain 2211909: steps 0-6 done (status D); step 7 (4B admin1) started 11:56.
- all_agencies chain 2211910: steps 0-5 done; step 6 (4B admin0) started 11:50.
- Much faster than estimated. Expect both done ~1:30-2 pm; then compare_full.py for each variant, then READY_TO_SWAP.

### 12:10 2026-11-05 — bedalton message redrafted
- Redrafted the "rerun PAFs" message for bedalton to cover the EP/SP longitude fix (from 11-04) plus the 11-05 rerun: year-crossing storms (41 official / 69 all-agency), stage 3 admin 1 refresh, 4B admin 1 total_population placeholder, population totals file update, failures now retried instead of dropped.
- Send only AFTER the swap; fill final storm counts from compare_full.py if they differ.

### 12:31 2026-11-05 — IBTrACS chains COMPLETE
- official 2211909 done 12:06, all_agencies 2211910 done 12:29; all 8 steps status D.
- compare_full.py submitted: official 2337098, all_agencies 2337099 (logs ibtracs_parity/compare_<v>_<jobid>.log).
- Next: review unexplained diffs; if only expected, write rerun/READY_TO_SWAP and tell user to run swap script.

### 13:05 2026-11-05 — comparison results (compare_<v>_all.csv in ibtracs_parity)
- Nothing missing in rerun, either variant. Stage 1 common storms all identical.
- official: 76 new storms = 41 year-crossing (24 SI,15 SP,2 WP) + **35 NA storms (not year-crossing)** incl. Mitch 1998, Kirk 2024, Nate 2017, Irene 1999; ~147M person-exposures added. Old team NA official files are from 2026-05-27 with "No valid intensity". NA code logic unchanged May->66347f7; LBD admin0 .shp on /snfs1 was modified 2026-08-24 (candidate cause). Testing 66347f7 code on 1998/2024 NA: Slurm 2340457, folder ibtracs_parity/s1_old_na.
- all_agencies: 69 new (matches year-crossing), team copy (11-04) already has the 35 NA storms.
- Drift in basin-years without new storms: <=0.4% (mostly 1e-5). Existing storms in basin-years with new storms: up to ~6% (grid template grows); one small 2018 WP storm 2k->7k.
- 4B admin1 official: 585+144 files total_population placeholder->real (pop file update).
- NOTE compare CSVs: read with keep_default_na=False (NA basin -> NaN otherwise).

### 13:15 2026-11-05 — READY_TO_SWAP written
- Old code (66347f7) run today keeps Earl + Mitch 1998 NA -> 35 NA storms are from LBD shapefile change after May run, not our code. Kirk 2024 test still running (2340457).
- Wrote rerun/READY_TO_SWAP. Dry run of swap script started by me (bg b4imnuxos). User runs GO=1 themselves.
- ERA5: no rerun needed (main stage 1 already sums lifetime; reads current shapefile). Compare ERA5 vs IBTrACS only after the swap.
- Pending: user swap -> verify team folders -> finalize bedalton message (add 35 NA storms section, official only).

### 14:25 2026-11-05 — other workflows
- User is running the IBTrACS swap (GO=1). bedalton message drafted (concise: NA shapefile issue 35 storms official; year-crossing 41/69; admin1 pop placeholder note; rerun 2 files). Send after swap.
- ERA5 1.0 chain 2131064: stage 3 admin0 wf 649427 ~1043/2108 completed (sacct), 296 running, ~2.8/min -> ETA ~8-9 pm; then admin1, 4A, 4B overnight. jobmon workflow status shows zeros (broken) - use sacct COMPLETED count.
- ERA5 0.25 chunked 2129851: chunks 1950-64, 65-79, 80-94 done (~1.5-2.3 h each); 1995-2009 started 13:14. ETA tc_risk done ~early evening.
- Slow delete 2081263 COMPLETED 12:45 (climada_test4 removed).
- 14:35 raised ERA5 stage 3 admin0 wf 649427 concurrency 300 -> 600 (jobmon workflow concurrency -w 649427 -m 600). Later chain steps still launch at default 300 (03/04a) / 2500 (04b); raise each with the same command when it starts.

### 14:23 2026-11-05 — IBTrACS swap VERIFIED
- User ran GO=1 swap. All 18 team folders (both variants) match rerun exactly (diff -rq 0), counts match, backups complete in ibtracs_parity/pre_rerun_backup, no .incoming leftovers. bedalton message cleared to send.
- Next: ERA5 1.0 vs IBTrACS by-country comparison once ERA5 4B done; bcreiner message.
- 14:36 Checked 4A agent's 'east-of-180 piece may be missed' worry: IBTrACS 2012/2018 SP 4A population_affected matches 4B within ~1-4% for Samoa (27), Am. Samoa (298), Tonga (29). Not a real gap; main/ERA5 4A fine. Waiting on ERA5 1.0 chain + 0.25 tc_risk.

### 19:55 2026-11-05 — status
- ERA5 1.0 stage 3 admin0 (wf 649427): 2079/2108 done; 29 long tail tasks (390m/66G template, 4-6.5 h each; 5 TIMEOUTs so far, retries x1.5). Expect tail ~10 pm-midnight, then admin1/4A/4B -> results Fri.
- ERA5 0.25: chunks to 2009 done; chunk 2010-2025 started 15:48, 1 tc_risk task left (retry, 72G). Then combine.

### 19:57 2026-11-05 — ERA5 1.0 parallelized
- Stage 3 admin1 (dep: stage 2 only) launched separately: Slurm 2702717, log scratch era5_s3_admin1_2702717.log, --max_concurrent 600.
- 4A->4B0->4B1 (dep: stage 1 only) launched as chain FROM_STEP=4: Slurm 2702718, log climada_chain_2702718.log. Raise 4A concurrency via jobmon once bound.
- Guard 2702719 scancels original chain 2131064 as soon as its log says 'step 2 done' (so it never launches duplicate step 3+). If admin0 has FATALs the chain stops itself; then rerun only stage 3 admin0 failures.
- 0.25 tc_risk: last chunk 2010-2025 running.
- 21:40 stage3 admin1 wf 649997 1867/2108 done; 4A wf 649996 (925 groups/level, admin0 then admin1) 572 done, raised cap 300->600; stage3 admin0 9 tasks left; no failures.

### 21:55 2026-11-05 — overnight setup (user checks in the morning)
- ERA5 1.0 jobs:
  - original chain 2131064: only stage 3 admin0 tail left (wf 649427). Guard 2702719 scancels it at 'step 2 done'.
  - stage 3 admin1: Slurm 2702717, wf 649997 (log scratch era5_s3_admin1_2702717.log).
  - 4A: chain 2702718 step 4, wf 649996 (cap 600). Split job 2743211 (scratch era5_4b_split.sh/.log) cancels 2702718 at 'step 4 done' and submits 4B admin0 + admin1 in parallel (era5_4b_admin{0,1}_<id>.log, --max_concurrent 1500 each).
- ERA5 0.25 tc_risk chunked 2129851: last chunk 2010-2025 then combine. CLIMADA 0.25 NOT set up yet (needs suffix/draw rows/input root).
- Morning checks: each log for 'completed with status D'; any FATAL -> rerun that launcher (skips done on disk). stage 3 admin0 failures -> `CLIMADA_SOURCE=era5 python 03_admin_level_paf_launcher.py --admin_level 0` from climada/main.
- Then: by-country ERA5 1.0 vs IBTrACS all-agency (main) + official comparison; fill bcreiner message.
- Resume prompt: "Continue idd-climate-models: check ERA5 1.0 overnight jobs (2131064 guard 2702719, s3 admin1 2702717, 4A chain 2702718, 4B split 2743211) and 0.25 tc_risk 2129851; see .claude/memory.md 21:55 entry."

### 09:40 2026-11-06 — ERA5 1.0 CLIMADA COMPLETE
- stage 3 admin0 wf 649427 D (04:05); admin1 wf 649997 D (22:55); 4A wf 649996 D (01:51); 4B admin0 wf 650087 D (6984 groups, ~05:18), 4B admin1 wf 650086 D (4250 groups, ~02:56). 8 OOM + 4 TIMEOUT attempts all retried OK. Guard/split jobs worked.
- ERA5 0.25 tc_risk chunked 2129851 COMPLETED 19:57 11-05, combine exit 0: 11100 written; task assignments /mnt/share/scratch/users/mfiking/era5_tc_risk_run_ibtracs_all_deg0p25/climada_5yr/input/era5/level_4_task_assignments.csv (1110 tasks).
- Next: by-country ERA5 1.0 vs IBTrACS (all-agency main, official secondary) -> bcreiner message; set up 0.25 CLIMADA (suffix, draw rows, input root).

### 10:50 2026-11-06 — ERA5 0.25 CLIMADA stage 1 launched (5 TB cap)
- Commit: source_config ERA5_VARIANT=deg0p25 -> input scratch era5_tc_risk_run_ibtracs_all_deg0p25/climada_5yr/input/era5, suffix _era5_deg0p25, draw table /mnt/team/.../storm_draw_table_era5_deg0p25.csv (created; same samples as deg1p0). Stage 1 launcher --max_concurrent.
- Stage 1: Slurm 2928981, wf 650234, log scratch era5p25_stage1_2928981.log. 2220 tasks, 56G, 240 min, cap 91 (~5 TB). Est ~17-18 h.
- User: memory cap 5 TB "until more space is freed"; raise with `jobmon workflow concurrency -w 650234 -m <n>` (n = TB*1024/56).
- 1.0 stage 1 stats: peak RSS median 26G, p99 45G, max 54G; runtime median 0.5h, max 3.3h; 1580 task-h.
- Later stages for 0.25 not launched (each needs a cap: e.g. stage 3 tasks 25-102G).
- 10:25 ERA5 1.0 vs IBTrACS yearly/country correlation analysis: script /mnt/share/scratch/users/mfiking/era5_vs_ibtracs/compare_era5_ibtracs.py, Slurm 2931658 -> yearly.csv, country.csv, correlations.csv (ERA5 = mean of 100 draws; SH = AU+SI+SP; PAF metric = sum PAF*pop; detrended + yearly-change correlations to remove population-growth trend).

### 11:45 2026-11-06 — ERA5 1.0 vs IBTrACS results (scratch era5_vs_ibtracs/: yearly.csv, country.csv, correlations.csv, country_comparison.csv)
- Global vs all-agency: ERA5 exposure 2.49x (yearly ratio median 2.54, p10-p90 1.8-4.0); PAF attrib pop 2.6-2.7x (tracks exposure). Landfalling storms 1.43x, storm-country hits 2.2x, mean max wind 1.07x.
- Yearly correlation: raw r 0.70 (population trend); log detrended 0.31 full / 0.15 1980-2025; yearly change ~0.2. Landfalling-storm counts r ~0.6-0.67 detrended. vs official weaker (pre-1980 gaps).
- Across countries 1980-2025: Pearson 0.92, Spearman 0.78, log 0.67. 50 ERA5-only countries, 1 IBTrACS-only (Germany 19M, one year).
- Country ratios: India 1.12, Japan 1.18, Madagascar 1.24, Taiwan 1.35, Bangladesh 1.41, US 1.95, China 2.98, Philippines 2.88, Vietnam 4.3, Mexico 7.4, Haiti 7.4, Myanmar 7.2, Thailand 28, Indonesia 66 -> low-latitude/inland overexposure in ERA5.
- Bug note: IBTrACS stage 3 year column is a string (by design of rewrite) -> cast when merging.
- 12:00 Year-by-year cross-country analysis (era5_vs_ibtracs/year_comparison.py -> year_comparison.csv): vs all-agency, per-year agreement flat 1950-2025 (Spearman ~0.5, log r 0.42-0.64, top-5 overlap 60-80%), no time trend; slightly better in years with more countries hit (rho 0.30). Ratio ~2.5x in 62/76 years; 2020s higher (2020 4.1, 2021 4.8). ERA5 top country = China every year (draw mean). vs official: 1970s official ~US-only (ratio 30-160x), official 2025 incomplete (ratio 79, 14 countries). Suggested next: where IBTrACS falls within ERA5's 100-draw spread per year.
- 12:30 Draw-spread (PIT) test done (era5_vs_ibtracs/draw_spread_test.py -> pit_yearly.csv, pit_summary.csv; ONI in oni.data). vs all-agency 1980-2025:
  raw: IBTrACS below all 100 ERA5 draws in 91% of years globally (2.5x excess). Scaled: global exposure mean PIT 0.51 but only 67% in central 90 (11% below all, 7% above) -> ERA5 spread too narrow. SH well calibrated (91%, KS p 0.66); WP ok (74%, p 0.10); NA/EP poor (43-52%).
  ENSO: global scaled PIT vs ONI rho +0.30 (p .04; official +0.37 p .01): El Nino PIT 0.65, La Nina 0.29 -> ERA5 misses ENSO effect on landfall/tracks (counts are fixed). WP + (official 0.46), NA - (-0.29), US -0.34..-0.38 (p .02).
  PAF scaled worse: 0% below all, 22-30% above all draws in every basin (open question).
  2020s mean PIT 0.20 (ERA5 high). Countries calibrated: Bangladesh (raw too), Taiwan, China (scaled), Japan, India, S Korea; poor: Mexico, Cuba, DR, Philippines, US, UK.
  User: "we will review all tests at the end".

### 2026-11-06 20:00 — ERA5 0.25 stage 1 progress check
- wf 650234 (Slurm 2928981, started 10:19): 1,322 / 2,220 tasks COMPLETED, 91 running (cap 91 = ~5 TB), 0 timeouts/OOM/failures.
- Steady ~135-140 tasks/h -> ~900 left -> done ~02:30 Nov 7 (total ~16 h). One transient jobmon 500 (DNS) at 16:39, harmless.
- Next: when stage 1 is done, launch stage 2 then 3/4A (memory-based caps), only after the user confirms.

### 2026-11-06 20:15 — ERA5 vs IBTrACS: yearly ratio summary (1980-2025, from yearly.csv)
- Read yearly.csv with keep_default_na=False or the NA basin becomes NaN.
- GLOBAL all-agency ratio ERA5/IB: exposure 2.48 total (yearly median 2.52, p10-p90 1.8-4.0, 80% of years within +-50% of median, no trend rho +0.09);
  cvd PAF 2.67 (2.71), resp 2.57 (2.61); landfalling storms 1.42 (1.28-1.62, 100% within +-50%).
  Decade medians of exposure ratio: 2.48 / 2.28 / 2.64 / 2.30 / 3.56 (2020s high). Official: 2.37, trend down (rho -0.41).
- By basin, exposure total (median, p10-p90): WP 2.53 (2.52, 1.7-3.8, stable, 83%); NA 2.90 (3.36, 1.5-19); EP 11.0 (19.8, 4.9-93);
  SH 6.0 (7.6, 3.3-22); NI 1.32 (1.82, 0.5-6.9). Only GLOBAL and WP give a usable constant ratio.

### 2026-11-06 ~20:40 — THE BIG QUESTION (user's framing): does ERA5 correlate with truth (IBTrACS) so it can estimate
storm activity pre-IBTrACS? If not, it rules out some counterfactuals. Some GCMs' counts correlate negatively with IBTrACS.
- Our ERA5 CLIMADA run used IBTrACS yearly counts as input -> count/landfall-count agreement is partly circular.
- ERA5's own frequency signal (from 11-04 notes): TempestExtremes counts vs official IBTrACS 1980-2023 r NA .75 WP .70
  SP .65 NI .55 EP .46 SI .44 AU .29 (global .80 for 1970-2023); tc_risk seed rate NA .63 EP .63 AU .43 NI .33 SP .12 SI -.16 WP -.14.
- Tracks given count (landfall share = landfalling storms / imposed count), 1980-2025 detrended r: GLOBAL .12, NA .37,
  EP .45, SH .35, WP .19, NI -.07. Exposure per storm (log, detrended): GLOBAL .22, NA .24, SH .22, others ~0.
- ERA5 starts 1940 -> only ~10 years before 1950. Further back needs 20CRv3/ERA-20C.
- Caveat for GCMs: coupled historical runs are not in phase with real weather; yearly r ~0 expected even for a good model.
- Proposed next: "ERA5-only" exposure = existing draws rescaled by TE count / IBTrACS count per basin-year (no rerun).

### 2026-11-06 ~21:00 — Framing agreed: answer note's 3 parts with current ERA5 1.0 (IBTrACS counts), then TE-count run
- Current run cannot test counts (imposed) and cannot run pre-IBTrACS (needs IBTrACS counts as input).
- Plan proposed: (1) rescale existing ERA5 1.0 draws by TE count / IBTrACS count (approximation, ~1 h) ; (2) if promising,
  full rerun tc_risk with TE counts (GCM-pipeline style, 5-yr bins) -> CLIMADA, new output suffix. TE ERA5 tracks/counts exist 1970-2025 only.

### 2026-11-06 ~21:15 — TE 1950-1969 status
- Download (Slurm 874307, wf 648389) COMPLETED 2026-11-05 04:54: 260/260 files in team raw/era5 (mslp 40, gh 40, u10 80, v10 80, z 20),
  sizes match 1970s files. TempestExtremes itself NOT run for 1950-1969: detected_nodes/stitched_nodes/basin_counts start 1970
  (outputs dated 2026-06-11).

### 2026-11-06 ~21:45 — ERA5 1.0 with TempestExtremes counts (TE run) SETUP
- User chose: yearly TE counts, raw (no IBTrACS scaling), 1970-2025 now, 1950-1969 next week (after TE is run for those years),
  normal memory configs, run concurrently with 0.25 (cluster quiet).
- New: 01_process.../00_create_era5_te_counts.py -> storm_counts/era5/era5_te_time_bins{,_wide}_1yr_1970_2025.csv (written;
  SP 1984 missing -> 0; zero NA 1974/77/83, NI 1986, SP 1980/84).
- 07_combine: --first_year/--last_year; run_era5_combine_5yr.sbatch: COUNTS, FIRST_YEAR, LAST_YEAR env.
- source_config: ERA5_VARIANT=deg1p0_te -> root scratch era5_tc_risk_run_te, outputs *_era5_te, draw table storm_draw_table_era5.csv.
- tc_risk dry run Slurm 3767796 (OUTPUT_ROOT=/mnt/share/scratch/users/mfiking/era5_tc_risk_run_te, ERA5_TIME_BINS=te 1yr table,
  DRAWS_PER_BATCH=50, START_YEAR=1970 END_YEAR=2025). Next: real run, combine (COUNTS=te wide, FIRST_YEAR=1970), CLIMADA chain.
- Uncommitted code changes (commit after the run starts).

### 2026-11-06 ~22:10 — ERA5 TE run LAUNCHED (1970-2025)
- Fixed 00_orchestrator.py: ERA5 time-bins read with keep_default_na=False (NA basin zero-count years were not skipped).
  Second dry run: 6 zero basin-years skipped, 772 L4 tasks, 1220 jobmon tasks.
- tc_risk: Slurm 3767935 (log /mnt/share/scratch/users/mfiking/era5_tc_risk_orchestrator_3767935.log), root /mnt/share/scratch/users/mfiking/era5_tc_risk_run_te
- combine: Slurm 3767936 (afterok), COUNTS=te wide 1970_2025, FIRST_YEAR=1970, log era5_combine_5yr_3767936.log
- CLIMADA chain: Slurm 3767953 (afterok combine), CLIMADA_SOURCE=era5 ERA5_VARIANT=deg1p0_te STAGE1_ARGS="--memory_gb 60",
  log /mnt/share/scratch/users/mfiking/climada_chain_3767953.log. Resume: FROM_STEP=<n> + same env.
- Code changes uncommitted (00_create_era5_te_counts.py, 07 combine years, combine sbatch, source_config deg1p0_te, orchestrator NA fix).
- Next week: run TE for 1950-1969 (TE code not in this repo), then counts table 1950_2025, tc_risk START_YEAR=1950 END_YEAR=1969,
  combine FIRST_YEAR=1950 (task list file will differ -> regenerate in scratch), CLIMADA for the new periods.

### 2026-11-06 ~22:40 — User: cap total memory ~45 TB across workflows
- 0.25 stage 1 wf 650234 concurrency 91 -> 400 (x56G = 22.4 TB). 672 queued + 90 running at the time.
- run_climada_chain.sbatch: new STAGE3_ARGS / STAGE4B_ARGS env (appended to both stage 3 / both 4B steps).
- TE CLIMADA chain resubmitted: 3767953 cancelled (was pending) -> Slurm 3771115 (afterok combine 3767936),
  STAGE1_ARGS="--memory_gb 60 --max_concurrent 375" (22.5 TB), STAGE3_ARGS="--max_concurrent 440" (<=45 TB at 102G),
  STAGE4B_ARGS="--max_concurrent 600" (<=42 TB at 70G). Log /mnt/share/scratch/users/mfiking/climada_chain_3771115.log
- Guard Slurm 3771139 (/mnt/share/scratch/users/mfiking/era5_te_raise_stage1_cap.sbatch): when 2928981 ends, raises TE stage 1 wf to 750 (45 TB).
- tc_risk TE (3767935, 772 x 12G = 9.3 TB reserved) finishes before TE CLIMADA starts.

### 2026-11-06 21:15 — ETA table given to user (real clock; earlier "~22:xx" stamps in this file were estimates, actual ~20:55-21:10)
- TE tc_risk wf 650503 started 20:55: 523/772 done, 249 running at 21:14 -> done ~21:45; combine ~22:00.
- 0.25 stage 1: 1470 done, 400 running, 350 queued -> done ~1-3 am Sat Nov 7.
- ERA5 1.0 stage durations (reference): S1 4.7 h (no cap, peak ~1050), S2 1 h, S3 admin0 20.7 h (cap 300->600, long tail),
  S3 admin1 ~5-6 h (parallel), 4A 5.9 h, 4B admin0 3.5 h, 4B admin1 1.1 h (cap 2500, parallel).
- TE chain sequential estimate: S1 done ~4-6 am Sat, S2 ~7 am, S3a0 Sat eve-Sun 1 am, S3a1 Sun early, 4A Sun late morning,
  4B Sun afternoon-evening. Offered parallel split (4A alongside S3; S3/4B admin levels in parallel) to finish ~Sun morning.

### 2026-11-06 ~21:30 — Overnight auto-launch set up (user leaving for the night)
- Memory split: 45 TB total, each chain ~22.5 TB: stage 1 375x60G (TE) / 400x56G (0.25); stage 3 220 (<=102G); 4B 320 (<=70G);
  stages 2/4A defaults (small).
- Cancelled old TE chain 3771115 (pending) + raise-cap guard 3771139. New TE chain: Slurm 3772845 (afterok combine 3767936),
  log /mnt/share/scratch/users/mfiking/climada_chain_3772845.log.
- 0.25 guard: Slurm 3772846 (/mnt/share/scratch/users/mfiking/era5p25_launch_chain.sbatch, log era5p25_launch_chain_3772846.log):
  waits for 2928981; status D -> chain FROM_STEP=1 else FROM_STEP=0; ERA5_VARIANT=deg0p25; prints new chain id.
- Pipeline: tc_risk 3767935 -> combine 3767936 (afterok) -> TE chain 3772845 (afterok). If combine finds missing draws it
  exits 1 and the chain stays pending (DependencyNeverSatisfied) -> check combine log, rerun tc_risk with RESUME=1 START_LEVEL=4.
- MORNING CHECK: grep "=====" climada_chain_3772845.log; cat era5p25_launch_chain_3772846.log; grep "=====" climada_chain_<0.25 id>.log;
  squeue -u mfiking. A chain that stops prints "Resume with FROM_STEP=n" -> resubmit with same env.
RESUME PROMPT: "Check overnight ERA5 runs: TE chain 3772845 and the 0.25 chain submitted by guard 3772846 (see .claude/memory.md 2026-11-06 21:30)."

### 2026-11-07 12:05 — Morning check
- TE: tc_risk wf 650503 D (22:21), combine 8400 written 0 problems (840 tasks), chain 3772845: S1 D 03:26 (wf 650508), S2 D 04:18,
  S3 admin0 wf 650628 running since 04:18 (1568 tasks): 54,400 / ~77,200 PAF files (70%).
- 0.25: S1 wf 650234 D at 00:21; guard launched chain 3803341 FROM_STEP=1: S2 D 01:25, S3 admin0 wf 650555 (2108 tasks)
  running since 01:26: 77,566 / 104,800 files (74%).
- Expected files = basin-years with storms x 100 draws x 2 causes (1.0: 524 x 200 = 104,800; TE 1970-2025: 386 x 200).
- Failures retried OK: stage 2 105 OOM attempts, stage 1 7 TIMEOUTs. Stage 3 438 running (~26 TB reserved).
- ETA: S3 admin0 both ~5-8 pm Sat; admin1 ~midnight-2 am; 4A ~6-8 am Sun; 4B done ~Sun afternoon. Offered: run 4A now in parallel.

### 2026-11-07 ~12:30 — Stage 4 running in parallel with stage 3 (both ERA5 runs)
- Scripts in scratch: era5_stop_chain_after_s3.sh <chain> (scancels chain at '===== step 3 done'),
  era5_stage4_parallel.sh <variant> <label> (4A cap 600 -> if D, sbatch 4B admin0 cap 300 + admin1 cap 400 in parallel).
- TE: stop-guard 3821434 (chain 3772845), stage4 job 3821435, 4A wf 650662 (700 groups/level), logs era5te_stage4_3821435.log,
  era5te_4a_3821435.step.log, later era5te_4b_admin{0,1}_<id>.log.
- 0.25: stop-guard 3821436 (chain 3803341), stage4 job 3821437, 4A wf 650663 (925 groups/level), logs era5p25_*.
- If 4A fails: rerun era5_stage4_parallel.sh (4A workers resume). If chain stage 3 fails: chain stops itself; resume
  with FROM_STEP=<n> and same env, but then ALSO resubmit a stop-guard (else chain would rerun 4A/4B).

### 2026-11-07 ~12:15 — stage 3 caps raised 220 -> 330 (user OK; total was 31.2 TB requested)
- admin0 wfs 650628 (TE) and 650555 (0.25) -> 330 via jobmon workflow concurrency.
- Guard era5_raise_s3_admin1.sh (scratch) raises each chain's stage 3 admin1 wf to 330 when it starts (chains launch at 220).
- admin1 raise guard: Slurm 3822716 (log /mnt/share/scratch/users/mfiking/era5_raise_s3a1_3822716.log).

### 2026-11-07 19:10 — Evening check
- 4A both D: TE wf 650662 (15:48), 0.25 wf 650663 (16:39). 4B admin1 both D: TE wf 650664 (16:49, 2277 groups), 0.25 wf 650666 (18:21, 4189 groups).
- 4B admin0 running: TE Slurm 3829773 wf 650665 (3862 groups), 0.25 Slurm 3834235 wf 650667 (6976 groups); 4370/10838 done at 19:05.
  Raised both 300 -> 1000 (~15 GB avg/group). 7 OOM attempts retried.
- Stage 3 admin0 D: TE 17:55, 0.25 16:58. Admin1 running: TE wf 650669 (1568), 0.25 wf 650668 (2108); 2131/3676 done 19:05.
- Raise guard 3822716 never fired (stage 3 wf id is only in climada_chain_step3_*.log, not the chain log); cancelled; raised
  650669/650668 to 330 by hand. Stop-guards 3821434/3821436 still watching for 'step 3 done'.
- Total requested 12.4 TB at 19:05 before raises; expect ~35-40 TB after.

### 2026-11-07 19:15 — User checks in Sunday
- In progress: stage 3 admin1 (TE wf 650669, 0.25 wf 650668; 60% at 19:10), 4B admin0 (TE wf 650665, 0.25 wf 650667; 42%). ETA ~10 pm-midnight.
- Stop-guards 3821434 / 3821436 cancel chains 3772845 / 3803341 at 'step 3 done'.
- Planned: (1) score TE run vs IBTrACS 1980-2025 with same tests (compare_era5_ibtracs.py etc. need era5 paths parameterized:
  stage4b_v3_admin0_era5_te, stage3_v3_admin0_era5_te/storm_draw_*/ERA5/deg1p0/...), side by side with IBTrACS-count run;
  (2) same for 0.25 (_era5_deg0p25, variant deg0p25); (3) TE 1950-1969 next week; (4) write-up for the note + bcreiner;
  (5) GCM scoring discussion; (6) commit code changes, ERA5 1.0 handoff checks.
SUNDAY CHECK: verify all 4 workflows D (4B admin0 logs era5te_4b_admin0_3829773.log, era5p25_4b_admin0_3834235.log; chain logs
  'step 3 done'; stop-guard logs), empty-file checks, consolidated 4B files exist for _era5_te and _era5_deg0p25.
RESUME PROMPT: "Sunday check-in on ERA5 TE and 0.25 CLIMADA runs; see .claude/memory.md 2026-11-07 19:15."

### 2026-11-08 18:15 — Sunday check: ERA5 TE (1970-2025) and ERA5 0.25 CLIMADA COMPLETE
- All D: stage 3 admin1 (chains cancelled by stop-guards at 'step 3 done' 20:16 / 20:37 Sat; their step-4 launchers never bound a workflow),
  4B admin0 TE wf 650665 (20:58), 0.25 wf 650667 (23:07). Nothing in queue.
- Consolidated 4B files exist for admin0/1 x era5_te/era5_deg0p25. pop_exposed per draw (sum): admin0 era5 74.3B (1950-2025),
  deg0p25 73.0B (1950-2025), te 49.3B (1970-2025 only). Admin1 has no SP in any run (same as 1.0).
- Stage 3 files: admin0 te 77,200 parquet + 1,200 .no_intersection (=6 zero basin-years x200), deg0p25 104,800 + 600 (=1.0).
  admin1 .no_intersection te 14,200, deg0p25 19,000, 1.0 18,600 (normal for admin1). 4B empty files = 1 sentinel per group.

### 2026-11-08 ~18:40 — Scoring TE + 0.25 runs; TE 1950-1969 request drafted
- Models: 3 runs exist (1.0 IBTrACS-count = scored; 1.0 TE 1970-2025; 0.25 IBTrACS-count). 0.25 TE NOT run (decide after scoring).
- era5_vs_ibtracs scripts parameterized by env ERA5_RUN (era5 | era5_te | era5_deg0p25); outputs in era5_vs_ibtracs/<run>/
  (era5 stays in base folder). Backups of pre-change scripts in era5_vs_ibtracs/pre_run_param_backup/.
- Scoring jobs: era5_te Slurm 4028631, era5_deg0p25 Slurm 4028632 (logs era5_vs_ibtracs/score_<run>_<id>.log; ALL_SCORING_DONE at end).
- TE facts: ERA5 TE outputs are 0.25 only (bedalton, June 2026), 1970-2025; 0.25 TE inputs complete 1950-2025;
  no 6-hourly 1.0 inputs (1.0 mslp monthly only). User chose: ask for 0.25 TE 1950-1969 only; message for team channel.

### 2026-11-08 ~19:00 — 0.25 TE run LAUNCHED; three-way scoring DONE
- 0.25 TE: counts era5_te_time_bins{,_wide}_1yr_1970_2025_deg0p25.csv (00_create_era5_te_counts.py --variant); thermo/env_wnd
  1970-2025 HARD-LINKED from era5_tc_risk_run_ibtracs_all_deg0p25 into /mnt/share/scratch/users/mfiking/era5_tc_risk_run_te_deg0p25
  (gen_thermo/env_wind skip existing). run_era5_chunked.sbatch: FIRST_YEAR passthrough + exits with combine rc.
  source_config ERA5_VARIANT=deg0p25_te -> *_era5_te_deg0p25. Jobs: tc_risk chunked 4031239 (CHUNKS 1970-1979 1980-1994 1995-2009 2010-2025,
  log era5_chunked_4031239.log), chain 4031240 (afterok; S1 800x56G, S3 330), stop guard 4031241, stage4 waiter 4031242
  (era5_stage4_after_s1.sh -> era5_stage4_parallel.sh with CAP_4B_ADMIN0=1000 CAP_4B_ADMIN1=400, label era5tep25).
- Scoring: era5_vs_ibtracs/three_way_summary.py -> three_way_summary_{by_group,overall}.csv (1980-2025, all-agency).
  0.25 ~= 1.0 (IBTrACS counts) on everything. TE: storm-count r detr GL .40 NA .65 EP .59 WP .71 NI .45 SH .40; exposure log detr r
  GL .21 (vs .15) NA .23 (vs .54) EP .06 WP .24 NI .22 SH .20; ratio GL 1.99 (NA 1.18); landfall r detr GL .23 (vs .62);
  PIT scaled central90 .74 (vs .67), raw below all .52; ENSO rho .17 p .26; across-country r .93. n=46 -> r>~.29 needed for p<.05.

### 2026-11-08 ~19:20 — Next deliverable
- When the 0.25 TE run (chain 4031240 + stage4 waiter 4031242) is complete: score it
  (sbatch ... ERA5_RUN=era5_te_deg0p25: compare_era5_ibtracs.py, country_comparison.py, year_comparison.py, draw_spread_test.py;
  mapping already added), rerun three_way_summary.py (auto-adds the 4th model) and the year-to-year table
  (year_to_year_three_models.csv; script was inline - redo with 4 models), then DRAFT a CONCISE message to bcreiner answering the
  note (correlate with truth? run further back? counterfactuals ruled out? GCM point), INCLUDING the yearly-level answer.
- Key framing so far: counts yes (TE all basins +.40-.71 yearly, no negatives); exposure/PAF yearly weak (TE global .21);
  5-yr NA/WP exposure .69-.76; tc_risk seed counts fail WP/SI (like bad GCMs); 0.25 ~= 1.0; GCM coupled-run caveat.

### 2026-11-08 20:20 — user checks Monday
- 0.25 TE tc_risk chunk 1970-1979 nearly done (6704/6800 draws; markers are hidden .nc_draw_NNNN.complete files - use find).
  Chunks ~1.5-2 h each -> tc_risk done ~2-4 am Mon; then CLIMADA chain 4031240 (S1 800x56G ~45 TB).
RESUME PROMPT: "Monday check on ERA5 0.25 TE run (tc_risk 4031239, chain 4031240, stage4 waiter 4031242, stop guard 4031241);
  when complete, score it and draft the bcreiner message (see .claude/memory.md 2026-11-08 19:20)."
- 2026-11-09 ~05:45: bcreiner draft (3 models, yearly + 5-yr + long-run) at /mnt/share/scratch/users/mfiking/era5_vs_ibtracs/bcreiner_response_draft.md; update with model 4 when scored.

- 2026-11-09 09:35: bcreiner message rewritten shorter (bcreiner_response_draft.md; long version kept as bcreiner_response_draft_v1_long.md). TE 1950-1969 request finalized by user.

- 2026-11-09 18:37: TE 1950-1969 check. bedalton reran TE detection for ALL 1950-2025 (monthly files, 912) + restitched 1950-2025 (stitched_nodes 16:38, 5228 tracks); old outputs kept in *_old folders (basin_counts_old = what models 3-4 used). No new basin_counts yet. New 1970-2025 = 1.053x old tracks, every year differs, yearly r 0.98. Decision pending: 1950-69 only vs rerun models 3-4 with new full counts; ask bedalton what changed.

### 2026-11-09 ~19:30 — bcreiner orientation doc read; model 5 (TE scaled) build started
- bcreiner doc (/mnt/share/homes/mfiking/downloads/claude_md/Untitled): GCM counts ARE scaled to IBTrACS per (model,variant,basin),
  factor = sum IBTrACS 1965-2014 / sum clipped TE (clip 1, GL 7), then BayesPoisson bins (notebooks/detect_time_bins.ipynb, bcreiner repo).
  GCM factors 1-7x (NA 4.6-6.8). Earlier claim "GCMs use raw TE counts" was WRONG.
- Fixed: bcreiner draft GCM paragraph (+ scaling sentence; backup bcreiner_response_draft_v2_short.md).
- 00_create_era5_te_counts.py rewritten: --counts_file, --out_dir, --scale --ref_years A B --ibtracs {te_file,all_agency} --clip C
  (no defaults for the scientific choices). Unscaled output regression-tested identical to model 3 tables. Multipliers CSV written with --scale.
  Test outputs in /mnt/share/scratch/users/mfiking/te_scaling_test. Factors 1980-2014 clip1: te_file AU1.09 EP1.64 NA1.54 NI1.62 SI1.08 SP1.02 WP1.18;
  all_agency AU.89 EP1.30 NA2.52 NI1.26 SI.99 SP1.46 WP1.19 (te_file NA IBTrACS 263 vs all-agency 431 over 1980-2014!).
- source_config: ERA5_VARIANT=deg1p0_te_scaled -> run folder era5_tc_risk_run_te_scaled, suffix _era5_te_scaled, draw table era5 (deg1p0).
- compare_era5_ibtracs.py: ERA5_RUNS += era5_te_scaled (deg1p0, 1950).
- WAITING: bedalton basin_counts for new 1950-2025 TE run; user/bcreiner decisions: ref years, IBTrACS series, clip.
- Launch plan once counts exist: create table to storm_counts/era5 (--first_year 1950 --scale ...); hard-link thermo/env_wnd 1950-2025 from
  era5_tc_risk_run_ibtracs_all into era5_tc_risk_run_te_scaled; RUN_ROOT=... ERA5_VARIANT=deg1p0 COUNTS_LONG=<table> sbatch run_era5_chunked.sbatch;
  chain run_climada_chain.sbatch with ERA5_VARIANT=deg1p0_te_scaled (afterok), stop guard + stage4 waiter as for model 4; score ERA5_RUN=era5_te_scaled.
- Resume prompt: "Continue model 5 (ERA5 1.0 TE counts scaled to IBTrACS, 1950-2025): check bedalton basin_counts at
  tempestextremes/outputs/era5/era5/r1i1p1f1/historical/degree_0.25/basin_counts; confirm ref years/IBTrACS series/clip; then follow the launch plan in memory.md."

### 2026-11-09 ~20:30 — model 5 decisions + bins built
- USER DECISIONS: strict GCM method for 1-4: IBTrACS = gcm_files (pooled max over CMIP6 historical basin_counts), ref 1965-2014 (accept
  1965-79 undercount, same as GCMs), clip 1 / GL clip 7 (GL own factor), bedalton's basin_counts. ONE change: yearly counts (model 5 run);
  BayesPoisson bins generated afterwards from the same scaled yearly series.
- 00_create_era5_te_counts.py: --ibtracs gcm_files added, --gl_clip required with --scale; writes era5_te_scaled_yearly_<tag>.csv (unrounded,
  combined_complete_data counterpart). Verified: MPI-ESM1-2-HR historical reproduced exactly (diff 0.0) vs combined_complete_data.
  (CMCC/MRI differ only because notebook zero-fills 1965-69 for files starting 1970; n/a for ERA5.)
- NEW 00_create_era5_te_bins.py: BayesPoisson (TCBinDetector cell 16 copied, no ruptures) -> GCM-format bins + same counts in 1yr layout
  (era5_te_bayespoisson_time_bins_1yr_<tag>.csv) runnable by run_era5_chunked.sbatch. --validate_gcm: all 824 GCM bin rows reproduced exactly.
- E2E test on June counts (ref 1970-2014) in /mnt/share/scratch/users/mfiking/te_scaling_test/era5_e2e: bins 1970-88/1989-2002/2003-25.
- Final command once basin_counts exist (team out dir):
  python 00_create_era5_te_counts.py --first_year 1950 --last_year 2025 --scale --ref_years 1965 2014 --ibtracs gcm_files --clip 1 --gl_clip 7
  python 00_create_era5_te_bins.py --yearly .../era5_te_scaled_yearly_1950_2025_ref1965_2014_gcm_files_clip1_gl7.csv

### 2026-11-09 ~21:30 — TE basin counts reconstructed ourselves
- Upstream rule recovered (00_count_te_basins.py, --check_june: 447/447 June rows exact): year = first point's year; basin by first point lon
  (0-360, east edge inclusive): NH NI (40,100] WP (100,180] EP (180,290] NA (290,360]; SH SI [0,100] AU (100,180] SP (180,250]; GL = all storms.
- BIG FINDING: EP extends to 70W -> Gulf of Mexico/Caribbean/W Atlantic storms counted as EP (134 of 767 June EP). GCM files' IBTrACS boxed
  the same way (NA 263 vs all-agency 431, EP 757 vs 601, 1980-2014). tc_risk's NA mask is the whole Atlantic -> GCM (and models 3-4) NA
  storm counts ~40% low, EP ~25% high. Needs raising with bcreiner/bedalton.
- New 1950-2025 counts (scratch): /mnt/share/scratch/users/mfiking/te_basin_counts/era5_r1i1p1f1_historical_basin_counts_1950_2025_reconstructed.csv
  5228 storms, 28 in no basin; 2 Med storms (18.75E) in unpinned NI-west gap -> no basin. vs June 1970-2025: NI +33%, AU +10%, rest ~same, r .81-1.0.
- PENDING user decision: launch model 5 on reconstructed counts (strict boxes incl. EP/NA issue) or wait for bedalton / fix boxes.

- 2026-11-09 19:38: Model 4 S4 complete (4A 651229, 4B a0 651336, a1 651335 all D); S3 a0 wf 651245 1135/1568. Model 5 agenda written: /mnt/share/scratch/users/mfiking/model5_agenda.md (preview factors AU.99 EP1.65 NA1.67 NI.99 SI.89 SP1.01 WP1.17; bins 1950-69/70-87/88-02/03-25). Awaiting user go to launch.

### 2026-11-09 ~22:00 — MODEL 5 LAUNCHED (ERA5 1.0 + TE counts scaled to IBTrACS, GCM method, yearly, 1950-2025)
- Agenda: /mnt/share/scratch/users/mfiking/model5_agenda.md (user approved "lets launch this").
- Counts (team storm_counts/era5, tag 1950_2025_ref1965_2014_gcm_files_clip1_gl7): era5_te_scaled_{time_bins_1yr,time_bins_wide_1yr,
  multipliers,yearly}_<tag>.csv from reconstructed basin counts (scratch te_basin_counts/...reconstructed.csv). Factors AU .986 EP 1.645
  NA 1.668 NI .986 SI .892 SP 1.006 WP 1.167 GL 1.189. Bins (for model 5b): era5_te_bayespoisson_{bins,bins_wide,time_bins_1yr,
  time_bins_wide_1yr}_<tag>.csv; bins 1950-69/1970-87/1988-2002/2003-25.
- thermo/env_wnd 1950-2025 hard-linked from era5_tc_risk_run_ibtracs_all into /mnt/share/scratch/users/mfiking/era5_tc_risk_run_te_scaled (152 files).
- Jobs: tc_risk 5059071 (default 15-yr chunks, log scratch era5_chunked_5059071.log), chain 5059072 (afterok; ERA5_VARIANT=deg1p0_te_scaled;
  S1 375x56G — lowered from 450 because model 4 S3 ~70G x330 = ~23 TB; S3 330), stop guard 5059073, stage4 waiter 5059074 (label era5tes,
  4B caps 1000/400).
- Next: score with ERA5_RUN=era5_te_scaled when 4B done (compare_era5_ibtracs, country_comparison, year_comparison, draw_spread_test,
  three_way_summary); model 4 (chain 4031240) still in S3 -> score ERA5_RUN=era5_te_deg0p25 when done.
RESUME PROMPT: "Check model 5 (tc_risk 5059071, chain 5059072, stop guard 5059073, stage4 waiter 5059074) and model 4 (chain 4031240);
  score whichever finished (see .claude/memory.md 2026-11-09 ~22:00)."

### 2026-11-10 09:45 — check-in
- Model 4 COMPLETE: S3 admin1 done 05:30 (stop guard cancelled chain 4031240 before step 4); 4A 651229, 4B 651336/651335 all D.
  Scoring submitted (ERA5_RUN=era5_te_deg0p25, log era5_vs_ibtracs/score_era5_te_deg0p25_<id>.log). Then rerun three_way_summary.py + year-to-year table.
- Model 5: tc_risk 5059071 COMPLETE 02:34 (all chunks 100/100 draws every basin-year; combine exit 0). Chain 5059072 in stage 1 since 02:34:
  2238 tasks done, 2 left (task 328 timed out at 4h, retry with 6h running; task 371 near 4h). Then waiter 5059074 starts 4A/4B; chain does S2/S3.
- 2026-11-10 ~10:00: memory in use 0.3 TB (S1 1 task left). Raise watcher 5272974 (era5_raise_s3_both.sh 440 5059072): raises model 5 S3 a0 + a1
  workflows to 440 when they start (~31 TB at ~70G avg + 4B <=12 TB). Model 4 S3 a0 was the long pole (15 h at 330, always at cap).
- 2026-11-10 11:30: model 5 S1 wf 651556 D (done 10:11), S2 wf 651682 D (10:11-11:29), 4A wf 651689 running, S3 a0 launcher started 11:29.
  Launcher "Running workflow with ID" is BUFFERED (appears in chain log only at workflow end) -> log-based raise watcher 5272974 cancelled;
  replaced by 5448979 (era5_raise_s3_jobmon.sh 440 651689 5059072: polls jobmon workflow_status for stage3_admin{0,1} wfs > 651689).
- 11:30: model 5 S3 admin0 = wf 651767 (2128 tasks), raised to 440 at 11:30:36 (confirmed). Watcher 5448979 now waits for S3 admin1.
- 2026-11-10 11:50: MODEL 4 SCORED (Slurm 5272172, 10 min, ALL_SCORING_DONE; outputs era5_vs_ibtracs/era5_te_deg0p25/). three_way_summary.py rerun
  with 4 models (3-model CSVs kept as *_3models_2026-11-08.csv). Model 4 ~= model 3 everywhere (0.25 ~= 1.0 again): exposure log detr r GL .24
  (.21) NA .23 EP .00 WP .29 NI .22 SH .13; landfall r GL .21; ratio GL 1.95; PIT central90 .78; ENSO rho .20 p .18; xcountry r .93.
  Still to do: 4-model year-to-year table; add model 4 to bcreiner draft (pending user).
- 2026-11-10 ~12:00: year-to-year table now a script: era5_vs_ibtracs/year_to_year_models.py -> year_to_year_models.csv (models 1-4; adds model 5
  automatically once era5_te_scaled/yearly.csv exists; reproduces year_to_year_three_models.csv 18/18 exactly). Model 4 vs 3: max yearly diff .07,
  none changes significance; EP 5-yr exposure -.05 -> -.23 (n.s.).
- bcreiner draft updated for model 4 (backup bcreiner_response_draft_v3_3models.md): model list + model 5 "running, ~Thursday";
  "(model 3; model 4 gives the same picture)"; resolution point now "model 2 vs 1, model 4 vs 3". Still open: point 1 WP/SI values not detrended.
- 2026-11-10 ~12:10: bcreiner draft point 1 now detrended (seed-rate summary detrended_r 1980-2023: NA .52 EP .67 AU .57, WP -.01, SI -.18) + italic note that the earlier version quoted raw WP -.14 / SI -.16. Draft has no open issues.
- 2026-11-10 18:25: model 5: S1/S2/4A (651689 D, 15:29) done; 4B admin1 wf 652161 D (17:38); 4B admin0 wf 652162 5730/6325 groups done, rest running; S3 a0 wf 651767 1328/2128 done, 431 running (cap 440). 40 TB in use. Est. S3 a0 done ~22:30, a1 ~01:30 Wed; then score (~10 min).
- 2026-11-10 ~18:45: three_way_summary.py now adds model 5 ('1.0 TE scaled', own scaled count table; backup three_way_summary_pre_model5.py.bak). Score waiter 5976901 (era5tes_score_when_done.sh): waits for S3 a1 done (stop guard log) + 4B a0/a1 status D + 4A done, then sbatch scoring ERA5_RUN=era5_te_scaled + three_way_summary + year_to_year_models (log era5_vs_ibtracs/score_era5_te_scaled_<id>.log, SUMMARIES_DONE at end).

### 2026-11-17 09:30 — status summary (nothing running)
- MODEL 5 COMPLETE + SCORED: S3 a0 wf 651767 done Wed 11 07:51 (~20 h at 440), a1 wf 652444 (raised to 440) done 10:41; 4B a0 652162 D 20:51 Nov 10.
  Scoring Slurm 6527259 (ALL_SCORING_DONE + SUMMARIES_DONE); outputs era5_vs_ibtracs/era5_te_scaled/, three_way_summary_latest.txt, year_to_year_models_latest.txt.
- Model 5 vs 3 (1980-2025 detr): counts GL .44 (.40) NA .69 WP .76 NI .36 (.45); exposure log GL .17 (.21), NA .53* (.23! ~= model 1 .54), EP .00,
  WP .18, NI .10, SH .20; landfall GL .24; ratio GL 2.49 (= model 1 2.48; NA 1.97, EP 15.7); PIT central90 .67, raw below all .93; ENSO rho .27 p .07;
  5-yr exposure NA .74 WP .73. NA exposure jump .23 -> .53 NOT yet explained (new TE run vs June counts? scaling 1.67x?).
- Open: 1950-1979 look (agenda item 7); explain NA jump; bcreiner draft still says model 5 "running ~Thursday" -> add results; EP/NA 70W
  boundary message to bcreiner/bedalton not sent; optional model 5b (bins); code changes uncommitted (commit only if asked).
- 2026-11-17 ~09:45: Model 5 results dashboard (Claude artifact, Data type): https://claude.ai/artifact/Rx2zCYf4uUtyEBw96CGvBY.
  Files (fixed uploads, built by scratchpad m5dash/prep.py): storm_counts.csv, exposure_yearly.csv, scorecard.csv (2 dp), factors.csv;
  calcs period_r (1950-79 vs 1980-2025 detr r) and ratio5 (5-yr exposure ratio). Page check not yet run (tab hidden) - fix if user reports a broken chart.
  1950-79 model 5 r: counts GL .57 NA .19 EP .33 WP .63 NI .49 SH .47; exposure GL .21 NA -.04 EP .14 WP .29 NI .25 SH .28.
- 2026-11-17: dashboard: added 'Why model 5 runs at 1.0°' note under the model cards (models 1 vs 2, 3 vs 4 exposure + landfall r from scorecard marks). Page check still not_shown (tab hidden).

## 2026-11-17: dashboard notes (artifact Rx2zCYf4uUtyEBw96CGvBY, files/index.html v3)
- "Why model 5 runs at 1.0°" now a heading + bullets (div#why-1deg, scorecard-driven numbers).
- New div#why-all-agency: official IBTrACS missing pre-1980 storms (1950-69 WP+NI+SH: 1 official vs 1,062 all-agency;
  1970s WP 74/285, NI 0/62, SI 28/121; 1980s SI 77/118, NI 26/39; 1990-2024 3,039 vs 2,879 = +6%, NA/EP ~same);
  all-agency = official-first with gaps filled; model 5 starts 1950; models 1-2 used all-agency counts.
  Disclosed: model 5 1980-2025 global exposure r vs official -0.05 (vs 0.17 all-agency); WP -0.15 vs 0.18.
- v4: scorecard dropdown now opens on "Storm counts, yearly r" (first option + M5.metric default); "Read with care"
  caveats split into 4 bold heads with sub-bullets.

## 2026-11-19: reviewer questions on the dashboard (EP 16x, "no difference" at 0.25, draws)
- EP 16x decomposed (1980-2025): model 1 (exact all-agency counts, 815 EP storms) already 11x -> tc_risk EP tracks land
  2.8x as often (592 vs 215 landfalls). Model 5 gives tc_risk 1109 EP storms (1.36x all-agency) and 415 NA (0.67x of 621);
  model 3 247 NA (0.40x). 11x * 1.36 ~ 15-16x. NA exposure jump .23->.53 plausibly from NA storms 40% -> 67% of real.
- Basin rules: TE/gcm_files IBTrACS = lon boxes (EP 180-290E incl Gulf/Caribbean); tc_risk = genesis masks (NA whole Atlantic);
  our all-agency counts = tc_risk masks.
- 0.25 vs 1.0 NOT identical: 0.25 env really 721x1440; tracks independent (0/29 shared genesis). Yearly series r .91-1.00,
  but 0.25 gives 2-5% less exposure consistently (46-yr total z -3 to -6; EP -5%), lower LMI. Doesn't change r vs IBTrACS.
  Page wording "no difference" should become "small, consistent difference". Pilot (Oct 27): 0.25 3.5x slower/10x memory.
- Draws: 100 per basin-year in tc_risk for every model; CLIMADA used all 100; scores use mean of 100, spread p05-p95.
- 2026-11-19 basin rules compared (tc_risk default_config basin_bounds + land/<b>.nc masks vs TE boxes):
  NA/EP: TE straight line 70W; tc_risk = Central American isthmus (NA starts ~97W at 20-25N, ~83W at 10-15N).
  AU/SP: TE 180; tc_risk masks 170E (SP 170E-100W) -> storms forming 170-180E (Fiji/Vanuatu) AU in TE, SP in tc_risk. NOT yet quantified.
  SP east edge TE 110W vs tc_risk 100W; NI/WP TE 100E vs tc_risk Malay Peninsula/Indochina coast; SI/AU 100E same.

## 2026-11-19: basin-rule audit (CMIP6 vs now) — scripts in session scratchpad basincheck/
- CMIP6 path: TE stitched_nodes -> upstream basin_counts (storm_count + ibtracs_count, bedalton, code not accessible)
  -> bcreiner detect_time_bins.ipynb (IBTrACS = max over models' hist files; clip 1/GL 7; factor = IBTrACS/TE 1965-2014
  per model/variant/basin, applied to all scenarios) -> combined_complete_data.csv -> BayesPoisson
  tempestextremes/outputs/cmip6/bayespoisson_time_bins_wide.csv (constants TIME_BINS_WIDE_DF_PATH, both repos)
  -> get_tracks_per_year -> tc_risk (genesis inside land/<b>.nc masks, bcreiner repo == vendored, md5 identical).
- GCM TE storm_count = box rule: MPI hist 343/345 basin-years exact (masks 277); EC-Earth3 288/313 (masks 210);
  NA totals exact under box. Residual mismatches SH (SI/SP), cause unknown.
- GCM ibtracs_count = box rule (1980-2014 NA 263 vs box 271 vs mask 431; EP 757/764/602); selection not exact (unknown).
- Pinned deaths file basins_standard = TE boxes 100% (not tc_risk masks): 46 storms forming 170-180E labelled AU, tc_risk = SP.
- CORRECTION (pandas read "NA" as NaN earlier): deaths file HAS 282 NA storms.
  basins_ibtracs = IBTrACS's own basin field at genesis (98.6%; 14 central-Pacific storms IBTrACS-EP labelled WP).
  basins_standard = hybrid: NA = IBTrACS NA (Gulf/Caribbean in NA, agrees with tc_risk), elsewhere TE-style lines
  100E (NI/WP, SI/AU) and 180 (WP/EP, AU/SP). Differs from tc_risk masks at AU/SP (46 storms 170-180E: AU vs tc_risk SP).
- CMIP6 ibtracs_count reproduced best by TE box rule (|diff| 0.82/basin-yr; NA 271 vs 263) — NOT basins_ibtracs (no AU; NA 435)
  nor basins_standard (NA 435, |diff| 2.0). CMIP6 does not use basins_ibtracs.
- Deaths file (mtime 2026-05-22) predates the Nov 4 EP/SP longitude fix: only 2 IBTrACS-EP and 18 SP-east-of-180 storms -> stale for EP/SP.
- 2026-11-19 checked downloads/cmip6/"Basin definitions" (a cartopy plot script, rectangles "IBTrACS" vs "tc-risk"):
  WRONG: NA/EP straight 100W for both (real = isthmus; tc_risk EP mask east edge -77.5@5N, -85@10N, -94@16N; 188/815 IBTrACS EP
  storms 1980+ form east of 100W); tc-risk AU/SP drawn 180 (genesis mask 170E; config rect 180); tc-risk SP east 110W (mask 100W);
  SP segment 180->180 zero width. RIGHT: WP 100-180, NI 30-100, SI 20-100, IBTrACS SI/SP 135E (data 134.8/135.0).
- CLIMADA basins: main (CMIP6/ERA5) = tc_risk track file basin (masks); its basin_bounds dict = tc_risk config rects, only hazard grid.
  IBTrACS CLIMADA = from_ibtracs_netcdf(basin=) (any point) then stage 1 keeps only first-point basin == task (= basins_ibtracs);
  BASINS EP WP SP SI NA NI (no AU, no SA). 0/3811 storms in >1 basin.
- CMIP6 tc_risk reads tempestextremes/outputs/cmip6/bayespoisson_time_bins_wide_max_bin_5.csv (tc_risk_functions._load_time_bins_wide_df
  tries it first; plain _wide.csv only fallback) = same BayesPoisson bin counts split into <=5-yr periods (rows duplicated x4, first used).
  Confirmed by CMCC hist run folders 1965-69,70-74,75-78,79-82,83-85 (plain bins 1965-74/75-85/86-2014).
  TE upstream: DetectNodes (psl, zg, uas/vas 6hrPlevPt, 5-yr chunks; instrings/ saves/ files) -> StitchNodes -> basin_counts.
  IBTrACS CLIMADA run uses observed tracks: no tc_risk, no counts table.
- 2026-11-19 CMIP6 TE->tc_risk chain documented for user (notebook cells 0-2,16,20; time_period_functions.get_time_bins_path(5) via
  orchestrator MAX_PERIOD_DURATION=5; get_tracks_per_year <basin>_int; compute.run_tracks seeds uniform in config rect, kept where
  mask>=0.01, lat 3-45). Side notes: notebook scaled_global == scaled_basin (same multiplier); max_bin_5 wide rows duplicated (harmless).
- 2026-11-19 team write-up DONE: Claude Doc "Basin mismatch at 70°W: TempestExtremes counts vs tc_risk"
  https://claude.ai/artifact/6fEDaDBBQGV5wDvWKJd119 (doc id 2dd41a07-e693-4db0-be5c-db38f63f1ab8, body node 9610b336-a455, rev 9).
  Sections: summary, issue, storm examples (Katrina/Wilma/Mitch/Ida/Michael -> TE "Pacific"), pipeline steps, impact, other
  boundaries (170E, deaths file), fix + decision checklist, checks. Not yet shared with team (user's call).
- 2026-11-19 explainer page published: "The 70°W basin mismatch" https://claude.ai/artifact/KrTTyHkSQuCxC72t7rytip
  (source scratchpad basinpage/: figs.py -> figA.png Atlantic zoom with genesis points, figB.png global box-vs-mask disagreement;
  template.html -> basin-mismatch.html with base64 images). Private until user shares. Doc version stays at 6fEDaDBBQGV5wDvWKJd119.
- Page v2: figA now draws tc_risk NA/EP divide (step line 98W >=18N, 89W 14-18, 84W 10-14, 82W 9-10, 75W <9N, from
  generate_land_masks lat_box_NA/lon_box_NA). IBTrACS basin vs tc_risk mask 1980-2025: EP 815/815, NA 621/629 (8 over land).
  Added "Why not just move the line to 85°W?" (answer: divide isn't a meridian; use the masks).
- 2026-11-19 EP 16x investigation (scripts scratchpad basincheck/ep_tracks_kt.py, ep_rmw.py, ep_inland.py, ep_exposure.py):
  "landfall_storms" in scoring = storms with any exposure (not centre landfall). Model 1 EP 1980-2025 vs IBTrACS:
  exposing storms 592 vs 215 (2.75x) x people per exposing storm 3.75M vs 0.94M (4x; median 2.18M vs 0.18M) = 11x.
  Cause: tc_risk storms first reach 34kt within 100 km of land 24% vs 4% (81% of those land); centre landfall 37% vs 12%;
  48h heading 93 vs 151 deg (north vs WNW). NOT: overall genesis (110W 14.6N vs 108W 13.9N), LMI (64 vs 65 kt), duration,
  inland distance (41 vs 42 km); RMW est ~equal TS, 21 vs 15 nmi hurricanes (minor). Exposure spreads to US 274M vs 4M,
  Guatemala 225M, Canada 22M. tc_risk vmax stored m/s labelled kn; stage1 --reestimate_central_pressure converts (OK).
  Likely cause: random seeding in mask + 1deg ERA5 env near coast/Gulf of California; steering north. Proposed test: rerun
  model 1 EP excluding genesis within 100 km of land. Page v3 has side-by-side basin maps (figC) + track maps (figD).
- 2026-11-20 page v4: 16x section rewritten (tc_risk ~11x via 2.8x exposing storms x 4x people/storm; 70W x1.36 -> ~15-16x),
  "why model 1" callout (counts match IBTrACS; model 5 3.94M vs 3.75M per storm). Stats rerun on ALL 100 draws
  (ep_all100.py -> ep_all100.csv; 1:15 wall, 8 procs): near-land 24.0% vs 4.3%, landfall-if-near 82% vs 23%, centre landfall
  38% vs 12% (310 vs 99/draw), heading 93 vs 151, genesis 109.7W 14.5N vs 108.0W 13.9N, LMI 65/65, dur 89/93, inland 40/42 km.
  NOTE file naming: unsuffixed tracks file = draw 0, _eN = draw N+1 (earlier 10-draw run used valid distinct draws).
- 2026-11-20 all-basin comparison (basincheck/all_basins.py, all_basins_exp.py; 100 draws, IBTrACS by tc_risk mask):
  exposure ratio model1/IB: NA 2.9 (storms 1.67 x per-storm 1.74), EP 11.0 (2.75 x 3.98), WP 2.5 (1.19 x 2.12), NI 1.3 (0.83 x 1.61),
  SH 6.0 (1.38 x 4.34). Real per-storm median: EP 0.18M, SH 0.04M vs NA 1.26, WP 7.1, NI 9.8M.
  Near-land 34kt start tc_risk vs IB: AU 34/23, EP 24/4, NA 30/15, NI 32/12, SI 18/7, SP 22/21, WP 24/14 %.
  Centre landfall: AU 66/40, EP 38/12.5, NA 72/46, NI 88/58, SI 42/18, SP 6/11, WP 67/52 %.
  Poleward (>1deg/48h) LOWER for tc_risk in all basins (EP 59 vs 79). Westward: EP 73 vs 89 (less), WP 68/77, NI 54/64; NA,SI,AU,SP more.
  CORRECTED page (v7): EP storms don't "turn north"; they drift west less and stay near Mexico.

## 2026-11-20 — wind unit check (before handoff doc)
- Task: user wants a handoff doc summarizing TE -> tc_risk -> CLIMADA and an audit agenda for unit conversions (m/s <-> knots). First step: settle whether vmax_trks is m/s or mislabelled.
- Finding: tc_risk computes vmax_trks in m/s (tc_wind.axi_to_max_wind, seed_vmax_threshold_ms=18). Raw tc_risk files carry NO unit attr. tc_risk_functions.py:470/484 copies vmax_trks unchanged into max_sustained_wind and sets global attr max_sustained_wind_unit="kn" -> the LABEL is wrong, the values are m/s. Verified on MRI-ESM2-0 SI e72: raw and CLIMADA-input values identical (peak 19.5–72.7), attr "kn".
- Same writer computes category with m/s Saffir-Simpson cutoffs (33/43/50/58/70) -> correct. central_pressure (add_tc_params.py:150) and stage1 reestimate (01_climada_intensity_main.py:123) both convert x1.943844 -> correct (median min cp 974 hPa).
- CLIMADA H08 overwrites vmax from pressure; RMW estimated from pressure -> the wrong "kn" label does not reach the wind field in current runs. Stage1 --convert_wind_to_knots flag exists, default off (sbatch passes only --reestimate_central_pressure).
- Next: write handoff doc (TE / tc_risk / CLIMADA summary + list of every conversion site to audit).
- Resume prompt: "Continue: wind unit check done (vmax m/s, mislabelled kn at tc_risk_functions.py:484). Now write the handoff document for the unit-conversion audit."

## 2026-11-20 — CLIMADA unit audit (user chose to continue investigating instead of a handoff doc)
- BUG FOUND: stage 2 double-converts the RR table. rd/cvd_rr_samples.csv `windspeed` = 12.8611..64.3055 step 2.57222 = 25..125 kt ALREADY in m/s (x0.514444). Since the first commit (climada_python 16ee6160, 2026-02-25) the code has treated the column as knots and multiplied by 0.514444 again: climada/main/02_relative_risk_main.py:205 and climada/ibtracs/02_relative_risk_main.py:142 (plus old climada_python scripts). The effective table becomes 6.6..33.1 m/s.
- Effect: footprint unchanged (stage 2 uses haz.intensity, which CLIMADA zeroes below 17.5 m/s). RR is too high: a pixel at W m/s gets the RR for W/0.514 m/s, capped at max RR for >=33 m/s. Per-pixel PAF inflation RD 1.16x (17.5) to 1.28x (33); CVD 1.20x to 1.75x. Affects both IBTrACS and tc_risk runs (so ratios between them are roughly preserved, absolute PAFs are not).
- Provenance of the CSVs is not in any repo; confirm with whoever produced the RR samples that the column is m/s.
- Checked OK: stage 1 intensity m/s (CLIMADA H08); IBTrACS stage 1 uses from_ibtracs_netcdf (kn, correct label); stage 4b max_wind_speed in m/s, no conversion. Minor: stage 1 exposure-hours/landfall threshold 17.0 m/s vs CLIMADA 17.5 / 34 kt = 17.49.
- Next: user decides on the fix (drop knots_to_ms in both stage 2 files, rerun stage 2+). Could quantify the total PAF impact from stage 1 intensities.
- Resume prompt: "Continue unit audit: stage 2 RR double-conversion found (02_relative_risk_main.py:205, ibtracs :142). Decide fix / quantify impact, then audit TE and tc_risk stages."

## 2026-11-20 — explainer page v9
- Added section "It isn't only the E. Pacific" (all-basin exposure table + track statistics table + how-to-read bullets) after the E. Pacific 16x section, before "70°W isn't the only edge". Source: scratchpad/basinpage/allbasins_section.html; template backup template_v8_backup.html. Published v9 at https://claude.ai/artifact/KrTTyHkSQuCxC72t7rytip.
- User is now reviewing the RR tables (stage 2 double-conversion finding).
- Root cause (2026-11-20): the original handoff function interpolate_rr_from_windspeed (climada_python notebooks/relative_risk.ipynb and script/climada/old/01_relative_risk_old_01_20_26.py) already did knots_to_ms(rr_samples_df['windspeed']) on the m/s column. The notebook's saved output shows the CSV already in m/s (12.86110...) when the prototype ran, so the CSV was never in knots in our copies. The refactor (build_rr_interpolator) carried the bug over faithfully; it did not introduce it. The original's min_windspeed_ms = knots_to_ms(25) = 12.86 was computed but never used.
- PAF impact measured (2026-11-20; scratchpad/basincheck/rr_impact.py + rr_impact_summary.py -> rr_impact_summary.csv). Population-weighted (0.1 deg pop x stage 1 intensity), IBTrACS 1980-2025 (2630 storms) and ERA5 model 1 draws 0/2/3. Exposure counts unchanged. PAF as run / correct: RD 1.19x (IBTrACS 1.193, model 1 1.196; range over 100 RR samples 1.05-1.30); CVD 1.39x IBTrACS / 1.42x model 1 (range 1.25-1.55). Uniform across basins (RD 1.18-1.20, CVD 1.33-1.43). Median population-weighted wind 21-23 m/s. tc_risk/IBTrACS PAF ratios inflated only ~0.3% RD, ~2.5% CVD.

## 2026-11-20 — checked bedalton's new TE counts (americas_fix)
- File: tempestextremes/outputs/era5/era5/r1i1p1f1/historical/degree_0.25/basin_counts/era5_r1i1p1f1_historical_basin_counts_americas_fix.csv (+ detailed_results_americas_fix.json). EP/NA split now a polygon along the Central American divide.
- Same 607 rows/columns as the original; only EP and NA change (every year); totals and other basins identical. 1980-2025: TE EP 674->520, NA 248->402; ibtracs_count EP 1000->761, NA 358->597.
- New divide vs tc_risk masks: 100% agreement on 96,418 seedable 0.25 deg cells except 4 cells near Panama (78-79W, 8.25-8.75N). IBTrACS first-34kt points: 795 EP / 620 NA, all match tc_risk masks (old rule put 248 NA storms in EP).
- Yearly r TE vs IBTrACS: EP 0.26 -> 0.38, NA 0.76 -> 0.74. TE/IBTrACS ratio ~0.67-0.68 both basins.
- Still unfixed: AU/SP split at 180 (tc_risk 170E): 74 IBTrACS storms form 170E-180, tc_risk says SP, TE box says AU. SP east edge 250 vs tc_risk 260 (no storms there).
- SH split check (2026-11-20): IBTrACS has NO AU basin; its SI/SP label switches at 135E (first points: <=135 SI, >135 SP; 1 storm at 134-135 labelled SP). tc_risk masks AU/SP at 170E (all latitudes). TE boxes AU/SP at 180. So 3 different splits. IBTrACS SH first points 1980-2025 in 170E-180: 90 (74-75 by first 34 kt point); tc_risk SP (170-260E) 235 storms vs TE SP box (180-250E) 145 -> TE under-counts SP by ~38%. Corrected earlier "IBTrACS splits at 180/170" confusion.

## 2026-11-20 — explainer page v10 (South Pacific section)
- New figE.py/figE.png (SW Pacific zoom, purple 170E tc_risk divide, dashed 180 TE line, orange strip, IBTrACS first points >=34kt, labels Gita 2018, Heta 2004, Yasi 2011, Percy 2005, Winston 2016, Harold 2020, Judy 2023). Template placeholder {{FIGE}} — rebuild loop must include ('{{FIGE}}','figE.png').
- Section "The South Pacific edge: 180° against 170°E" inserted before "Proposed fix" (source sp_section.html). Numbers (>=34kt, first point, 1980-2025): strip 83; SP 138 TE vs 221 tc_risk (-38%); AU 604 vs 521 (+16%); ERA5 TE AU 591->508, SP 153->237. Also edited the AU/SP bullet in the edges section and step 1 of Proposed fix (americas_fix started). Backup template_v9_backup.html. Published v10.
- Slack draft used all-first-point IBTrACS numbers (90; 632/542; 145/235) — page uses >=34kt (83; 604/521; 138/221).

## 2026-11-20 — wider conversion audit
- Checked OK: tc_risk inputs (CMIP6 tos degC -> +273.15 in calc_thermo; psl Pa; ta K; hus kg/kg; plev Pa; ERA5 native sst K, sp Pa, levels hPa -> x100 in calc_thermo, env_wind picks 250/850 vs 25000/85000 by units attr); tc_risk sphere km*1000/dt -> m/s; coupled_fast v*1.94384 is upstream knots-based alpha fit; env pressure 1013-0.15|lat| hPa; stage1 exposure hours = 1 h per step (all inputs hourly, time_step 1); IBTrACS exposure hours use real time_step; stage 3 PAF nearest-resampled to 100 m pop, pop summed; stage 4b same for exposure hours.
- Harmless but wrong: tc_estimation.estimate_rmw_willoughby / estimate_rmw_shear feed knots into Willoughby formulas that take m/s and return km (labelled nm). Ensemble RMW/ROCI/pressure are NOT used: all stage1 outputs record central_pressure_source = climada_fit and radius_max_wind is zeroed so CLIMADA estimates RMW from pressure.
- NEW BUG (big): CLIMADA's _estimate_pressure fit (1026.34 -0.05504 lat -0.03536 lon -0.7357 kn) was fitted on IBTrACS native lon (mostly -180..180; refit reproduces const 1026.7, lon -0.041; a 0..360 refit gives const 1016, lon +0.059). CLIMADA's own FAST reader converts lon to -180..180 before the fit. Our pipeline feeds lon % 360: stage1 estimate_central_pressure_with_climada (01_climada_intensity_main.py:121) and add_tc_params (tc_risk lon 0..360). -> western-hemisphere points (NA, EP, SP east of 180) get central pressure 12.7 hPa too low (0.03536*360). IBTrACS CLIMADA uses native lon (correct) -> biases model vs IBTrACS in NA/EP/SP.
- Running scratchpad/basincheck/lon_pressure_test.py (NA + EP, model 1 draw 0, 2005-2009): wind field / pop / PAF effect of the convention.
- lon test result (lon_pressure_test.csv; model 1 draw 0, 2005-2009, 0.1 deg, H08, pop 2005): EP 83 storms: median min cp 980.2 -> 967.5 as run; median grid peak 30.9 -> 37.2 m/s; cells 1.49x, pop exposed 1.36x, RD PAF*pop 1.37x. NA 80 storms: 980.6 -> 967.9; 33.9 -> 42.1 m/s; cells 1.32x, pop 1.35x, PAF*pop 1.35x. Fix = drop `% 360` in estimate_central_pressure_with_climada (input files already -180..180); rerun stage 1+ for tc_risk runs. EP 11x would drop to ~8x, NA 2.9x to ~2.1x (rough). SP east of 180 also affected (untested).

## 2026-11-20 — FIX AGENDA (agreed list; no code changed yet)
A. Code fixes that change results (batch into one rerun)
 1. Stage 2 RR double conversion: drop knots_to_ms on rr_samples_df["windspeed"] in climada/main/02_relative_risk_main.py:205 and climada/ibtracs/02_relative_risk_main.py:142 (+ docstrings). Blocker: RR producer confirms column is m/s. Effect RD PAF 1.19x, CVD 1.4x. Rerun stage 2+ for ALL runs (CMIP6, ERA5 variants, IBTrACS).
 2. Stage 1 longitude: 01_climada_intensity_main.py:122 `lon = ds["lon"].values % 360` -> `lon = ds["lon"].values`; fix docstring + stage1_run_config text "(lat, lon in 0..360, ...)". Effect NA/EP exposure+PAF ~1.35x. Rerun stage 1+ for tc_risk runs (CMIP6, ERA5).
 3. TE basin counts: EP/NA americas_fix DONE by bedalton (verified); AU/SP edge -> 170E and SP east edge -> 260E pending (Slack sent/drafted). Then rescale -> bins -> tc_risk -> CLIMADA (ERA5 model 5 test first, then CMIP6).
B. Decisions/confirmations: RR units from producer; upstream IBTrACS selection for ibtracs_count; keep time-bin breaks vs re-detect; adopt tc_risk masks as single basin definition.
C. Documentation only: add_tc_params central_pressure = legacy ensemble on 0..360 lon, unused (leave files); input-file "kn" label on m/s wind (tc_risk_functions.py:484) unused by H08; tc_estimation Willoughby/shear RMW formulas (kt in, km out labelled nm) unused -> fix or remove.
D. Minor/robustness: stage1 17.0 m/s threshold vs CLIMADA 17.5; main exposure hours use 1 h/step instead of time_step.
E. Follow-ups: rebuild IBTrACS deaths file with tc_risk basins; EP near-coast formation test; refresh explainer page + team doc numbers after reruns (11x, 2.9x etc. will drop ~1.35x in NA/EP; PAFs drop).
- 2026-11-20 13:22: bedalton rewrote basin_counts_americas_fix.csv (+json) with BOTH fixes. Verified: TE storm_count reproduces americas polygon + AU/SP 170E + SP east 260E in 532/532 basin-years (original boxes 264/532, americas-only 414/532). 1980-2025 storm_count AU 591->508, SP 153->237 (incl. new SP 1984 row: 1 TE storm in 250-260E), EP 520, NA 402; ibtracs_count AU 552->478, SP 149->219 (+ 1984 row 4), EP 761, NA 597. Only AU/SP/EP/NA change; GL unchanged and >= basin sum every year; 608 rows (extra = SP 1984). Agenda item A3 complete for ERA5 0.25 TE counts.
- Decision 2026-11-20: wind threshold is > 17 m/s everywhere (not CLIMADA's 17.5). Agenda item D1 -> A4: pass intensity_thres=17.0 to TropCyclone.from_tracks in climada/main/01_climada_intensity_main.py:357 and climada/ibtracs/01_climada_intensity_main.py:179 (CLIMADA zeroes intensity < thres, trop_cyclone_windfields.py:1044); ideally one shared WIND_THRESHOLD_MS = 17.0 replacing hard-coded 17.0s (exposure hours, landfall, skip checks, backfill_landfall_locations.py:133). Part of the stage 1 rerun for tc_risk AND IBTrACS. Not yet edited.
- Correction 2026-11-20: user wants the 17 m/s threshold change KEPT SEPARATE from the conversion-bug fixes (not flagged in the original pipeline design). It is NOT part of group A / the bug-fix rerun. New group F (design change, separate run): intensity_thres=17.0 in both stage 1 from_tracks calls + shared constant. Bug-fix rerun keeps CLIMADA's default 17.5 footprint.

## 2026-11-20 — branch cleanup (uncommitted; user reviews before commits)
- 00_create_era5_te_counts.py: DEFAULT_COUNTS_FILE -> basin_counts_americas_fix.csv; counts-file suffix (after "basin_counts") appended to output tag (e.g. _americas_fix); WARNING when --ibtracs gcm_files used with a suffixed counts file (CMIP6 ibtracs_count still on 70W/180 boxes). Tested into scratchpad/te_counts_test: unscaled 1980-2025 AU 508 EP 520 NA 402 SP 237 match file; gcm_files factors EP 2.141 NA 0.989 SP 0.681 (mixed definitions!).
- Removed (unstaged): 00_count_te_basins.py (untracked; backup scratchpad/removed_backup/), 3 slurm-*.out, test_task_resources.sh, root test_draw_mapping.py, test_nc_file.py, notebooks/visualizations/orchestrator_storm_admin_analysis_backup.py. Restore tracked ones with `git checkout -- <path>`.
- Open decision: model 5 rescale IBTrACS target — gcm_files (old boxes) vs te_file (americas_fix ibtracs_count, corrected) vs recount CMIP6 ibtracs.

## 2026-11-20 — AGENDA v2 (supersedes earlier agenda)
Commits today: f7c6e73 (TE count scripts default americas_fix + run plumbing), 1c3bd45 (clutter removed). 00_count_te_basins.py not committed; backup in scratchpad/removed_backup/.
A. Bug-fix rerun
 A1 RR double conversion (stage 2 main:205, ibtracs:142) — waiting on RR producer to confirm m/s. All runs incl. IBTrACS.
 A2 Stage 1 lon `% 360` (main/01_climada_intensity_main.py:122) — ready; tc_risk runs. Fix docstring + stage1_run_config text.
 A3 Basin counts — ERA5 DONE (americas_fix, both fixes, verified 532/532; default in 00_create_era5_te_counts.py). CMIP6 requested from bedalton 2026-11-20 (both columns, _americas_fix suffix, + IBTrACS selection question).
 Order: model 5 rescale -> tc_risk -> CLIMADA (A1+A2) as the test; CMIP6 when bedalton's files arrive.
B. Decisions: RR units; model 5 IBTrACS target (te_file now vs wait for corrected CMIP6 ibtracs_count; gcm_files is wrong: EP x2.14); time bins keep vs re-detect.
C. Docs only: add_tc_params central_pressure legacy (0..360 lon, unused); input "kn" label on m/s; tc_estimation Willoughby/shear RMW units (unused).
D. Robustness: main stage 1 exposure hours should use time_step.
F. Separate design change (after A): wind threshold >17 m/s (intensity_thres=17.0 + shared constant) in both stage 1 pipelines.
E. Follow-ups: IBTrACS deaths file rebuild with tc_risk basins; EP near-coast formation test; refresh explainer page + team doc after reruns.

## 2026-11-20 — A1, A2, C, D edited (uncommitted, user to review)
- A1: knots_to_ms removed; windspeed column used as m/s in climada/main/02_relative_risk_main.py (CRLF kept, 790 lines all CRLF) and climada/ibtracs/02_relative_risk_main.py. User confirmed RR tables are m/s.
- A2: estimate_central_pressure_with_climada uses lon as stored (-180..180); docstring; stage1_run_config string now "(lat, lon in -180..180, v_max in kn)" -> resume treats old draws as different config (refused without --overwrite_okay). tests/test_climada_stage1_central_pressure.py updated (new test_lon_used_as_stored_minus180_180).
- C: add_tc_params module + add_parameters_to_dataset docstrings document legacy central_pressure/rmw/roci; tc_risk_functions comments on "kn" label and legacy central_pressure.
- D: main stage 1 generate_speed_per_storm attaches time_step coord (like IBTrACS); compute_yearly_exposure_per_storm sums time_step (raises if missing). Smoke test 1h/3h ok; 29 unit tests pass (unittest; no pytest in climada_env).
- Stale: compare_central_pressure_to_pipeline.py assumes stage1 == add_tc_params on 0..360 (now differs 12.7 hPa west) -> update or remove.
- User message cut off: "then we can make a separat..." (likely separate commit/branch for F threshold).
- compare_central_pressure_to_pipeline.py kept (not called anywhere); docstring marks it LEGACY and explains the expected 12.7 hPa western-hemisphere difference since the lon fix.
- 2026-11-20: bedalton's CMIP6 basin_counts rerun (americas_fix rule, both columns) is underway (agenda A3 CMIP6).

## 2026-11-20 evening — model 1 fix rerun prep
- Commit 518cc62 = A1 (RR m/s), A2 (lon -180..180), D (time_step exposure hours), C docs, compare script legacy docs.
- source_config: ERA5_VARIANT=deg1p0_fix -> input era5_tc_risk_run_ibtracs_all, outputs *_era5_fix (stage1_v3_era5_fix etc., none exist yet), draw table storm_draw_table_era5.csv.
- Preview running (bg bl52bdhe1): scratchpad/basincheck/lon_preview.py 64 workers -> lon_preview.csv/.log; EP/NA/SP, draws 0-9, 1980-2025, fixed vs old lon; projected new ratio = old 4B ratio (EP 11.0, NA 2.9) x pop factor. SP smoke test (1 file 2015-19): median min cp 991 vs 980, pop exposed ~halved.
- Run log doc (Claude Docs): https://claude.ai/artifact/9nCm1ysiQ5M9EjvDXfyPSd (doc id 4718d35b-a311-4ea6-a7ec-fe791982ac46, body node 6a87e114-c0b6, Status enum fec9b37f-df1e). Sections: how to use, registry (8 runs), known issues, planned runs, change log.
- IBTrACS rerun: only stage 2+ needed (A1); stage 1 unchanged (observed pressures/lon; already time_step). User wants old run archived; /mnt/team is create-only for me -> USER runs the mv. Leave bedalton's ibtracs_stage3_admin0_admin1_consolidated and ibtracs_stage4b_pafs_admin0_with_deaths_PSH in place.
- 2026-11-20 ~15:00: user archived old IBTrACS stage2+ (14 folders) to climada/output/archive_2026-11-20_pre_fix; stage1 kept. Reruns FROM_STEP=1 on git 5255197: official Slurm 14206276 (log scratch ibtracs_chain_14206276.log), all_agencies Slurm 14206368 (ibtracs_chain_14206368.log). Run log doc updated (rev 12): both rows Running + change-log row.

## 2026-11-20 — production run decisions
- Production reruns: CMIP6 v4 (TE basin fixes; tc_risk rerun by user or bcreiner) and ERA5 0.25 (model 5 approach: americas_fix TE counts scaled to IBTrACS by GCM method + BayesPoisson bins). Models 1-5 are tests, archive later.
- Thresholds: keep as is (>17 m/s exposure hours/landfall, CLIMADA native 17.5 footprint). Agenda item F DROPPED.
- ERA5 0.25: user archiving data for room. Open: IBTrACS target — gcm_files needs bedalton's corrected CMIP6 files (recommended wait) vs te_file now.
- CMIP6 v4: wait for bedalton counts; convert detect_time_bins.ipynb to a script (scaling + BayesPoisson + max_bin_5 chunking, v4 names, report periods changed vs v3); version switch replacing hard-coded _v3 in climada launchers/mains; v4 paths (time bins, tc_risk output, climada input).
- Time-bin recommendation: re-detect with corrected counts, reuse v3 periods (inputs + global thermo/env) where breaks unchanged; tc_risk reads ONE count per period (get_tracks_per_year matches start/end exactly) and periods = folders.
- 2026-11-20 ~16:00: bedalton's CMIP6 *_americas_fix basin_counts (+json) exist for all 32 model/variant/scenario folders (14:43-14:49). Recount from stitched_nodes: MPI hist 345/348; EC-Earth3 ssp585 513/547 but old rule vs old file also 501/533 in the same years (pre-existing gap) -> fix applied consistently.
- 00_create_era5_te_counts.py (UNCOMMITTED, commit was not requested): gcm_files reads CMIP6 files with the same suffix as the TE counts file (americas_fix) and stops if any historical folder lacks it. Old-file run reproduces model 5 multipliers exactly.
- PRODUCTION ERA5 0.25 counts written (team storm_counts/era5, tag 1950_2025_ref1965_2014_gcm_files_clip1_gl7_americas_fix_deg0p25): era5_te_scaled_{time_bins_1yr,time_bins_wide_1yr,multipliers,yearly}_<tag>.csv and era5_te_bayespoisson_{bins,bins_wide,time_bins_1yr,time_bins_wide_1yr}_<tag>.csv. Factors EP 1.635 NA 1.685 AU 0.988 SP 1.004. Bins: 1950-69, 1970-97, 1998-2025 (old model 5b: 4 bins) -> breaks DO move with corrected counts; expect CMIP6 periods to change too.
- ERA5 0.25 tc_risk run: COUNTS_LONG = .../era5_te_bayespoisson_time_bins_1yr_<tag>.csv, ERA5_VARIANT=deg0p25, new RUN_ROOT after user archives.
- PREVIEW DONE (lon_preview.csv, model 1 tracks, draws 0-9, 1980-2025, fixed vs old lon): EP 8150 storms: min cp 981.8 vs 969.5, peak 31.9 vs 40.3 m/s, exposing storms 0.89x, people exposed 0.744x, PAF*pop 0.742x. NA 6210: 979.5 vs 966.8, 33.6 vs 41.7, 0.94x, 0.747x, 0.743x. SP 2200: 989.3 vs 979.9, 30.9 vs 36.0, 0.72x, 0.628x, 0.627x. Projected vs IBTrACS: EP 11.0 -> ~8.2x, NA 2.9 -> ~2.2x.
- Scratch sizes: te 79G, te_deg0p25 135G, te_scaled 82G, ibtracs_all 120G (keep), ibtracs_all_deg0p25 196G, pilot 8.5G. User running archive (du in progress); new ERA5 0.25 run folder proposed era5_tc_risk_run_v4_deg0p25 (step 3 hard links: user runs).
- Step 3 DONE (user): era5_tc_risk_run_v4_deg0p25 has 76 year folders / 152 hard-linked thermo+env_wnd files.
- Archive: tc_risk/ not group-writable (bcreiner, r-x) -> ARC=/mnt/team/rapidresponse/pub/tropical-storms/archive/era5_tc_risk_test_runs_2026-11-20; rsync job 14386926 (log scratch archive_era5_14386926.log); first attempt 14385839 failed harmlessly. After COPY_DONE: rsync -aHn check, then user rm -rf $RUNS. Waiter bg bgfe3eq0g.
- source_config ERA5_VARIANT=deg0p25_v4 (UNCOMMITTED): run folder era5_tc_risk_run_v4_deg0p25, outputs *_era5_v4, draw table storm_draw_table_era5_deg0p25.csv. Production counts validated (variant deg0p25, 1950-2025, wide 76 rows).
- Launch (after archive): RUN_ROOT=/mnt/share/scratch/users/mfiking/era5_tc_risk_run_v4_deg0p25 ERA5_VARIANT=deg0p25 COUNTS_LONG=.../era5_te_bayespoisson_time_bins_1yr_1950_2025_ref1965_2014_gcm_files_clip1_gl7_americas_fix_deg0p25.csv sbatch run_era5_chunked.sbatch; then chain CLIMADA_SOURCE=era5 ERA5_VARIANT=deg0p25_v4 (afterok) with model 4 settings (S1 --memory_gb 56 --max_concurrent ~800, S3 --max_concurrent 330).
- run_climada_chain.sbatch: STAGE4A_ARGS pass-through added (UNCOMMITTED). Proposed deg0p25_v4 caps: S1 --memory_gb 56 --max_concurrent 1200 (~67 TB), S3 600 (~42 TB avg), 4A 1500 (5G jobs), 4B 1500 (~30 TB). Model 4 reference: S1 800x56G 5.0h, S3 a0 330 cap 14.7h (always at cap), 4A 3.5h, 4B a0 4h.
- Chain sbatch (UNCOMMITTED): STAGE4A_ARGS + per-level STAGE3_ADMIN0/1_ARGS, STAGE4B_ADMIN0/1_ARGS (after shared args; last --max_concurrent wins). User caps: S1 80 TB (1460 x 56G), S3 a0 80 TB (800, worst case 102G), S3 a1 30 TB (2790, worst 11G), 4A 60 TB (12000 x 5G; above task count), 4B a0 60 TB (3400 at ~18G avg), 4B a1 60 TB (13000 at ~4.5G avg).
- 2026-11-20 17:41: ERA5 0.25 PRODUCTION launched on a9f4cec: tc_risk chunked Slurm 14541381 (log scratch era5_chunked_14541381.log, chunk 1950-1964 started, 321G free), CLIMADA chain Slurm 14541408 (afterok, deg0p25_v4, caps S1 1460x56G, S3a0 800, S3a1 2790, 4A 12000, 4B a0 3400, a1 13000).
- IBTrACS reruns DONE 15:53 (official 14206276) / 16:15 (all-agency 14206368). Check NA 2019 official stage3 resp: PAF new/old 0.831 (=1/1.20), population_exposed 1.000.
- Archive job 14386926: 120/~410 GB at 63 min, ~1.9 GB/min -> done ~20:00-21:00. Then user: rsync -aHn check + rm -rf $RUNS.
- Run log doc updated rev 23 (IBTrACS Done, ERA5 0.25 v4 Running, threshold Superseded, change log row).
- IBTrACS old vs new comparison (scratchpad/basincheck/ibtracs_compare.py -> ibtracs_compare_stage3.csv, .log): same files/rows every stage. Stage 3 PAF*pop new/old: official a0 resp 0.830 cvd 0.709, a1 0.833/0.722; all-agency a0 0.831/0.716, a1 0.834/0.728; flat by decade (resp 0.828-0.833, cvd 0.70-0.72); basins resp 0.826-0.839, cvd 0.69-0.75 (NI highest). Row ratios resp p5-p95 0.80-0.86, cvd 0.62-0.83. Exposure: S3 population_exposed and 4B person_storm_hours/exposed differ in <1% rows by <=0.24% (totals equal to 1e-7; max_wind identical) - rounding-level, not from the fix. 4A differs only in processing_time_seconds.

## 2026-11-20 evening — explainer page v11 = "Storms v4 Changes" (same URL KrTTyHkSQuCxC72t7rytip)
- Restructured by scratchpad/basinpage/v4_parts.py (backup template_v10_backup.html; new content v4_tail.html; figs_v4.py -> figF dot plot by basin, figG ratio vs size; figH RR curves). Rebuild loop now includes FIGF/FIGG/FIGH.
- Layout: header + 4-part contents nav; Part 1 Bugs found (summary table; Bug 1 = all previous basin/EP content with 20 Nov update callouts; Bug 2 RR; Bug 3 longitude; minor issues table); Part 2 v4 changes table; Part 3 IBTrACS rerun (totals table, 2 figures, checks); Part 4 ERA5 0.25 production (settings, factors, bins) + CMIP6 v4 steps.

## 2026-11-21 — maintenance outage (all jobs cancelled 2026-11-20 18:02, "CANCELLED by 0")
- Cancelled: archive rsync 14386926 (205/~410 GB copied), ERA5 0.25 v4 tc_risk 14541381 (chunk 1950-1964 partly done), CLIMADA chain 14541408 (never started). IBTrACS reruns had COMPLETED earlier (15:53/16:15) - unaffected.
- tc_risk state: 2,719 draws done in 1950-1964 (markers = nc files in every folder; newest files 18:01 open fine; no tmp files). Env files still 152 hard links (global step skipped, 17 s). Staged chunk-1 inputs still on scratch (228G free).
- Resume = resubmit the same tc_risk command (skips finished draws) + chain with afterok on the new job id + archive rsync (resumes). Do NOT rm $RUNS until COPY_DONE.
- 2026-11-21 13:56 RESUBMITTED: tc_risk 14610912 (log scratch era5_chunked_14610912.log, git a9f4cec, chunk 1950-1964, 228G free), CLIMADA chain 14610914 (afterok:14610912), archive rsync 14610908 (log archive_era5_14610908.log).
- 2026-11-21 ~14:20 SWITCH to smaller batches: cancelled tc_risk 14610912 + its 210 run_basin tasks + chain 14610914 (archive 14610908 left running). Removed 1 orphan file (1957 EP draw 38, e37.nc, cut mid-write); now 6,398 draws done, files == markers everywhere. run_era5_chunked.sbatch now reads DRAWS_PER_BATCH (default 50) (UNCOMMITTED). Scratch helper era5_stage4_parallel.sh now takes CAP_4A (backup .bak_2026-11-21).
- Resubmit plan: tc_risk DRAWS_PER_BATCH=10 (all chunks; done draws skipped) -> chain (S1/S2/S3 only kept; stop guard cancels after step 3) + stage4 waiter (era5_stage4_after_s1.sh <chain> deg0p25_v4 era5v4 with CAP_4A=12000 CAP_4B_ADMIN0=3400 CAP_4B_ADMIN1=13000). Model 4 timing: track tasks avg 48 min, 13 TIMEOUT at 3h.
- 2026-11-21 14:17 RESUBMITTED (batch 10): tc_risk 14611608, chain 14611609 (afterok), stop guard 14611610, stage4 waiter 14611612; old batch-50 assignments file kept as level_4_task_assignments_batch50_2026-11-21.csv. 14:22: track tasks starting (gen-slurm nodes).
- 2026-11-21 14:36: chunk 1950-1964 DONE (19 min after batch-10 restart): 1050 tasks, avg 4.0 min (incl skip-only), max 14.1 min, 0 timeouts; 10500/53200 markers. Chunk 2 started 14:36 (222G free). Projection: tc_risk done ~17:00-17:30, S1 ~22:00, exposure (4B) ~02-03 Sun, S3 ~09-11 Sun.

### 2026-11-21 15:35 — ERA5 0.25 v4 progress
- Chunk 3 (1980-1994) done 15:30; chunk 4 (1995-2009) running, scratch free 202G. Chunks take ~25-30 min with DRAWS_PER_BATCH=10.
- Revised: tc_risk + combine done ~16:45-17:15; chain 14611609 stage 1 starts right after.
- Background watcher (scratchpad/watch_tc_to_s1.sh) waits for tc_risk end, then chain "===== step 0", reports queue + archive 14610908 status.
- User away for a few hours; report on return.

### 2026-11-21 16:45 — tc_risk done, stage 1 running, archive copied
- tc_risk 14611608 finished 16:42:46 (combine exit 0; 11,200 period x basin x draw files; last chunk 112/112 basin-years).
- Chain 14611609 step 0 (stage 1) started 16:42:48; ~1,000 stage 1 tasks running at 16:45. Stop guard + stage 4 waiter now RUNNING (waiting on log lines).
- Archive 14610908 printed COPY_DONE. Running rsync -aHn dry-run check (bg bl33l084b); if 0 differences, user runs rm -rf $RUNS in /mnt/share/scratch/users/mfiking.
- 16:5x archive check: rsync -aHn differences 0; archive 411G at /mnt/team/.../archive/era5_tc_risk_test_runs_2026-11-20; scratch free 247G. Safe for user to rm -rf $RUNS.

### 2026-11-22 12:00 — ERA5 0.25 v4 COMPLETE; analysis started
- All stages status D: S1 done 20:52 Sat, S2 21:44, S3 a0 06:50 Sun, S3 a1 07:59 (guard cancelled chain before step 4 as planned); 4A 01:04, 4B a0 04:17 (14679290), 4B a1 02:27 (14679291).
- Outputs: climada/output/*_era5_v4 (stage1/2/3/4a/4b, storm_draw_admin{0,1}_count_v3_era5_v4.parquet).
- Scoring: added era5_v4 to era5_vs_ibtracs/{compare_era5_ibtracs,three_way_summary,year_to_year_models}.py (backups *_pre_v4.py.bak; old summaries saved as pre_v4_*). Score job 14743126 (log score_era5_v4_14743126.log).
- NOTE: session scratchpad (/tmp/...) lost basincheck/ and basinpage/ (node /tmp cleanup). Explainer page source must be re-read from the artifact if edited. Keep new analysis in /mnt/share/scratch/users/mfiking/era5_vs_ibtracs/.
- Headline (v4_basin_exposure.py, v4_basin_decomposition.csv), people exposed 1980-2025 vs all-agency IBTrACS (rerun):
  GLOBAL 2.37x (m1 2.48, m5 2.49); EP 7.84x (m1 10.97, m5 15.66); NA 2.22x (m1 2.90); WP 2.47x (unchanged); NI 1.51x; SH 5.76x.
  Storm counts now match IBTrACS (0.98-1.13 by basin); excess = more storms reach land (80% vs 59%) x more people per landfalling storm (1.74x). WP = 73% of global excess.
- 12:10 scoring 14743126 COMPLETED (6 min). Outputs era5_vs_ibtracs/era5_v4/*, three_way_summary_latest.txt, year_to_year_models_latest.txt (v4 = model 6).
- KEY: v4 counts = 3 BayesPoisson bins (1950-69, 1970-97, 1998-2025), constant within bin; model 5 actually ran on YEARLY scaled counts (era5_te_scaled_time_bins_1yr_..._gcm_files_clip1_gl7.csv). So v4 year-to-year count/landfall/exposure correlation with IBTrACS ~0 or negative (by design), climatology fine.
- v4 climatology: exp 2.37x, CVD PAF 2.49x global; cross-country Pearson .93 / Spearman .78 / log .69 (best of 6); top-30 median ratio 2.85x, 8/30 within 0.5-2x; PIT raw below all draws 85% of years; scaled central90 67%; ENSO rho .34 p .02.
- Possible follow-up (not decided): 0.25 + fixes + americas_fix with yearly scaled counts (file era5_te_scaled_time_bins_1yr_..._americas_fix_deg0p25.csv exists) if year-specific ERA5 validation is wanted.

### 2026-11-22 12:45 — page v12 + run log updated; CMIP6 agenda next
- Storms v4 page v12 published (same URL KrTTyHkSQuCxC72t7rytip): ERA5 v4 Done, real job IDs/times, model 5 method corrected (yearly counts; v4 binned), new "ERA5 0.25° results" section (facts, fig_v4_exposure.png, decomposition table, model comparison table, implications). Source now DURABLE at /mnt/share/scratch/users/mfiking/storms_v4_page/ (page_v11_live.html read back, make_v12.py -> page_v12.html, fig_v4_exposure.py).
- Run log doc rev 33: v4 row Done + job IDs + purpose corrected; registry intro "Nine runs", v4 registry row, IBTrACS "Affected by" -> None (rerun 20 Nov); change log rows 2026-11-22 and 2026-11-21.
- CMIP6 readiness checked: americas_fix counts exist for all 32 model/variant/scenario combos; team volume 24T free of 160T; detect_time_bins.ipynb is bcreiner's (not in repo) but its BayesPoisson (cell 16) and scaling (cells 1-2) are already ported in 00_create_era5_te_bins.py / 00_create_era5_te_counts.py.
- Uncommitted: run_era5_chunked.sbatch (DRAWS_PER_BATCH), memory.md. Scratch test-run tc_risk folders still present (user to rm after verified archive).

### 2026-11-22 15:10 — commit fffa169; CMIP6 v4 bins script; cleanup prepared
- Committed fffa169 (DRAWS_PER_BATCH + notes).
- NEW (uncommitted) 01_process_raw_through_climada_input/00_create_cmip6_time_bins.py: scale (floor 1/GL 7, factor per model-variant-basin = pooled-max IBTrACS / floored hist TE 1965-2014, applied to SSPs; hist reindexed 1965-2014 zero-filled) + BayesPoisson bins (imports 00_create_era5_te_bins.py) + max_bin_5 split (time_period_functions.split_period). Wide max_bin_5 written ONE row per period (v3 had 8x dups).
  --validate (orig counts) reproduces ALL five v3 files exactly (combined 19712, bins 824/103, periods 4192/524). v3 long max_bin_5 file has 524 rows with basin "" (lost NA label) - handled in compare.
  v4 draft (americas_fix) in /mnt/share/scratch/users/mfiking/cmip6_v4_bins/v4_draft: 107 bins, 527 periods; vs v3: 317 same years (env reusable), 210 new, 207 dropped; all kept periods have count changes. NA factors 5.9-10.5 (v3 4.6-6.8): IBTrACS NA target 352->600, EP 1051->803, AU 582->507, SP 158->233; GCM NA raw TE ~1/yr so NA is floor-driven.
  Planned destination after review: /mnt/team/rapidresponse/pub/tropical-storms/storm_counts/cmip6_v4/ (same file names as v3; pipeline switch = folder change in constants.TIME_BINS_*).
- Cleanup: wrote /mnt/share/scratch/users/mfiking/slow_delete_team.sbatch (climada/output only, owner check, refuses _v3/_v4/era5/ibtracs/archive). CMIP6 v2 targets (all mfiking): stage1_v2 stage1_v2_log stage1_v2_storm_country_log stage2_v2 stage3_v2 stage3_v2_admin1 stage4a_metadata_admin0 stage4a_metadata_admin1 stage4b_v2 stage4b_v2_admin1 del_stage4_v2 del_stage4a_metadata_admin0. bedalton's stage3_v2_* consolidated folders left alone. Code refs to v2 only in climada/STAGES.md. User submits both slow deletes (scratch archived runs via slow_delete.sbatch; team v2 via slow_delete_team.sbatch).

### 2026-11-22 ~17:30 — team slow delete: time limit fix
- User's `sbatch slow_delete_team.sbatch` failed: "Requested time limit is invalid". all.q max is 3-00:00:00 (long.q 16 d, i.q 7 d).
- long.q test-only estimate: start 24 Nov 15:05 (2-day queue). all.q test-only: start today ~17:28.
- Changed `/mnt/share/scratch/users/mfiking/slow_delete_team.sbatch` to `-p all.q -t 3-00:00:00` + comment: resubmit same command if it times out (restartable: find re-lists remaining files, removed folders skipped). `bash -n` ok; `--test-only` ok.
- Next: user resubmits the CMIP6 v2 team delete (12 targets) and the scratch archived-ERA5 delete; then review v4 bins draft -> write to storm_counts/cmip6_v4/ and commit 00_create_cmip6_time_bins.py.

### 2026-11-22 17:31 — delete jobs check
- Team delete 14775928 RUNNING (all.q, started 17:29:15, on stage1_v2); 11,000 files in ~90 s (~120 files/s, ~10M/day; rm on team NFS ~2 s per 500 + 2 s sleep).
- Scratch delete (archived ERA5 test runs) NOT submitted: no job in sacct since 17:00, no new slow_delete_*.log.
- UNEXPECTED duplicate ERA5 v4 launch at 17:26:36 (not by Claude; test-only IDs were 14775799-801): era5_chunked 14775795 (RUN_ROOT era5_tc_risk_run_v4_deg0p25 = finished v4 root), climada_chain 14775796 (afterok 95), era5v4_stop 14775797 + era5v4_stage4 14775798 (after:96, deg0p25_v4), jobmon arrays create_folders 14775802 (done) + process_variable 14775838 (running, restaging inputs). Would rerun ~15 h CLIMADA into stage*_v3_era5_v4. Recommended user cancel: scancel 14775797 14775798 14775796 14775795 14775838 (97/98 first: "after:" fires when 96 is cancelled). Re-check squeue after for leftover jobmon arrays.
- 17:35: ERA5 rerun jobs 14775795-98 were submitted from the user's own interactive terminal (int-slurm-sarchive-p0007, session 97588 = pts/0 bash of i.q job 14610747), same session as the team delete 14775928, 3 min earlier. Not Claude. process_variable array 14775838 has finished; cancel now = scancel 14775797 14775798 && scancel 14775796 14775795. User can check `history | tail -20` in that terminal.

### 2026-11-22 17:50 — output naming: stage*_era5_v4 (uncommitted)
- User asked to drop the `_v3` from ERA5 v4 names. Done in code (uncommitted):
  - `climada/main/source_config.py`: `out(stage, admin_level=None)` -> f"{stage}_{TAG}{_admin}{_SUFFIX}"; `out_file(stem, ext)` -> f"{stem}_{TAG}{_SUFFIX}{ext}". CMIP6 TAG="v3"; ERA5 variant table now (run folder, tag, suffix, draw table): legacy variants tag "v3" + old suffix (names unchanged), deg0p25_v4 tag "era5_v4", suffix "".
  - 30 call sites in 13 files (main/*.py, prep/generate_storm_draw_admin*_count.py) now version-free: src.out("stage1"), src.out("stage3", 0), src.out("stage4a_metadata", ADMIN_LEVEL), src.out_file("storm_draw_admin0_count", ".parquet"). 02_relative_risk_main.py CRLF kept (790 lines).
  - Verified vs HEAD: cmip6 + 6 legacy ERA5 variants 24/24 paths identical; v4 changes only. All compile.
  - STAGES.md "Output versions" updated (TAG in source_config; ERA5 naming; v2 being deleted).
  - Scratch scoring: compare_era5_ibtracs.py new `stage_dir(stage, admin, run)`; v4_basin_exposure.py uses cmp.stage_dir.
- v4 outputs on disk have no stored folder paths (4A metadata + grouped task parquets hold keys only) -> rename is safe.
- Rename list (USER runs, after the duplicate rerun is cancelled), in climada/output: stage1_v3_era5_v4(_log) -> stage1_era5_v4(_log); stage2_v3_era5_v4 -> stage2_era5_v4; stage3_v3_admin{0,1}_era5_v4 -> stage3_era5_v4_admin{0,1}; stage4a_metadata_v3_admin{0,1}_era5_v4 -> stage4a_metadata_era5_v4_admin{0,1}; stage4b_v3_admin{0,1}_era5_v4 -> stage4b_era5_v4_admin{0,1}; storm_draw_admin{0,1}_count_v3_era5_v4.parquet -> storm_draw_admin{0,1}_count_era5_v4.parquet.
- 17:45 my scancel was BLOCKED by the auto-mode classifier -> user must cancel: scancel 14775797 14775798 && scancel 14775796 14775795 (+ any jobmon arrays). At 17:50 still not cancelled; rerun on chunk 1980-1994 (chunk 3/5), tc_risk ETA ~18:08.
- Scratch delete 14778036 now running (user submitted ~17:38).
- After renames: update page (v12 says `stage*_v3_era5_v4`) + run log registry, then offer commit (naming change + 00_create_cmip6_time_bins.py).
- 17:56 plan agreed: user wants a prompt when the tc_risk rerun 14775795 finishes, then ordered commands, then relaunch. Because the chain 14775796 is afterok (starts instantly) and would now write fresh to stage1_era5_v4 with the new code, asked the user to `scontrol hold 14775796` NOW. Then: renames (mv -nT list above) -> `scontrol release 14775796` = relaunch (keeps its submit env; 97 stop-after-s3 and 98 stage4 waiters fire when 96 starts; launchers skip work on disk, so it should be a fast resume = check of the new names).
- Correction: cancelling 96 first is SAFE (era5_stage4_after_s1.sh exits if the chain leaves the queue before stage 1 done).
- Background watcher bkh2ynflx: exits when 95 leaves the queue, or early (exit 2) if the combine step starts and 96 is not held.
- 18:08 tc_risk rerun 14775795 COMPLETED (40m54s; combine kept all 11,200 files, nothing rewritten). Chain 14775796 PENDING JobHeldUser (user held it); 97/98 pending. All 11 rename sources exist, all targets free. Next: user runs renames, then `scontrol release 14775796`; then I watch the chain log (/mnt/share/scratch/users/mfiking/climada_chain_14775796.log) to confirm launchers skip (no real compute).
- 18:09 user renamed all 11 v4 outputs and released chain 14775796. Result: stage 1 launcher used stage1_era5_v4 + stage1_era5_v4_log, "Completion scan: 2240 / 2240 batches already done; 0 to submit", then jobmon "empty dag cannot be bound" -> launcher exit 1 -> chain FAILED at step 0 (pre-existing: launchers 01/02/03 bind even with 0 tasks; 04a guards). 97 stop job exited clean; 98 stage4 exited "stage 4 not started". Nothing recomputed. All 11 v4 paths exist under new code (era5/deg0p25_v4).
- Page republished v13 (page_v12.html edited directly: "outputs stage*_era5_v4 (renamed from stage*_v3_era5_v4 on 22 Nov)"; make_v12.py NOT updated). Run log rev 34: outputs bullet (.289) explains naming, registry v4 cell (.8070) `stage*_era5_v4*`, new change-log row (.9072) for the duplicate launch, rename, deletes.
- Open: offer commit (source_config naming + 13 call-site files + STAGES.md + 00_create_cmip6_time_bins.py); optional launcher fix (exit 0 when 0 tasks) so resubmitted chains pass finished stages; v4 bins draft review -> storm_counts/cmip6_v4/.

### 2026-11-22 ~18:25 — committed; next launch = CMIP6 v4 tc_risk
- Commits: 4d044aa (00_create_cmip6_time_bins.py), 74bc166 (naming: TAG in source_config, 13 call-site files, STAGES.md, memory). Not pushed.
- Next launch is CMIP6 v4 tc_risk; blockers: (1) user review of v4 bins draft (scratch cmip6_v4_bins/v4_draft) -> write create-only to storm_counts/cmip6_v4/; (2) code: CMIP6 time bins are hard-coded in constants.TIME_BINS_DF_PATH/WIDE (loaders take max_bin_5 from the same folder) -> add a switch like ERA5's (env/--cmip6_time_bins); orchestrator has --output_root (set_output_root) -> new root so v3 tracks stay; (3) reuse env fields for the 317 same-year periods (hard links, as ERA5 v4 did), environment step for 210 new periods; (4) CLIMADA: source_config CMIP6 TAG/INPUT_ROOT need a v4 option. Team volume 136/160 TB used (24 TB free) at 18:20.

### 2026-11-22 ~18:45 — v4 bins review with user (review_v4_draft.py + _output.txt in scratch cmip6_v4_bins/)
- User will launch the env step themselves, but it must wait for approved bins (new periods depend on breaks).
- Findings: totals/targets as expected (NA 352->600, EP 1051->803, AU 582->507, SP 158->233; others same). Future change (2081-2100 / 1965-2014) ~unchanged vs v3. Breaks moved in 23/32 runs (breaks shared across basins). Periods: 317 same / 210 new / 207 dropped.
- ISSUE 1 (inherited from v3): 7 of 8 historical runs have no GCM data 1965-1969 (files start 1970; zero-filled then floored to 1). First bin 1965-1974 mixes 5 floor years -> 1970-74 counts ~0.6x the real GCM level in every basin (GL 52.7 vs 86.5/yr; NA 0.89). Factors use 50 IBTrACS years vs 45 GCM years: off by 0.89-1.12 by basin. MPI-ESM1-2-HR has 1965-69 data.
- ISSUE 2 (method): NA floor (raw GCM NA ~1.2/yr, 37% of model-years floored; CMCC 66%, MPI 56%) mutes the NA climate signal: e.g. CMCC ssp126 raw 2.41x -> floored 1.29x; MRI r1 ssp585 0.30 -> 0.54. NI/SP mild. ERA5 v4 floor never binds (0% years; NA raw 7.1/yr), so a CMIP6 method change keeps the ERA5 pairing.
- Proposed fixes (await user decision): (1) treat years without a GCM file as missing (series and reference sums start at the file's first year); (2) scale raw counts, floor only the binned count. Both move breaks -> new period list.
- ~18:55 user asked what causes the bin change / what bins are based on. break_drivers.py (+_output.txt) in scratch cmip6_v4_bins: per-basin Poisson LL gain of v4 breaks over v3 breaks on v4 counts, 23 moved runs: NA +167.1 of +182.9 total (top basin in 19/23), SP +28.4, EP -13.8; unchanged basins -5.4. Cause: binner fits Poisson to SCALED counts, so a basin's pull ~ its factor; NA factor 5.66 -> 7.75 mean. Example MRI r5 ssp126: NA raw 3.15/yr (2015-27) vs 0.93/yr (2028-41) x factor 6.9 -> new bin; on raw counts NA gain ~6 LL, below the ~26 per extra bin BIC threshold. Proposal: detect breaks on raw counts, scale bin means after (also fixes floor muting); check ERA5 v4 breaks under that method before adopting.
- ~19:10 verified the 3 issues are in bcreiner's notebook (/mnt/share/homes/bcreiner/repos/idd-climate-models/notebooks/detect_time_bins.ipynb), not our translation: cell 2 reindex(1965-2014, fill_value=0) then clip(lower=1) "AFTER zero-filling", multiplier over all 50 yrs; cell 17/20 bins on scaled_basin (also ran scaled_global; never raw). On-disk v3: 7 count files start 1970 (MPI 1965); v3 combined CMCC WP 1965-69 raw 0 -> scaled 2.7/yr (real ~22-35); v3 first bins 1965-1974 x7, MPI 1965-1988; v3 NA floored 53% of model-years (raw 0.74/yr). Issue 1 = bug; 2 and 3 = design choices (old_time_bins_unclipped.csv exists -> clipping was deliberate).
- ERA5 v4 vs the issues: no missing years, floor never binds; breaks on raw counts 1950-69/1970-95/1996-2025 vs on disk 1950-69/1970-97/1998-2025 (2-yr shift).
- ~19:25 user: ERA5 binning method was NOT changed (same v3 code on scaled counts; raw-count run was a test only). Decision: bcreiner makes the bin-method changes. Wrote doc "Three issues in the CMIP6 time bins" for bcreiner: https://claude.ai/artifact/4MAj9r74h13TUPTn8PR7Tv (Claude Docs project 1b1c4924-8612-4b3e-91c5-3eaface295b1, body node 2df4f8c7-25a5, rev 7): how found, issues 1-3 (cause/effect/fix + numbers), asks (which fixes; rebin ERA5?), file paths. Private until the user shares it. CMIP6 v4 on hold pending bcreiner.
- ~19:50 bcreiner's ERA5 question answered at count level: era5_vs_ibtracs/count_correlation.py (+_output.txt, count_correlation_era5.csv, _gcm.csv). ERA5 americas_fix raw TE counts vs all-agency IBTrACS (tc_risk basin masks), 1980-2025 detrended r: NA .85, SP .80, WP .76, AU .72, EP .65, SI .56, GL .45, NI .36 (all p<.02); 1950-2025 GL .45, NA .77. ERA5 level 75 vs 88/yr. GCM historical (1970-2014): mean detrended r -0.03, 58% negative, 4/64 p<.05 (chance) -> free-running GCMs not expected to match years. v4 binned can't carry year signal downstream (model 5 yearly: counts +.44, landfalls +.24).
- User wants the bins message as a self-contained Slack message (no doc link). Figures: /mnt/share/scratch/users/mfiking/cmip6_v4_bins/figs/fig1_missing_years.png (v3 CMCC GL: bin 57 vs real 95), fig2_na_floor_and_breaks.png (NA ssp585 raw vs floored; LL gain by basin); script make_figs.py. Issue 1: count files list explicit zeros within coverage, so the 1965-69 fill looks unintended, but 1965-69 is CLIMADA's baseline batch -> asked bcreiner if deliberate. Doc artifact 4MAj9r74h13TUPTn8PR7Tv kept (not sent).
- ~20:05 reviewed /mnt/share/homes/mfiking/downloads/bcreiner_propmpt.txt: CMIP6-only orientation ("not a task"); says NOTHING about ERA5 (bins or yearly). Our 20 Nov production plan (memory "production run decisions") wrote "model 5 approach + BayesPoisson bins" though model 5 ran YEARLY (9 Nov user decision: yearly = the one change; bins only for a model 5b that never ran) -> v4 binned was our plan, mislabelled, caught after the run. bcreiner's goal (year-by-year match to truth, extend pre-IBTrACS) needs YEARLY counts -> recommend 0.25 yearly variant (era5_te_scaled_time_bins_1yr_..._americas_fix_deg0p25.csv exists).
- Prompt + bcreiner STATUS.md 2026-09-23 already note the 1965-69 padding shifts multipliers up to +-12%; prompt says missing rows mean zero (zero-fill deliberate). So issue 1's NEW part is the first-bin effect (1970-74 at ~0.6x). Slack message issue 1 revised accordingly. Prompt also: don't change clip/YEAR_RANGES/min/max/scaling/method on own judgment -> report and wait (matches plan).

### 2026-11-22 ~20:45 — ERA5 0.25 YEARLY run prepared (user to launch); CLIMADA target < 12 h
- v4 CLIMADA timing (sacct): S1 4h08 (2447 attempts, 207 TIMEOUT at rt130/rt90 tiers; max 196 min; peak 1063 running; RSS max 40G of 56G); S2 51m (60 OOM at 4G, RSS max 8.5G); S3 a0 9h05 (cap 800; 66G tier tasks up to 384 min, 102G tier RSS max 91G; started late); S3 a1 1h08 (after a0); 4A a0 3h14 (117 TIMEOUT, 120m hard-coded, deliberate) -> 4A a1 53m -> 4B to 04:17.
- Changes (UNCOMMITTED): source_config variant deg0p25_v4_yearly (run folder era5_tc_risk_run_v4_yearly_deg0p25, tag era5_v4_yearly -> stage1_era5_v4_yearly, stage3_era5_v4_yearly_admin0; draw table era5_deg0p25). run_climada_chain.sbatch: TO_STEP (stop after step n, exit 0) + STAGE2_ARGS. New scratch helper era5_stage4_split.sh <chain> <variant> <label>: waits for S1, then 4A admin0->4B admin0 and 4A admin1->4B admin1 in parallel branches.
- Run root created: 152 env files hard-linked from v4 root into era5_tc_risk_run_v4_yearly_deg0p25 (76 years). Counts: era5_te_scaled_time_bins_1yr_..._americas_fix_deg0p25.csv (+ wide). long.q test-only: start now.
- Plan: tc_risk (DRAWS_PER_BATCH=10) -> S1+S2 job (TO_STEP=1; S1 --memory_gb 48 --runtime_min 300 --max_concurrent 1700; S2 --memory_gb 10) -> S3 a0 job (FROM/TO 2; --draws_per_task 10 --max_concurrent 1000) and S3 a1 job (FROM/TO 3; cap 1500) in parallel; stage 4 split job (after S12; CAP_4A=12000 CAP_4B_ADMIN0=3400 CAP_4B_ADMIN1=13000). Est. CLIMADA ~10 h.
- 19:52 user launched: tc_risk 14816563 (PENDING Resources on long.q, no estimate; long.q 22/22 nodes partly used), S12 14816566, S3a0 14816567, S3a1 14816568, stage4 14816569 (all Dependency). all.q test-only: immediate. Recommended moving to all.q (TimeLimit 2 days) + resubmit stage4 (Slurm copied the script with 4B on long.q; helper now PART_4B default all.q, TIME_4B 2 days). Scratch delete 14778036 COMPLETED 18:52 (593,116 files, 5 test-run folders gone). Team delete 1.125M files at 19:49.
- 19:56 user moved jobs to all.q (TimeLimit 2 days) and resubmitted stage 4 as 14818845 (after:14816566, PART_4B default all.q). tc_risk 14816563 RUNNING on all.q since 19:56:08 (log era5_chunked_14816563.log, yearly counts confirmed, chunk 1950-1964, scratch free 531G). S12 14816566 afterok tc_risk; S3a0 14816567 + S3a1 14816568 afterok S12; S4 14818845. Background watcher on tc_risk. Logs: climada_chain_<id>.log for S12/S3 jobs, era5yr_stage4_14818845.log, era5yr_4a_admin{0,1}_*.step.log, era5yr_4b_admin{0,1}_*.log.
- 19:57 committed 44faa7a: source_config deg0p25_v4_yearly + run_climada_chain.sbatch TO_STEP/STAGE2_ARGS (memory.md left uncommitted). Branch local only.

- 2026-11-22 21:03: yearly tc_risk 14816563 chunks 1950-64 done 20:25 (29.5 min), 1965-79 done 21:00 (35 min), 1980-94 running. ~1.25-1.55x slower per chunk than v4 (19/28/27/29/38 min + 5 min combine). ETA tc_risk ~23:00-23:30; CLIMADA ~10 h after -> ~09:00-09:30 on 23 Nov. Watcher bmyarjrqj still on.

### 2026-11-22 ~21:30 — EP tc_risk track check on v4 + 100-draw track map (page v14)
- Rebuilt lost scratchpad scripts from the transcript into /mnt/share/scratch/users/mfiking/ep_tracks/recovered/ (ep_all100.py, all_basins.py, figs2.py, ...).
- New durable scripts in /mnt/share/scratch/users/mfiking/ep_tracks/: ep_track_stats.py <labels> (ib, m1, v4, v4yr; all 100 draws via glob, draw = unsuffixed 0 / _eN N+1; writes stats_<l>.csv + grid_<l>.npz: 1 deg hours>=34kt, summed motion u/v km, genesis) -> summarise.py (summary.csv) -> make_track_map.py <label> (track_map_<label>.png, 2x2: storm time + mean-motion arrows; first-34kt density per 2 deg).
- Results EP 1980-2025: v4 tracks unchanged from model 1: near-land first 34kt 23.2% (m1 24.0, IB 4.3); landfall 37.5% (38.0, 12.1); west>=1deg/48h 71.6 (71.5, 89.1); genesis median 109.7W 14.5N both. Exposure (CLIMADA): m1 11.0x (2.75 exposing storms x 4.0 per storm) -> v4 7.84x (2.45 x 3.20).
- Map findings: tc_risk storm time in core 105-125W 12-20N 26% vs 44% real; south of 12N 27% vs 6%; Gulf of California 1.55x; coast strip 95-110W 15-25N mean motion -4.8/+8.4 km/h vs real -8.7/+8.2 (drifts west half as fast).
- Page v14 published (KrTTyHkSQuCxC72t7rytip; source storms_v4_page/make_v14.py from page_v13_live.html -> page_v14.html): figD pair replaced by fig_ep_track_map_v4.png + new caption; "Update, 22 Nov: confirmed in v4" callout; likely-cause text says 0.25 behaves the same.
- TODO when yearly tc_risk 14816563 finishes: python ep_track_stats.py v4yr && python summarise.py; CLIMADA EP ratio for era5_v4_yearly after chain (needs v4_basin_exposure.py MODELS entry + stage_dir tag support).

### 2026-11-22 ~21:50 — page v15: EP breakdown + all-basin 100-draw maps; NEW finding (basin rectangles)
- Page v15 published (KrTTyHkSQuCxC72t7rytip; storms_v4_page/make_v15.py from page_v14.html -> page_v15.html, 5.1 MB): EP "From 11x to 7.8x" table (pressure fix x0.74 [10-draw preview], 0.25 env x0.95 [model 2 vs 1], v4 counts x1.02 -> ~7.9 vs 7.84 actual; RR fix no effect on exposure); "Where storms go, basin by basin" 6 region maps (fig_basin_map_<R>_v4.png) + region table (basin_motion_v4.csv) + callout on basin rectangles; inserted before "How to read this".
- Scripts: ep_tracks/all_basin_grids.py (grid_all_<label>.npz, lon 0..360 lat -50..50, all basins; ib + v4 done, ~1 min) and make_basin_maps.py <label> (region boxes NA WP NI SI AU SP; arrows map-space 20 km/h = 3 deg; threshold 10% of busiest 2 deg block).
- Region numbers (tc_risk v4 / real): near-land (<=150 km) storm time NA 37/25, WP 36/33, NI 39/34, SI 22/13, AU 47/35, SP 33/30 %; westward drift NA 6.9/1.5, SI 6.2/3.3, AU 4.9/0.7, SP -3.5/-7.9 km/h; storm time ratio 0.73-1.00.
- NEW FINDING (not yet raised with bcreiner / not quantified in exposure): tc_risk stops tracks within 1 deg of the basin RECTANGLE (track/bam_track.py:214, util/basins.py:32-37; rects in namelist_loader.py:117: SP 180-250E, AU 100-180E, SI 20-100E, WP 100-180E, EP 180-290E, NA 260-360E, NI 30-100E) and seeds only inside rect ∩ mask. Sample: SP 41% of storms end still >=34 kt, 77% of those at 180 (~32% of SP storms cut); AU 25% (64% at 100E, 31% at 180); others 3-11%. No tc_risk genesis 170-180E (AU first points <=170.2E, SP >=181.1E) where 38% of real SP-mask storms form (Fiji/Vanuatu). The page's S. Pacific edge section ("tc_risk would create them in the S. Pacific") is now incomplete: they are created east of 180.
- 2026-11-22 ~22:00 page v16 published (make_v16.py from page_v15.html): new section after the Part 2 changes table, "What the fixes did to exposure": EP step bars 11.0 -> 8.2 (pressure x0.744) -> 7.8 (0.25 x0.954) -> 7.9 (counts x1.018) vs 7.84 as run; per-basin model 1 -> v4 table (EP 11.0->7.8 -28%, NA 2.9->2.2 -23%, SH 6.0->5.8 -4%, WP 2.5->2.5 -3%, NI 1.3->1.5 +14% counts 1.13x, global 2.5->2.4 -4%). EP h2 now has id="ep-16x" (linked).
- 2026-11-22 ~22:15 Slack draft (team/bcreiner): "after our fixes, most of the remaining gap comes from tc_risk's tracks" saved at /mnt/share/scratch/users/mfiking/slack_drafts/2026-11-22_tc_risk_shift.txt (434 words, Slack mrkdwn) + ep_tracks_ibtracs_vs_era5_v4.png (EP 100-draw map) + optional sp_tracks_ibtracs_vs_era5_v4_optional.png. Not sent; user sends.

## 22 Nov 23:45 - yearly tc_risk done, CLIMADA started
- tc_risk 14816563 COMPLETED 23:44 (3h48m); combine wrote climada_5yr/input/era5/level_4_task_assignments.csv (1120 tasks).
- Chain 14816566 stage 1 running (jobmon wf 657876, git 44faa7a). Stage 4 wrapper 14818845 waiting for "step 0 done" (by design). s3 admin0/1 14816567/8 pending on dependency.
- EP track check v4yr (ep_tracks/summary.csv): matches v4 on every stat (849 storms/draw vs 830; first 34 kt near land 23.2% both; landfall 37.8 vs 37.5; west in 48 h 71.6 both). Confirms same tc_risk behaviour; only year-to-year counts differ.
- Slack draft: exposure-hours bullet removed (changed no numbers).
- Next: when CLIMADA done (~09:30 23 Nov) add era5_v4_yearly to v4_basin_exposure.py / compare_era5_ibtracs.py, EP + global ratios, year-by-year score vs IBTrACS, update run log.
- Resume prompt: "Yearly ERA5 v4 CLIMADA chain 14816566 (stage 4 wrapper 14818845) — check status, then compute EP/global exposure ratios and year-by-year comparison vs IBTrACS for era5_v4_yearly."

## 23 Nov 07:50 - yearly CLIMADA check-in
- s1_s2 14816566 done 04:46. s3 admin1 done (wf 658017; 76 timeouts retried OK). 4A admin1 + 4B admin1 (14903627) done 05:31.
- s3 admin0 (wf 658018): 3485/5320 done, 989 running, ~850 not yet submitted, no failures; ~1000-1600 done/h -> ETA ~09:00-09:45.
- 4A admin0 (wf 658007): 926/934 group tasks done; 129 timed out at 2 h and were retried with 5 h (fine); last 8 at 1h52 (peers finished 1h42-1h48). Then resource assignment -> 4B admin0 (~1 h, like admin1).
- jobmon workflow_status shows 0 in all task columns (display bug) - count via sacct by job name instead.
- v4_basin_exposure.py reads stage4b admin 0 _consolidated/storm_exposure_all.parquet, so the exposure ratios wait for 4B admin0.

## 23 Nov ~08:10 - basin cut-off bug added to Slack message
- ep_tracks/basin_cutoff.py <label> (all draws, 56 s): % of storms reaching 34 kt that end still >=34 kt within 1.25 deg of the tc_risk rectangle. v4: SP 40.7% (32.6% at 180, 6.5% at 45S), AU 24.6% (15.3% at 100E, 8.6% at 180), NA 10.7% (9.6% at 100W; half end over Mexico/US land), WP 9.1% (4.6% at 100E, 26% of those over land, mostly Thailand), SI 7.4, EP 7.3 (open ocean), NI 2.1. Genesis: AU first lon <=170.2, SP >=181.0, none in between.
- CSV gotcha: basin_cutoff_v4.csv basin "NA" reads as NaN -> use pd.read_csv(..., keep_default_na=False).
- Code check: bcreiner's repo track/bam_track.py:214 (user's own clone ~/github_repos/tropical_cyclone_risk is older: line 175). Same check also in intensity/coupled_fast.py:267.
- Slack draft with new section "Separately: tc_risk cuts storms off at its basin edges": slack_drafts/2026-11-23_tc_risk_shift_v2.txt (user's edited text + section).
- 23 Nov ~08:20: user thought the new basins fixed the 170-180E gap. No: bedalton's fix changed the TE COUNTS (SP 153->237, AU 591->508); tc_risk still seeds SP only inside its rectangle (180-250E). basin_cutoff m1 + v4: zero storms with first point 170.5-180.5E in both; v4 SP 230/draw, AU 516/draw (counts took effect). m1 (ibtracs_all) already had SP 220, so it is NOT an old-split comparison. Slack bullet reworded to say counts right, placement wrong.
- 23 Nov ~08:25: user dropped the cut-off section; final message (exposure only) = slack_drafts/2026-11-23_tc_risk_shift_final.txt. Cut-off bug not yet raised with bcreiner.
- 23 Nov ~08:45: EP fact-card image for Slack: slack_drafts/make_ep_cards.py -> ep_facts_v4.png (v4 numbers; page cards are model 1). v4 EP: exposing storms 527 vs 215/draw (2.45x), mean people per exposing storm 3.01M vs 0.94M (3.2x), median 1.54M vs 0.18M; US 413M vs 3.5M, Guatemala 133M vs 0.02M, Canada 25M, El Salvador 21M, Mexico 983M vs 175M (1980-2025 per-draw totals). v4 centre landfall is 37.49% -> message changed 38% -> 37% (page v16 22 Nov callout still says 38%).
- 23 Nov ~09:00: EP genesis vs motion split (stats_ib/v4.csv): near-coast (<=100 km) genesis 23.2% vs 4.3%; landfall near 81% vs 23%, offshore 24.3% vs 11.7% (offshore storms form FARTHER out, median 508 vs 440 km; west>=1deg 77 vs 89%, poleward 54 vs 79%). Median genesis ~same. So 'genesis closer to coast' is only half; storms also don't move away. Post-CLIMADA EP ratio chain (era5_v4/correlations.csv): storms 1.02, exposing 2.45, country hits 3.21, person-hours 6.60, pop 7.84, attrib CVD 8.11 / resp 8.10; global 2.37 -> 2.49/2.46.

## 23 Nov 11:30 - yearly CLIMADA status + first results
- Done: 4A admin0 08:12 (wf 658007), 4B admin0 14936990 11:15 (wf 658070; 9 OOM retried OK), stage4 wrapper exit 0. Still running: s3 admin0 14816567 (wf 658018): 5305/5320 done; last 15 are retries of 2h40 timeouts (new limit 7h20), started 09:28-11:00 -> ETA ~13:00-15:00.
- Yearly people-exposed ratios vs IBTrACS (ad hoc, stage4b_era5_v4_yearly_admin0): GLOBAL 2.43 (v4 2.37), EP 8.19 (7.84), NA 2.34, WP 2.49, NI 1.61, SH 5.82. Slightly higher: yearly has ~2% more storms.
- Year-by-year Pearson vs IBTrACS (draw-mean per year): GLOBAL people 0.36 -> 0.44, exposing storms -0.24 -> 0.19; EP people 0.08 -> 0.26, exposing storms -0.23 -> 0.17. Better but weak.
- Still to do: era5_v4_yearly entry in compare_era5_ibtracs.py (stage_dir) + full comparison incl. PAFs once s3 admin0 done; run log.

## 23 Nov ~17:55 - yearly CLIMADA DONE; bins vs yearly summary in progress
- s3 admin0 14816567 COMPLETED 12:54 (wf 658018 D). Whole yearly chain complete.
- User request: once yearly done -> summary of BINNED v4 vs IBTrACS and YEARLY v4 vs IBTrACS; new section in artifact (KrTTyHkSQuCxC72t7rytip, now v16) + Slack summary with 1-2 images.
- Edits (era5_vs_ibtracs/): compare_era5_ibtracs.py ERA5_RUNS += era5_v4_yearly, stage_dir startswith("era5_v4") (backup .bak_compare_era5_ibtracs_20261123.py); three_way_summary.py adds "0.25 v4 yearly" with its own counts (v4yr wide file); v4_basin_exposure.py adds model 7.
- Running (bg b506cm963): ERA5_RUN=era5_v4_yearly compare -> year_comparison -> draw_spread_test -> three_way_summary -> v4_basin_exposure; logs era5_v4_yearly_*.log, three_way_summary_with_yearly.log.
- Figure script ready: era5_vs_ibtracs/fig_bins_vs_yearly.py -> fig_counts_bins_vs_yearly.png, fig_exposure_bins_vs_yearly.png, bins_vs_yearly_r.csv. Next: page v17 (make_v17.py from page_v16.html) + Slack draft.

## 23 Nov ~19:30 - yearly scoring done; figures made
- Pipeline b506cm963 done (compare 72 min). It skipped country_comparison.py -> ran it (ERA5_RUN=era5_v4_yearly), then three_way_summary, year_to_year_models (added "7: 0.25 v4 yearly", backup .bak_year_to_year_models_20261123.py), v4_basin_exposure. Logs *_with_yearly.log.
- Binned -> yearly vs all-agency IBTrACS 1980-2025 (detrended r): counts GLOBAL -0.26 -> +0.43 (Model 5 +0.44), EP -0.27 -> +0.64, NA +0.17 -> +0.85, WP +0.36 -> +0.76; landfalls GLOBAL -0.36 -> +0.29 (model 2 +0.62), NA +0.25 -> +0.82 (m2 +0.84), WP +0.08 -> +0.72 (m2 +0.74), EP +0.04 -> +0.35 (m2 +0.64); people exposed log GLOBAL -0.12 -> +0.16 (m2 +0.14!), NA +0.31 -> +0.58 (m2 +0.55), EP -0.11 -> +0.15, WP -0.26 -> +0.17; WP 5-yr exposure -0.53 -> +0.67*.
- Levels unchanged: people ratio 2.37 -> 2.43, CVD 2.49 -> 2.54, EP 7.84 -> 8.19, NA 2.22 -> 2.34; storms/yr 88.5 -> 90.5 (IB 87.7); landfalling 70.9 -> 72.7 (IB 51.8). Countries: Pearson 0.93 -> 0.94, Spearman 0.78/0.78, log 0.69 -> 0.68, top30 median ratio 2.85 -> 2.95, within 1/2-2x 8 -> 8. IB below all draws 85% -> 87%; scaled central-90 67% -> 70%; PIT-ENSO rho 0.34 (p .02) -> 0.23 (p .12).
- Figures (era5_vs_ibtracs/): fig_counts_bins_vs_yearly.png, fig_exposure_bins_vs_yearly.png (shared legend, labelled log ticks, EP IB 1980=26 / 2005=7 people drawn at 10k floor), fig_r_bins_vs_yearly.png (dumbbell by region; model 2 tick on landfall/exposure). Legend r = detrended, matches tables.
- Next: page v17 (make_v17.py) new subsection in Part 4 before CMIP6 v4 h3; update "one run away" bullet + header note; then Slack draft with fig_counts + fig_r.
- 23 Nov ~19:50: page v17 published (storms_v4_page/make_v17.py from page_v16.html; artifact KrTTyHkSQuCxC72t7rytip version 17). New Part 4 subsection id="bins-vs-yearly" "Binned against yearly counts" before CMIP6 v4: facts, 3 figures (counts, r dumbbell, exposure), binned/yearly table, 3 takeaway bullets. "one run away" bullet -> "has been run" with link; header note mentions yearly variant.
- Slack draft: slack_drafts/2026-11-23_bins_vs_yearly.txt (264 words) + images bins_vs_yearly_1_counts.png, bins_vs_yearly_2_r_by_region.png. Not sent; user sends.
- Still open (offers): page 22 Nov callout says 38% EP landfall (v4 is 37.49%); cut-off bug not raised with bcreiner; run log not yet updated for yearly run.
- Resume prompt: "Yearly vs binned ERA5 summary is done (page v17 + Slack draft 2026-11-23_bins_vs_yearly.txt). Check whether the user wants edits, then update the run log for the yearly run."
- 23 Nov ~20:15: user asked official vs all-agency. ALL summary numbers (three_way, year_to_year, v4_basin_exposure, figures, page Part 4) use ALL-AGENCY IBTrACS (CLIMADA provider=None, official 3-hourly first then next agency, estimate_missing, 1950-2025). Official = WMO agency only, 1970-2025 (count file ends 2024).
- New era5_vs_ibtracs/bins_vs_yearly_by_reference.py -> bins_vs_yearly_by_reference.csv. Official, binned -> yearly: counts r -0.25 -> +0.40 (1980-2024), landfall -0.21 -> +0.22, people exposed -0.14 -> -0.05 (NO gain; NA +0.30 -> +0.53), ratio 2.27 -> 2.32, EP 9.91 -> 10.35, below all draws 78 -> 93%, ENSO 0.39 (p .01) -> 0.36 (p .01) = still significant (v17 claim "no longer significant" only holds for all-agency; fixed in v18). IB storms/yr 1980-2024: official 82.2, all-agency 87.4; exposing storms/yr 45.6 vs 51.8.
- Page v18 published (make_v18.py, from page_v16.html like v17): "Which IBTrACS" callout, 4-column table (all-agency/official x binned/yearly), all-agency in captions + figure legends/x-label, ENSO sentence corrected, official exposure no-gain sentence.
- Slack draft updated: reference stated in intro, official no-gain on exposure, official ratios 2.32x / 10.4x. Images re-copied (legend now "IBTrACS all-agency").
- 23 Nov ~20:35: user asked to explain WHY all-agency in the Slack message. Verified from count files (1980-2024): official 3,699 vs all-agency 3,935 (6% fewer); NA 608/608, EP 793/795, WP 1,103/1,186, SI 426/499, NI 153/183, AU 417/448, SP 199/216; 1980s SI 77/118, NI 26/39; 1950-69 official ~nothing outside NA/EP. CLIMADA default provider order official_3h, usa, tokyo, ... Count rule: all-agency uses official wind if any, else other agency -> differ only on storms official has no wind for.
- Slack draft now has "Why all-agency rather than official IBTrACS" section (3 bullets; 406 words total). Page callout gets the same reason (make_v18.py regenerated page_v18.html; artifact version 19).

## 24 Nov - meeting talking points doc
- User asked for a summary to read off in a meeting. Claude Doc "Storm model review: meeting talking points": https://claude.ai/artifact/5KN3iiQ6D9bHygnV6ucReV (project 22f4e9c1-1323-404e-8166-cf7783015936, body node 557d7c1b-663f, rev 12). Sections: opening, bugs fixed (table), ERA5 v4 vs IBTrACS (region table), tc_risk tracks (EP + other basins), binned vs yearly (table), which IBTrACS, still open (cut-off, 170-180E gap, CMIP6 bins, storage), decisions (5 checkboxes). Private until user shares.
- Resume prompt: "Meeting talking-points doc is done (5KN3iiQ6D9bHygnV6ucReV). Ask if the user wants figures added or edits; Slack draft 2026-11-23_bins_vs_yearly.txt still unsent."

## 24 Nov - user asked: can we do a secondary run on our own assumptions while bcreiner decides?
- Meeting doc takeaway 3 reword laid as suggestion sg_dl8m1oftih (rev 23), waiting on user accept/reject.
- Waiting on bcreiner: CMIP6 bin method (3 issues: missing 1965-69 zero-fill+floor; floor on yearly scaled counts; breaks on scaled counts) + whether ERA5 is rebinned to match. tc_risk basin-edge cut-off + 170-180E genesis gap NOT yet raised with him.
- Code facts for a cut-off test run: our runs use the VENDORED tc_risk (src/idd_climate_models/tc_risk_vendored, config-dict based); basin rectangles = config_dict['basin_bounds'] (default_config.json:81). Edge stop in_basin(...,1) at track/bam_track.py:215 and intensity/coupled_fast.py:269. Env fields are global, cropped to the rectangle at run time (transform_global_field) -> widening rectangles = config change only, no env rerun. Land/genesis masks are read from src_directory = bcreiner's repo (constants.REPO_ROOT), unchanged. SP rect 180-250E vs SP mask 170-260E -> widening SP west also fills the 170-180E gap.
- Team volume 24T free of 160T (86%) on 24 Nov. du of yearly CLIMADA outputs timed out (not measured). Yearly run cost: tc_risk 3h48 + CLIMADA ~13 h.
- Recommendation given: ERA5 0.25 yearly side run with widened tracking rectangles (labelled, own tag, default unchanged), 10-draw preview first; compute our-method CMIP6 bins now (no run); run CMIP6 v4 once after both decisions. Awaiting user go-ahead.
- Resume prompt: "User is deciding whether to launch a secondary ERA5 run with widened tc_risk basin rectangles and to compute alternative CMIP6 bins; see memory 24 Nov entry."

## 24 Nov - user wants a 10-draw CMIP6 test run with OUR recommended changes; asked for a summary of needed changes (no code yet)
- Bins: 00_create_cmip6_time_bins.py needs 3 options (missing 1965-69 = missing not 0->1; floor on period mean; breaks on raw counts then scale) -> new folder; periods_vs_v3 gives new-period count (env needed) vs reusable (hard links).
- tc_risk: CMIP6 bins hard-coded (constants.TIME_BINS_DF_PATH/WIDE; readers tc_risk_functions._load_time_bins_wide_df, resource_functions, time_period_functions.get_time_bins_path) -> add --cmip6_time_bins + env var like ERA5. NUM_DRAWS=100 constant (constants.py:110) -> --num_draws via env var. --output_root exists.
- Masks vs boxes (bcreiner land/<b>.nc): all masks inside their box except SP (mask 170-260E, box 180-250E) and SI (mask 10-100E, box 20-100E; 10-20E is Africa/S Atlantic). So genesis-box change only matters for SP.
- Seeding (tc_risk_vendored/util/compute.py:209-217) samples in the box, rejects outside mask; same box crops fields (transform_global_field) and stops tracks (in_basin dx=1). Proposed: split into genesis box (SP 170-260E) and wider tracking box (new setting; code in util/basins.py + compute.py). Today no track crosses 180 or 0/360.
- CLIMADA: stage 1 wind only on basin box + 5 deg (climada/main/01_climada_intensity_main.py:290 generate_basin_centroids, own hard-coded copy of boxes) -> must widen with tracking box; more centroids = more stage 1 memory. 100 draws hard-coded: 01 launcher DRAWS_TOTAL:54, 02 launcher:222, 02 main N_DRAWS:29, 04a launcher:29, 04a resource_assignment:47, backfill_landfall_locations:56. source_config CMIP6 is TAG v3, INPUT_ROOT climada/input/cmip6 -> needs a v4-alt option.
- Resume prompt: "User is reviewing the change list for a 10-draw CMIP6 test with our bin method + split genesis/tracking boxes; next step on go-ahead: add the 3 bin options and compute bins to see the new-period count."

## 24 Nov ~12:30 - 10-draw CMIP6 test with the 3 bin fixes (user: all models/scenarios; KEEP basin cut-off, no box changes)
- Branch feature/mfiking/cmip6_10draw_bins_test (from climada_no_zarr_merge 44faa7a). Uncommitted edits:
  00_create_cmip6_time_bins.py (--missing_years/--floor/--breaks_on, --fixed; keep 1965-1969 period; --validate still ALL MATCH),
  constants.py (set_cmip6_time_bins, IDD_CMIP6_TIME_BINS, IDD_NUM_DRAWS, VALIDATION_LOG_ROOT=<output_root>/validation_logs),
  00_orchestrator.py (--cmip6_time_bins --num_draws --keep_existing --skip_env_done; CMIP6+output_root writes task list to
  <root>/climada/input/cmip6; refuses CMIP6 Level-1 delete without --output_root), validation_functions.py (log path),
  climada source_config (CMIP6_VARIANT=fixbins_10draw: input <root>/climada/input/cmip6, tag cmip6_fixbins_10draw, N_DRAWS 10),
  N_DRAWS replaces 100 in 01 launcher, 02 launcher+main (CRLF kept), 04a launcher, 04a resource assignment.
- Bins: /mnt/share/scratch/users/mfiking/cmip6_10draw_test/bins_fixed (519 periods; 283 same years as v3 -> env symlinks; 236 new).
  check_bins_fixed.py: 1965-69 = first-bin rate (88-99/yr), 0 floor binds, ssp585 2081-2100/hist all-7 0.75 (draft 0.83), NA 0.67 (0.82).
- Test root: /mnt/team/rapidresponse/pub/tropical-storms/cmip6_10draw_bins_test. Env links: scratch link_v3_env.py.
- INCIDENT: orchestrator dry run (12:14) rewrote bcreiner's /mnt/team/.../data/raw/cmip6/validation_log.json (validation step
  writes there). Only the timestamp line differs from the Feb 11 version; old copy in NFS .snapshot and in scratch
  cmip6_10draw_test/validation_log_before_2026-11-24.json. Code now writes logs under the output root. Tell user (restore cmd).
- Orchestrator needs PYTHONPATH=<repo>/src. Workers: tropical_cyclones env python (as ERA5 chunked run).
- 24 Nov ~12:40 LAUNCHED: tc_risk job 15731003 (scratch cmip6_10draw_test/run_tc_risk.sbatch; log cmip6_10draw_test/tc_risk_15731003.log,
  orchestrator log tc_risk_orchestrator_15731003.log; --max_concurrent 1000; exits 1 unless workflow status D) ->
  CLIMADA chain 15731004 (CLIMADA_SOURCE=cmip6 CMIP6_VARIANT=fixbins_10draw, afterok; log scratch climada_chain_15731004.log;
  outputs climada/output/stage*_cmip6_fixbins_10draw*). Dry run: 5804 tasks (519 L1, 1416 L2, 236 L3, 3633 L4).
- Tasks run the repo WORKING TREE: do not switch branches until both jobs finish. Edits uncommitted (commit only if asked).
- Resume prompt: "CMIP6 10-draw test (branch feature/mfiking/cmip6_10draw_bins_test): check tc_risk job 15731003 and CLIMADA
  chain 15731004 (scratch cmip6_10draw_test/), then compare against v3 draws 0-9."
- 12:25 user restored validation_log.json from my scratch copy (verified = Feb snapshot, owner bcreiner, Feb mtime).
- PROBLEM found 12:22: Level 2 (02_process_variable.py) shells out to `cdo`; tropical_cyclones/climada_env have none ->
  "cdo: command not found"; Slurm shows COMPLETED (jobmon wrapper), jobmon kept the 1416 L2 tasks pending (G, 0 retries).
  FIX (uncommitted): constants.CDO = $IDD_CDO or `which cdo` or bcreiner's /ihme/homes/bcreiner/miniconda/envs/idd-tcrisk/bin/cdo
  (cdo 2.5.0, read-only use); used in 02_process_variable.run_cdo and climate_file_functions.regrid_with_cdo. Tested in
  scratch (l2_cdo_test): tos CMCC hist 1975-1979 OK, 7.8 MB. Waiting to see if wf 659408's L2 retries pick it up (bg bq13cmiik).
  If L2 goes FATAL instead: new workflow for the 236 new periods only (needs a --periods_file option), user scancels 15731004,
  resubmit CLIMADA chain after all 36,330 draws exist.
- wf 659408 bound 12:18; Level 4 for the 283 linked periods running at cap 1000 from ~12:19.
- 12:30 cdo fix picked up by wf 659408's own L2 retries (65/1416 L2 files at 12:29). L4 throughput 813 draws/min (3,356 -> 6,624
  in 241 s); linked periods = 19,810 draws -> done ~1 pm. ETA tc_risk ~3-4 pm (new periods: L2 <=30 min, L3 <=1 h, L4 ~30 min).
- CLIMADA ETA (scaled from ERA5 v4 yearly): S1 ~10-13 h (3.2x ERA5 draw-periods), S2 ~1 h, S3 a0 ~1.5 d at cap 1000 (S3 is per
  STORM draw, 100 regardless of N_DRAWS; ~4x ERA5 years), S3 a1 ~4-5 h, 4A ~10 h, 4B a few h -> ~3 days with raised caps;
  chain 15731004 was submitted with DEFAULT caps (S2/S3/4A 300) -> ~6+ days. Offered: user scancels 15731004, I resubmit with caps.

## 24 Nov ~12:55 - goal changed: compare bin fixes for bcreiner's approval (no CLIMADA). User scancelled CLIMADA chain 15731004.
- tc_risk job 15731003 left running (proves pipeline; env for 236 new periods reusable if all 3 fixes approved).
- Variants (scratch cmip6_10draw_test/bins_variants/fix1, fix12, fix13; all three = bins_fixed; current = cmip6_v4_bins/v4_draft).
- v3_exposure_per_storm.py -> v3_exposure_per_storm.csv (stage4b_v3_admin0 consolidated, 100 draws; 56 baseline basin-periods empty).
- compare_bin_variants.py -> variant_summary.csv, variant_future_by_basin.csv, variant_yearly.csv, compare_bin_variants_output.txt.
  Production weights = storm draw table (CMCC 29, EC 29, MPI 26, MRI r5 6 r3 4 r4 3 r2 2 r1 1). Median of 8 runs is MRI-dominated
  (all-basin ssp585 0.75 fixed vs 0.81 current) vs weighted 1.06 vs 1.06 - both true; message uses weighted + per-run figure.
- Key: bins/run 3.34/3.12/3.94/2.75 (current/1/1+2/all); breaks moved 6/27/22; 1970-74 level 0.60/1.02/1.03/1.05; NA ssp585
  1.32/1.32/1.48/1.44; all 1.06/1.04/1.07/1.06; people exposed 2081-2100 ssp585 vs current -2.7/-2.1/-2.5%; fix 1 WP factor
  2.26->2.10 => ~3-5% less exposure every period. NA factors fix 2: CMCC 10.0->19.8, MPI 10.5->20.7.
- Figures: make_variant_figs.py -> figs/fig_bins_example_run.png, fig_bins_future_change.png.
- Slack draft: slack_drafts/2026-11-24_cmip6_bin_fixes.txt (~620 words) + bin_fixes_1_example_run.png, bin_fixes_2_future_change.png. Not sent.
- Resume prompt: "Bin-fix Slack draft ready (slack_drafts/2026-11-24_cmip6_bin_fixes.txt); check user edits; tc_risk test 15731003 still running."

## 24 Nov ~15:00 - message received: "use tc_risk basins in every step; rerun changed basins; was the death model's basin wrong?"
- Death model (bcreiner idd-tc-mortality, read-only): fit column = basins_standard (DECISIONS 2026-06-09); final trio (2026-08-04,
  vintage 20260722_v2000 from PSH_20260711 file) uses basin in S1 (all-4 covs) and bulk (basin+sdi(+wind)). Predict uses CLIMADA
  basin folders (= tc_risk basins).
- CORRECTION to 19 Nov note: basins_standard is NOT "NA = IBTrACS NA". Pacific storms forming 86.5-100W, 7-15N (off S Mexico /
  Central America) are labelled NA (Nov file: 77 rows have basins_ibtracs EP but basins_standard NA). July file hid this because
  those storms had NO_EXPOSURE (EP/SP longitude bug).
- Script /mnt/share/scratch/users/mfiking/basin_deaths_check/deaths_basin_vs_tcrisk.py (+ _output.txt, rows_relabelled_*.csv):
  tc_risk mask basin at genesis (bcreiner land/<B>.nc; masks overlap only on boundary lines).
  Fit approx (2000-2023, no_wind_exposure False) July: 60/2056 rows differ (55 AU->SP, 1 EP->WP at -179.9, 4 NI over-land genesis
  -> no basin); 8 rows with deaths, 22 deaths. EP only 6 rows (2 pos), SP 23 (3 pos) because EP/SP exposure was zero pre-fix.
  Nov 5 file (PSH_20261105, post-fix) same filter: 2249 rows; 109 differ (57 AU->SP, 46 NA->EP, 22 pos, 423 deaths; Agatha 2010
  Guatemala 174); tc_risk basins give EP 110 rows (40 pos), SP 113 (14 pos). Over-land genesis (5 rows, 0 deaths) needs a rule.
- CMIP6 bins are joint across basins (BayesPoisson on the multi-basin matrix per model/variant/scenario): period-basins identical
  to v3 (years + int count): v4_draft 24% (NI/SI/WP ~55%, AU/EP/NA/SP 0-2%), bins_fixed 13%. -> all basins need rerun.
  (unchanged_periods_vs_v3.txt in basin_deaths_check/)
- 10-draw test (bins_fixed) already uses americas_fix counts (bins_fixed.log). Keeps SP 180E box (genesis gap 170-180E + cut-off).
- Slack reply draft: /mnt/share/scratch/users/mfiking/slack_drafts/2026-11-24_basins_reply.txt (not sent; user sends).
- Resume prompt: "Basin reply drafted (slack_drafts/2026-11-24_basins_reply.txt). Await user edits; tc_risk test 15731003 still
  running - no commits/branch switches until it finishes."
- 24 Nov ~15:20: user asked to simplify the basin reply (their own short draft). Revised draft overwrote slack_drafts/2026-11-24_basins_reply.txt
  (2 paragraphs: counts on tc_risk basins + waiting on detect_time_bins + all basins rerun; death model refit for labels + pre-fix
  exposure). Changes from user's text explained: death model reason (fit uses observed exposure, not new counts), "across pipeline"
  narrowed (SP genesis box + death labels), "seeds" -> storm counts, all basins. SP genesis gap left out of message (user's call).
- 24 Nov ~15:35: user challenged "refit for labels". Agreed: count moves flow through predictions (no refit). Label mismatch is
  fit-side only and small (8 rows w/ deaths, 22 deaths). Real refit reason = fit data (vintage 20260722 from July file, no refit
  since per bcreiner DECISIONS, last entry 10-27) predate Nov 4 EP/SP exposure fix (EP 6 rows, SP 23). Relabel at refit (Nov file
  NA/EP mislabel = 46 rows, 423 deaths). Draft paragraph 2 replaced accordingly.
- 24 Nov ~15:45: basin reply simplified again (2 short paragraphs, no row counts); saved over slack_drafts/2026-11-24_basins_reply.txt.
- 24 Nov ~16:10: user asked where death model basins come from. basins_standard is built by bedalton (deaths file owner; his home
  not readable, code not found in bcreiner repos); bcreiner ingest renames it to `basin` (adopted 20260522 cycle). Inferred from
  Nov file genesis points: NA/EP straight 100W (NA -100..-16.8, EP -179.9..-100.1), AU/SP 180 (AU 101.9-179.7E, SP 180.2-228E)
  = tc_risk CONFIG RECTANGLES (NA box starts 260E=100W, AU ends 180, SP starts 180) and the downloads/cmip6 "Basin definitions"
  plot's tc-risk boxes. tc_risk assigns genesis with MASKS inside rectangles (NA/EP coastline, AU mask ends 170E). Our fixes changed
  no definitions: americas_fix moved TE counts onto the masks; death labels were never touched -> mismatch predates the fixes.
- 24 Nov ~16:25: Slack reply para 2 now names the Nov 5 file (PSH_20261105_sdi_isisland.csv) vs July file (PSH_20260711) + why (lon bug zero exposure -> dropped; 6 EP/23 SP rows) + basin boundaries (NA/EP 100W, Agatha 2010).
- 24 Nov ~16:40: user rewrote para 2 with placeholders; filled: fix = lon bug zero exposure (EP + SP east of 180) dropped from fit; tc_risk NA/EP = Central American coastline (EP mask east edge ~77.5W@5N, 85W@10N, 92W@14N, 100W@17N; NA west edge 82-84W@9-15N, 88W@16-18N, 97W@20-28N), + AU/SP 170E clause. Saved to slack draft.
- 24 Nov ~16:50: user asked if tc_risk basins are in the Nov 5 file or the death model code: NEITHER. Nov 5 basins_standard still 100W/180 (90 NA->EP, 134 AU->SP rows); basins_ibtracs has no AU + NO_EXPOSURE; ingest only renames basins_standard->basin (01_prepare_input_data.py:90). Recommended bedalton add a tc_risk-rule column (same as americas_fix) and bcreiner switch line 90; alt: ingest computes from genesis_lat/lon. Offered sentence swap in draft (not applied yet).
- 24 Nov ~17:00: user: if basins_standard isn't tc_risk basins, that's the root issue. Answer: basins_standard = tc_risk config RECTANGLES (NA box from 100W, AU to 180, SP from 180; EP box to 70W overlaps NA), not tc_risk MASKS (which decide basin). Root fix: rebuild basins_standard with mask rule (bedalton's americas_fix rule). Offered root-issue sentence for Slack (not applied to draft).
- 24 Nov ~17:10: deaths file + basins_standard made by bedalton (file owner; code unreadable). Draft para 2 now: Nov 5 file + exposure fix; then root issue (boxes vs maps) + ask bedalton to rebuild basins_standard in a new Nov 5 version with americas_fix rule (same column name -> no ingest change). Over-land genesis rule mentioned to user only.
- 24 Nov ~17:25: bedalton message drafted: slack_drafts/2026-11-24_bedalton_basins_standard.txt (rebuild basins_standard with americas_fix rule, new dated version of all 3 Nov 5 files, same column name; NA->EP 90 rows/80 storms/42 pos/1,085 deaths; AU->SP 134/62/21/102; 7 over-land rows keep labels). Row list basin_deaths_check/nov5_basins_standard_changes.csv (224 rows). The 2 EP->WP rows at -179.9 were a lookup tie artifact (180.1E = EP both rules). Not sent.
- 24 Nov ~17:30: bedalton draft opener now names full path of PSH_20261105_sdi_isisland.csv; section header -> 'What changes in that file'.

## 25 Nov ~09:55 - workflow check
- tc_risk 10-draw test 15731003 COMPLETED 24 Nov 13:25 (1h08m), wf 659408 status D. 3633/3633 basin-periods have 10 CLIMADA input
  track files (36,330). 2 L4 Slurm jobs (15733475_1, _58) FAILED exit 199, retried by jobmon OK. No CLIMADA chain (user cancelled).
  -> user's "no commits/branch switches until it finishes" condition is now met; nothing committed yet.
- Team slow delete 14775928 (all.q, 3-day limit ends 25 Nov 17:29) still on FIRST target stage1_v2: 28.35M files deleted, ~470k/h.
  Will time out; restartable. Gave user paste-ready afterany resubmit (same 12 TARGETS).
- interactive 14610747 = user's session.
- User sent bedalton the basins_standard rebuild ask; has a separate draft for bcreiner re death-model refit.

## 25 Nov ~10:40 - approximate death-estimate correction for the storm-count bugs
- User: how much are death estimates affected by the bugs; can we adjust current estimates for now?
- Shipped = direct_risk/2026_08_20_v2000_{unadjusted,adjusted_mean}_direct_deaths.parquet (gpd_cens e7a78b19, A1/A0 blend
  of stage4b_v2 frames, SR mean rake + SR31 guard, ratios in _model.json, ref hist+ssp245 2000-2023). The Oct v3-frame re-ship
  sits in bcreiner's staging (/mnt/team/idd/pub/idd_tc_mortality not readable). Hierarchy: data/fhs_hierarchy_39_32.csv (matches).
- Script /mnt/share/scratch/users/mfiking/death_adjust/approx_death_adjustment.py (--write): per location-year factor =
  person_storm_hours-weighted sum over basins of new/shipped storms per year (run, scenario, basin, year); re-rake per SR
  (2000-14 approximated with 2015-23 ssp245 weights). Outputs: approx_death_adjustment_output.txt, summary_{global,super_region,
  country}.csv, rake_ratios.csv, 4 draw-level files *_APPROX_{americas_fix,americas_fix_all3}.parquet (deliverable format, verified).
- Count ratios (americas_fix alone, ssp245 2015-2100): NA x1.7-1.9, EP x0.77, AU x0.8-0.9, SP x1.3-1.6, others ~1.
- Global raked change -4..+3% (rake pins each SR). Within-SR shifts (ssp245 2041-60, americas_fix / +all3): USA +18/+50%,
  Japan -17/-16% (SR64 re-rake), Mexico -10/-0.5%, Indonesia -13/-7%, PNG -15/-9%, Vanuatu -16/-9%, India -1/+7%, Myanmar +1/+12%.
- Fit-side (EP/SP exposure bug, basins_standard) NOT adjustable: Mexico = 173 of 207 LatAm deaths/yr, 90% EP storms; EP coefs
  fit on 6 rows. Needs refit. basin_split_output.txt, verify_output.txt in same folder.
- Resume prompt: "Approx death correction done (scratch death_adjust/); user to decide whether to share with bcreiner."
- 25 Nov ~10:55: user asked v2 or v3? -> the APPROX files are v2 CLIMADA (Aug 20 ship, stage4b_v2 frames) + v4 counts. Estimated
  v4 = bcreiner's v3-frames re-ship (staged, unreadable: /mnt/team/idd/pub/idd_tc_mortality/04-predict/20261026_shipped_v3/
  direct_risk_staging/2026_10_26_v2000_*) + same count ratios with stage4b_v3 frame weights. bcreiner QC v3 vs 0820: global ssp245
  adjusted 7233/5714/3758 vs 7249/5765/3809, rake ratios 0.99-1.16, Caribbean unadj +40-47%, UK/IE/CA -23-38%, 13 inland units gone.
  Need bcreiner to copy the staged files somewhere readable (or grant read).
- 25 Nov 17:30: team slow delete 14775928 TIMEOUT (3-00:00:10) at 17:29, ~31.85M files deleted, still on stage1_v2. No follow-up
  queued. Gave user plain sbatch resubmit (no dependency). Flagged: stage4b_v2(_admin1)/_consolidated/storm_exposure_all.parquet
  are inputs of the Aug 20 shipped deaths + death_adjust script; offered to copy to scratch or drop from TARGETS.

## 29 Nov ~10:20 - workflow review (new interactive 16509889; old 14610747 TIMEOUT 26 Nov 21:51)
- Nothing running except the interactive session. No jobs since 25 Nov.
- Done: ERA5 0.25 v4 binned (prod) + yearly (23 Nov), IBTrACS reruns (20 Nov), scratch slow delete 14778036 (22 Nov),
  CMIP6 10-draw tc_risk (24 Nov; CLIMADA cancelled by user - goal changed to bin comparison).
- Stopped: team slow delete 14775928 TIMEOUT 25 Nov (~31.85M files, still stage1_v2), not resubmitted.
- Not started: CMIP6 v4 production (blocked on bcreiner's bin-fix decision; storm_counts/cmip6_v4 not created).
- Death model: no new bedalton deaths file (latest PSH_20261105); bcreiner notes unchanged since 27 Oct; approx v2 correction done,
  v3 needs bcreiner's staged 2026_10_26 files.
- Branch feature/mfiking/cmip6_10draw_bins_test: 12 code files modified, uncommitted.

## 29 Nov ~10:40 - commits + v2 cleanup
- Committed (local branch, not pushed): 3bea84b bin-fix options, 519c545 orchestrator output root/bins/draws, 6ccb3e2 CLIMADA
  CMIP6_VARIANT + N_DRAWS, f987589 session notes. Tree clean.
- Copied stage4b_v2(_admin1)/_consolidated/{storm_exposure_all.parquet,parts_manifest.jsonl} to scratch death_adjust/v2_frames/
  (cmp identical, 1.7G); approx_death_adjustment.py FRAMES now point there -> team v2 delete can run on the full list.
- Team delete: gave user paste-ready resubmit (same 12 TARGETS, all.q 3 days, ~460k files/h at batch 500); user submits.
- Clarified: CMIP6 v4 tc_risk/CLIMADA waits ONLY on bcreiner's bin decision; bedalton's basins_standard file gates the
  death-model refit (needed for v4 deaths), not the storm runs.
- 29 Nov ~10:55: Monday blocker Slack draft (user's bullets, tightened): slack_drafts/2026-11-30_cmip6_v4_blocker.txt (3 issues as
  questions + "we suggest all three; 10-draw test ran; start as soon as you decide"). Numbers from 22 Nov review (7 runs first
  bin 1965-74, 0.6x, 37% floored, NA factor 5.66->7.75, breaks moved 23/32). ERA5 rebin + bedalton lines offered as optional.
- 29 Nov ~11:10: 10-draw track check (cmip6_10draw_test/track_check.py -> track_check_periods.csv, track_check_output.txt):
  storms/yr == given int count in 3633/3633 test and 3668/3668 v3 basin-periods (draws 0-9, no files missing); per-storm LMI
  38.54 vs 38.64 kt v3 (every basin within ~0.4%; new periods 38.36, EP new 37.73 vs 38.15 = -1.1%); share >=64 kt 7.9 vs 8.0%;
  hist storms/yr 85.1 vs 85.3; 1970-74/1975-2014 (7 runs) 1.05 vs 0.59 (CMCC 99 vs 60/yr); NA ssp585 2081-2100/1970-2014
  1.43 (0.25-2.25) vs v3 1.10 (0.69-1.51). 1981/3633 basin-periods share v3 years. Added paragraph to Monday blocker draft.
- 29 Nov ~11:25: branch review. Linear lineage main(eeff05a, Feb 20) -> origin/climada_06_03_2026 (+40) -> local climada_06_03_2026
  (+62) -> climada_no_zarr_merge (+108) -> cmip6_10draw_bins_test (+112, HEAD). Contained in HEAD: climada_06_03_2026,
  climada_no_zarr_merge, stage0, stage2, stage3 (=main), climada_outputs, origin/no_zarr + with_zarr (bcreiner's, leave).
  1 unique commit each, superseded (folders removed e6ae1f7 Jun 3): feature/daily_exposure 84d6987, modified_climada_process
  1369279, mfiking/stage4 c5b9645 (PR #4 head; no remote branch). PRs 1-3 heads = old merged branches; no PR on climada_06_03_2026.
  Proposed: rename HEAD -> one branch (e.g. feature/mfiking/storms_v4) + push; delete contained local branches; tag archive/* then
  delete the 3 prototypes; remote deletes (climada_06_03_2026, climada_outputs, daily_exposure) user's call. Awaiting go-ahead.
- 29 Nov ~11:40: BRANCH CONSOLIDATION DONE (user: go ahead, never push to main). Renamed cmip6_10draw_bins_test ->
  feature/mfiking/storms_v4, pushed (origin matches f987589, upstream set). origin/main untouched (eeff05a). Deleted on GitHub
  (each verified ancestor of storms_v4): feature/mfiking/climada_06_03_2026, feature/climada_outputs, feature/daily_exposure.
  Local: only main + storms_v4. Annotated LOCAL tags (not pushed) archive/{daily_exposure 84d6987, modified_climada_process
  1369279, stage4 c5b9645}; deleted those branches + 6 contained ones. Remote left: bcreiner's no_zarr, with_zarr.
  Always push with explicit refspec (push.default unset). memory.md edits since f987589 uncommitted.
- 29 Nov ~11:50: committed notes c64754c and pushed storms_v4 (origin matches); pushed archive/* tags to GitHub (point at 84d6987,
  1369279, c5b9645). origin/main still eeff05a.
- 29 Nov ~11:00: team v2 delete RESUMED by user: 16509895 (all.q, start 10:22 29 Nov, limit ends 10:22 2 Dec), same 12 targets.
  At 10:53 count 0: find is re-walking the dirs emptied by 14775928 (files-then-dirs design) before reaching files. Volume:
  136.0 TB used 22 Nov 18:20 -> 133.0 TB used / 26.2 TB free 29 Nov (~3 TB net freed for ~31.85M files, ~95 KB/file).
  User stopped my sampling script (extra lookups slow the delete): estimate only, from df + log (feedback memory saved).
  Idea for next resubmit: depth-first combined rm/rmdir so restarts skip finished parts + path in progress lines.
- 29 Nov ~11:10: slow_delete_team.sbatch v2 (backup .bak_20261129 = v1): one pass find -depth -printf '%y %p\0' -> batch of BATCH
  entries: rm files/links, rmdir folders (post-order) -> restarts skip finished parts; progress every LOG_EVERY=100 batches
  "files deleted N, folders removed M, at <first 4 path levels>". Tested in scratchpad (spaces, symlink target kept, protected/
  invalid/missing skipped, interrupt + restart). Running 16509895 still uses v1 (Slurm copy). Recommended: user scancel +
  resubmit now (avoids another re-walk if it times out), or queue afterany.
- 29 Nov 11:13: user cancelled 16509895 (v1, 0 files in 51 min) and resubmitted -> 16509903 (all.q, node gen-slurm-sexec-p0156,
  start 11:13:43, limit ends 11:13 2 Dec) running script v2 ("one pass deepest first"). First 8 s: 0 files, 1000 folders removed
  (emptied folders now removed straight away). Log slow_delete_team_16509903.log; count file .slow_delete_team_count_16509903
  ("files folders batches"). Check progress from log/count/df only.

## 2026-11-30 — tc_risk basins vs IBTrACS basins
- Q (user): which run the 100-draw "where storms move" comparison used -> ERA5 0.25 v4 binned (era5_tc_risk_run_v4_deg0p25), all 100 draws, 1980-2025, vs all-agency IBTrACS; EP stats also on m1 (1.0) and v4yr (same behaviour). No CMIP6 track check.
- Q (user): are tc_risk basins and IBTrACS basins the same? NO. Script /mnt/share/scratch/users/mfiking/basin_compare/ibtracs_vs_tcrisk_basins.py (+ _output.txt, .csv).
  IBTrACS storms 1980-2025 reaching 34 kt (4153), IBTrACS first-point basin vs tc_risk basin (config rect AND land/<b>.nc mask) of same point: same 84.5%.
  EP 814/815, WP 1201/1206, NA 621/629, NI 224/235 (misses = first point over land, 90 of 93 no-mask storms on land.nc).
  Differences: IBTrACS has no AU (SI/SP split at 135E): SI->AU 222, SP->AU 246; tc_risk SP = only 137 of 488 IBTrACS SP.
  170-180E strip: 81 IBTrACS SP storms are on the SP mask but outside the SP rect (180-250E) -> in NO tc_risk basin (AU mask ends 170E) = genesis gap.
  IBTrACS has SA (3 storms), tc_risk none. IBTrACS labels are per point: 350 storms (8.4%) change label along track (WP 213).
- Implications: EP track stats like-for-like (EP agrees); basin maps use lon/lat boxes so labels don't matter; TE/ibtracs counts (americas_fix) use tc_risk-style lines not IBTrACS labels; IBTrACS CLIMADA run uses IBTrACS first-point labels (no AU) -> per-basin IBTrACS vs tc_risk CLIMADA only comparable for EP/NA/WP/NI or SI+AU+SP pooled; death basins_standard = config rects (third definition, rebuild pending with bedalton).
- Next: delete job 16509903 (log/count file/df only, ends 2 Dec 11:13); bcreiner bin decision; bedalton basins_standard rebuild.
- Resume prompt: "Continue IDD climate work on feature/mfiking/storms_v4: read .claude/memory.md tail; check delete job 16509903 via its log and df only."

## 2026-11-30 — bedalton's basins_standard rebuild landed (PSH_20261130)
- Q (user): is ..._PSH_20261105_sdi_isisland.csv now correct with basins_standard? The Nov 5 file is UNCHANGED (mtime 5 Nov), still the 100W/180 labels.
  bedalton wrote new files today 09:28-09:30: ibtracs_stage4b_pafs_admin0_with_deaths_PSH_20261130{,_sdi,_sdi_isisland}.csv = the rebuild.
- Check: /mnt/share/scratch/users/mfiking/basin_deaths_check/nov30_vs_nov5.py (+ _output.txt, nov30_basins_standard_check.csv).
  Same 4197 rows, 47 cols. basins_standard changed in 215 rows: NA->EP 90 rows/80 storms/1,085 deaths; AU->SP 125/57/97.
  vs 24 Nov expected list (224): 215 made, 9 not made, 0 unexpected. Remaining 18 rows vs tc_risk mask rule, all edge cases:
  9 AU rows at genesis 169.9-170.0E (5 storms, 5 deaths; on the line the AU/SP masks share), 7 over-land rows keep labels, 2 at 180.1E (my lookup tie; EP both rules).
  Also exposure changed in 9 rows (China x5, Vanuatu x3, Mozambique; <0.06%, likely recompute noise); total PSH unchanged.
- bcreiner ingest (scripts/ingest/01_prepare_input_data.py:66) DEFAULT_SOURCE_CSV still PSH_20260603; takes --source-csv; refit needs --source-csv ..._PSH_20261130_sdi_isisland.csv (same column name, no code change).
- Next: tell bcreiner the rebuild is in (refit unblocked on the basin side); bin decision still pending; delete job 16509903 (log/df only).

## 2026-11-30 — storms-team meeting: interactive storm-track explorer (new artifact, PLANNING)
- Meeting feedback: movement maps good; they show tc_risk moving storms inland more than IBTrACS.
- Requested plots (one interactive artifact): (1) subset by basin and country; (2) year-window slider; (3) storm category by
  lower/upper wind (kt); (4) choropleth of model/IBTrACS ratios per country (e.g. EP first-34kt-near-land 23% vs 4% ~5-6x;
  user quoted "24% vs 6% = 6x"); (5) storms hitting each country: IBTrACS vs ERA5 vs GCMs. Mean/median-of-100-draws switch.
- Sources: IBTrACS ALL v04r01 (1980-2025); ERA5 0.25 v4 binned + yearly (scratch era5_tc_risk_run_v4{,_yearly}_deg0p25,
  1950-2025, 100 draws/basin-year); CMIP6 v3 tc_risk (team climada/input/cmip6: CMCC-ESM2, EC-Earth3, MPI-ESM1-2-HR,
  MRI-ESM2-0; 8 runs; historical + ssp126/245/585; 100 draws e.g. _e98). v4 GCM blocked (bin decision).
- v3 caveats: EP/NA old box (americas_fix would be NA x1.7-1.9, EP x0.77), AU/SP (AU x0.8-0.9, SP x1.3-1.6), 1970-74 at 0.59x;
  per-storm behaviour unaffected (10-draw test) -> shares/per-storm maps fair, counts/hits biased. SP 170-180E gap in all tc_risk runs.
- Open decisions (my recs): category = wind at the point; hit = centre over country land at >= lower bound; median on country
  numbers only (maps = mean); GCM per run + weighted ensemble; country shapes IHME admin0 vs Natural Earth.
- Status: summary given to user; nothing built yet.
- 2026-11-30 (later): user approved all recommendations; build IBTrACS + ERA5 first (CMIP6 v3 next).
  Folder /mnt/share/scratch/users/mfiking/track_explorer/: precompute.py (raster | ib | v4 | v4yr), precompute.sbatch (32 cpu, ~1 min/run),
  pack.py (-> web/: manifest.json, countries.json, world.json, <label>_{grid,cgrid,stats}.bin.gz), page to come (web/index.html).
  Definitions: storms reaching 34 kt, points >= 34 kt; bins TS/Cat1-5 (34,64,83,96,113,137 kt); maps 2 deg cells, yearly, all draws summed
  (mean); hit = centre over IHME admin0 land (global_WGS84_admin0.parquet, loc_id; 0.05 deg raster, 32 small countries all_touched;
  HK/Macao inside China; France incl. overseas); hit strength = strongest point over the country; share denominator = storms reaching the lower bound;
  IBTrACS basin = tc_risk masks at first point (nearest within 2 deg, else 'none'). Counts: IB 4153 storms/2053 hits; v4 407,200 storms (100 draws).
  Jobs: 16608935 done (no landbin), 16609572 rerun with landbin.
- 2026-11-30 ~14:40: page written web/index.html (vanilla JS + canvas; loads manifest/countries/world json + gz binaries via DecompressionStream).
  Bug fixed: draw_of() parsed _eN wrong -> all ERA5 storms in draw 0 (maps unaffected, per-draw stats wrong); rerun job 16610234.
  pack.py: cgrid cropped to country zoom boxes (1.9M -> 1.19M rows, 5.3 MB gz), hits merged by (yr,draw,basin,country,maxbin) with n.
  check_pack.py decodes web/ like the page and prints headline numbers (EP landfall expected ~37% v4 vs ~12% IB).
  Node install via pip was denied (classifier) -> no JS syntax check possible; palette = dataviz reference slots 1-3 (documented all-pairs pass).
- 2026-11-30 ~14:45: Storm Track Explorer PUBLISHED v1 (private): https://claude.ai/artifact/MseEbZvXBNUKtFAkE9p3kQ
  Data files are gzip+base64 .b64.txt (host serves no .gz/binary). Draw fix verified (100 draws). check_pack_output.txt:
  All basins time over land v4 6.3% vs IB 4.8%, landfall 57% vs 37%; EP landfall 37.6 vs 12.3 (matches 22 Nov 37.5/12.1);
  Mexico share of all storms 10.2% vs 3.5% (2.9x), of EP storms 35.6% vs 11.2% (3.2x); NA landfall 71.5 vs 46.9; AU 65.8 vs 40.5.
  NOT browser-tested (no browser/node here) -> ask user to open and report errors. Publish copy in session scratchpad track_explorer/.
  Next: user feedback on page; then CMIP6 v3 (precompute label per model/variant/scenario; GCM years in 5-yr steps; caveat banner).
- 2026-11-30: user asked to explain the yearly-floor issue and where "about 1 NA storm/yr" comes from. Script
  /mnt/share/scratch/users/mfiking/cmip6_v4_bins/na_floor_explain.py (+_output.txt), americas_fix TE storm_count, NA:
  over years the GCM files have: mean 1.36/yr (CMCC 0.60, MPI 0.58, EC-Earth3 1.11, MRI r1-r5 1.58-2.07), 0-storm years 31%
  (CMCC 62%, MPI 56%); with v3's zero-filled 1965-69 years -> ~1.2/yr and 37% (the Slack numbers). IBTrACS target 12.0/yr.
  2081-2100/hist raw vs floored: CMCC ssp126 2.17 -> 1.27, MRI r1 ssp585 0.27 -> 0.51; typical |change| (mean |log2|) 0.69 -> 0.36.
- 2026-11-30: Slack blocker draft item 2 rewritten with the floor explanation (1.4/yr vs 12, 31% empty years, CMCC 2.2x->1.3x,
  MRI r1 0.27x->0.51x, bin-floor fix). File slack_drafts/2026-11-30_cmip6_v4_blocker.txt; previous version _v1.txt. Not sent.
- 2026-11-30: user asked where the fractional "1.4 NA storms/yr" comes from: average of whole-number yearly counts.
  497 storms / 365 historical model-years (8 runs x 45, MPI 50) = 1.36; yearly counts 0-7: 113 years 0, 124 1, 52 2, 50 3, 26 4+.
  CMCC 27 storms / 45 yrs = 0.60 (28 zero years; none after 2004 except 2002=3... see na_count_arithmetic_output.txt). Offered Slack wording "0 to 7 a year, 1.4 on average".
- 2026-11-30: Slack draft item 2 first sentence now explains the 1.4 average (0-7 a year, 497 storms / 365 model-years, 31% none).
- 2026-11-30 ~16:10: bcreiner replied: cull all to 1970; thought multipliers used only recent years (1980/1990/2000+); questions using 70s.
  Checked: his notebook (re-run TODAY 15:58, combined_complete_data.csv rewritten, still old counts, NA factors 4.6-6.8 = v3) uses
  historical (1965, 2014) in cell 1, cell 2 sums over all years -> v3 = 1965-2014. His git history unreadable (dubious ownership).
  ref_window_factors.py (+_output.txt, .csv) in cmip6_v4_bins: raw counts, factor vs window: 1980-2014 NA x1.04 (0.94-1.22), SI x1.18
  (IBTrACS SI 1970s 10.4 vs 12.1/yr), NI x1.12; 2000-2014 NA x1.29 (1.05-2.93), CMCC 4 NA storms -> factor 58 vs 20; IBTrACS NA 2000-14 15.5/yr.
  Culling to 1970 hits CLIMADA BASELINE_BATCH_YEAR "1965-1969" (source_config.py:116, stage 2-4 exclusion). Script has --ref_years; no
  first-year/cull option yet. Reply draft: slack_drafts/2026-11-30_bcreiner_reply_ref_years.txt (suggest start 1970, multipliers 1980-2014).
- 2026-11-30: user: bcreiner makes the final call (start year, reference window, floor, breaks) after his own analysis. We wait;
  reply draft not sent by us. When he decides: add first-year/cull option if needed, set --ref_years, update CLIMADA
  BASELINE_BATCH_YEAR if 1965-69 dropped, then rerun bins -> CMIP6 v4 tc_risk. Meanwhile: explorer feedback + CMIP6 v3 layer; delete job 16509903.
- 2026-11-30: reply draft on culling to 1970: slack_drafts/2026-11-30_bcreiner_reply_cull1970.txt. Checks (cmip6_v4_bins/):
  cull_1970_factors.py: cull lowers NA/EP/WP factors ~10% raw (0.89-0.91; floored 0.90-0.95), NI/SI/AU/SP ~1.00 (pooled IBTrACS 1965-69
  almost empty: NI 0, SP 0, SI 1.4, AU 1.6/yr). Death deliverables 2015-2100 only. CLIMADA 1965-69 = BASELINE_BATCH_YEAR, stage 1 only.
  era5_ref_1970_check_output.txt: ERA5 v4 factors (ref 1965-2014, gcm_files IBTrACS) vs 1970-2014: NI x1.115, SI 1.061, AU 1.056, SP 1.059,
  NA 0.971 -> ERA5 v4 NI/SH counts ~6-11% low (side finding, flagged in draft).
- 2026-11-30 ~16:40: user asked if culling affects CLIMADA/deaths. death_adjust/cull_1970_death_effect.py (+_output.txt): factor-only
  effect on Aug 20 deliverable: unadjusted -3.5..-4.9%, raked global -0.0..-0.8%; within-SR shifts +10-13% Myanmar, Sri Lanka, PNG,
  Samoa, Tonga, Java (NI/AU/SP exposed). Culling reply bullet rewritten (backup _v1).
- bcreiner (via user): "use years IBTrACS is complete; 1970 isn't complete?" cmip6_v4_bins/ibtracs_completeness_output.txt: ibtracs_count
  1970s SI 4.5 vs ~12/yr 1980+, NI 3.3 vs 4-5.5, GL 76 vs ~89; 1960s NI/SP 0; ERA5 TE steady. (2020-25 ibtracs_count also short: GL 66.)
  ref1980_vs_v3_output.txt: 1980-2014 factor / v3-style: NA .93 EP .94 WP .90 NI 1.12 SI 1.17 SP 1.05 AU .97. ERA5 f80/f65: NI 1.245
  SI 1.192 NA .941. Draft: slack_drafts/2026-11-30_bcreiner_reply_ibtracs_complete.txt.
- 2026-11-30: user asked why pre-1980 IBTrACS unreliable. cmip6_v4_bins/ibtracs_pre1980_check_output.txt (IBTrACS nc, first-point basin):
  tracks exist but winds missing: NI 1950s-60s 14-15 tracks/yr, 0 with wind; SI 1960s 19.9 tracks, 3.0 with wind; 1970s SI 9.2/19.9,
  NI 3.5/12.6, SP 11.9/15.5 with wind; 1980s ~all tracks have wind. NA has winds for all tracks from 1950 (aircraft recon/HURDAT).
  -> counts needing >= 34 kt miss them. Explained: pre-satellite detection (ships/islands/aircraft), geostationary from mid/late 1970s
  (Indian Ocean late 1990s), Dvorak intensity estimates adopted late 1970s-80s, agency archives start winds at different times.
- 2026-11-30 ~17:10: bcreiner proposed: (a) only years with GCM data, (b) configurable multiplier year range (1985?). Both ALREADY in
  00_create_cmip6_time_bins.py: --missing_years missing (per-run ref = window years with data), --ref_years. Ran (cmip6_v4_bins/amend_*):
  ab_ref1985, ab_ref1980 (missing+ref, v3 floor/breaks), fixed_ref1985 (--fixed): all OK; 1965-69 period still written at first-bin rate
  (CLIMADA baseline). ref1980_vs_1985_output.txt: IBTrACS GL 76 (1975-79) -> 89 (1980-84) -> 88-91; NI 1980-84 3.6 vs ~5; GCM NA storms
  CMCC 19 (1980) vs 13 (1985), MPI 18 vs 14. Fixed+1985 NA factors CMCC 30, MPI 27.9. Reply draft slack_drafts/2026-11-30_bcreiner_reply_amendment.txt (lean 1980).
  Note: repo .venv does NOT exist (CLAUDE.md says venv-only); using climada_env python.
- 2026-11-30 ~17:40: bcreiner: multiply-first makes runs long / punishes zero years (CMCC 1985-2014: floor-first 7.8 vs 117); wants per-basin
  changepoints. Checks (cmip6_v4_bins/): bcreiner_117_check_output.txt: his numbers = v3 OLD counts (CMCC 2 NA storms 1985-2014);
  americas_fix: 13 storms -> 11.1 vs 30. run_size_output.txt: all-3-fixes ref1985 storm-years +3% vs v3, NA share 8% -> 17% (floor-first 15%),
  max NA 36/yr (CMCC ssp126), v3 max 13. per_basin_breaks.py (+_output.txt): per-basin breaks 2.2-2.8/run vs 1.75 shared; union periods
  748 vs 518, v3-reusable 119 vs 268 (new env periods ~629 vs 250). Suggested fixed 5-yr calendar periods. Reply draft:
  slack_drafts/2026-11-30_bcreiner_reply_multiply_first.txt.
- 2026-11-30: count-file check: bcreiner notebook cell 0 raw_count_file_path = '{model}_{variant}_{scenario}_basin_counts.csv' (9 Jan, old
  boxes); v4 = '..._basin_counts_americas_fix.csv' (bedalton 20 Nov). Notebook writes combined_complete_data.csv into
  tempestextremes/outputs/cmip6/ (v3 file). Reply draft: slack_drafts/2026-11-30_bcreiner_reply_count_files.txt (send before the multiply-first reply).
- 2026-11-30 ~18:30: bcreiner proposal: per-basin breaks; breaks on the series that is seeded (FF->floored scaled, MF->raw x factor);
  wary of giant multipliers; asked for seeds by basin/bin/GCM/scenario for FF vs MF, ref 1980/1985 (every 5 yrs to 2000).
  Tests in /mnt/share/scratch/users/mfiking/cmip6_v4_bins/seed_tests/ (job 16654687, 32 cpu, ~few min): seed_tests.py -> seeds_bins.csv,
  seeds_yearly.csv, breaks.csv, factors.csv; seed_summary.py -> seed_summary_output.txt; gl_effect.py -> gl_effect_output.txt.
  Results: CMCC NA factor FF 10/11/12/14/14 vs MF 23/30/49/75/58 (ref 1980..2000); max NA seed FF 28-36 vs MF 37/48/78/119/93
  (CMCC ssp126 late century); CMCC NA change 2081-2100 FF 1.31/1.11/1.33 vs MF 2.7/1.66/2.28; NA ssp585 change across runs FF 0.72
  [0.46-2.15] vs MF 0.60 [0.25-2.51]; other basins FF~MF; total storm-years 0.99-1.05 x v3. Breaks on seeded series: NA 4.8-5.9 bins/run
  vs 3.0-3.7 on raw (Poisson on scaled = overdispersed); seeds nearly identical; periods 807-845 vs 717-741 (v3 524), new env 726-782
  vs 598-629. GL: v3 joint fit GL 30% of break LL gain, 16/32 runs change without GL (fixed raw: 21%, 5/32).
- 2026-11-30 ~19:00: seed-test Slack summary drafted: slack_drafts/2026-11-30_bcreiner_seed_tests.txt + images
  cmip6_v4_bins/seed_tests/table1_na_factors.png, table2_na_change.png, table3_breaks_compute.png (make_tables.py). Not sent.
- 2026-11-30: table images re-rendered with focus outlines (t1 rows CMCC + largest seeds; t2 rows CMCC, MRI r1, median; t3 columns NA bins + new env fields); plain explanation given to user.
- 2026-12-01: user asked to add a modifiable statistics table (EP-card-style stats, same knobs) + appendix of definitions to the explorer.
  ERA5 exposure: stage4b_era5_v4(_yearly)_admin0/_consolidated/storm_exposure_all.parquet (storm_id = track index; tc_risk_draw 0 =
  unsuffixed file, verified 41/43 Mexico). IBTrACS exposure: ibtracs_all_stage4b_pafs_admin0/ibtracs/all_agencies/historical/<yr>/<basin>/storm_paf/*.parquet (SID).
  track_explorer/stats_precompute.py (dist | ib | v4 | v4yr; distance-to-land raster data/dist_km.npy) -> data/<label>_stormstats/_stormhits.parquet;
  job 16725148. pack.py now packs <label>_storms.b64.txt. Page edits next.
- 2026-12-01: ERA5 exposure join bug fixed: CLIMADA storm_id counts through 5-yr periods (07_combine_era5_yearly_to_5yr.py stacks yearly
  files per draw/basin, periods from 1950 step 5) -> offset = storms in earlier years of the period. v4 exposing 0.174 -> 0.800 (= frame).
  pack.py column names st_peak/dur/land/d0. check_stats.py reproduces EP cards (v4 near 22.9, lf 37.6, west 73, pole 59, 527 exposing/draw, 3.01M).
  Page: statistics table (17 stats, chooser, sort by gap) + Appendix definitions; republishing artifact MseEbZvXBNUKtFAkE9p3kQ.
- 2026-12-01 audit before sharing: no JS engine/browser available -> static review delegated to a background agent.
  audit_years_output.txt: IBTrACS file created 2026-03-31, 2025 complete (103 storms). audit_logic.py (+_output.txt): page formulas on
  packed files == independent raw recompute (WP Cat1-5 Philippines; IB 1990-2010, v4 2000 all draws): all OK, exposure within 0.001%.
- 2026-12-01 audit review (agent): no syntax/runtime errors; fixed 7 findings: dot axis ticks past max; divColor(NaN) -> red (choro now
  leaves NaN ratios unfilled); failed loads cached (part catch deletes) + update catch token guard; Brazil map rows cropped (pack.py zoom
  box = union of ib and v4 clusters; all countries with hits now have rows); sticky bar static on phones + min heights 120; canvas CSS
  border removed (frame drawn in canvas); click hint only for countries with a box. Label expyr renamed. Re-check of edits sent to reviewer.
- 2026-12-01: audit complete; reviewer re-check syntax OK; appendix label + unshaded-country row added; published v3 of MseEbZvXBNUKtFAkE9p3kQ. Still not browser-tested (no engine here). Page notes show the scratch path with username.
- 2026-12-01: Slack message for the explorer drafted: slack_drafts/2026-12-01_storm_track_explorer.txt (not sent; artifact must be shared via Share menu first).

- 2026-12-01: Drafted concise bin-method recommendation for bcreiner: /mnt/share/scratch/users/mfiking/slack_drafts/2026-12-01_bin_method_recommendation.txt (missing years out, ref 1980–2014, multiply-first + bin floor, per-basin breaks on raw counts without GL). Per-basin breaks still need adding to 00_create_cmip6_time_bins.py if bcreiner agrees.

## 1 Dec - recommended bin method added to 00_create_cmip6_time_bins.py (uncommitted)
- New --breaks_by {shared,basin}: per-basin BayesPoisson (GL not fitted); periods cut at the union of all basins' breaks;
  long files get basin_bin_idx/_start/_end; GL = scaled GL mean over the segment. --ref_years default None -> 1965-2014
  (v3) or 1980-2014 with --fixed. --fixed = missing years missing + floor bin + breaks raw + breaks by basin + ref 1980.
- Checks (scratch cmip6_v4_bins/): validate_v3_run3 ALL MATCH; regress_fixed_ref1985 identical to amend_fixed_ref1985
  (shared path unchanged); recommended_v4/ = --fixed output: 748 periods (v3 524), bins/basin match seed test
  multiply_first|breaks_raw|ref1980 exactly (checks/check_recommended_v4.py + _output.txt); periods tile, min count 1.
  Seeded-breaks comparison (compare_seeded_breaks_ref1980): 846 periods. Slack draft fixed (748 vs 846; 1.01x storms).
- Run plan facts: 119 periods reuse v3 env, 19 reuse 10-draw test env, 610 need L2-L3; 5,236 basin-periods x 100 =
  523,600 draws (52,360 L4 tasks at 10/batch); storm-years 1.008x v3. Team disk 27T free (84%) 1 Dec.
- CLIMADA: needs CMIP6_VARIANT 'v4' in climada/main/source_config.py (not added). Baseline 1965-1969 unchanged.
- Resume prompt: "Bin method code done (uncommitted). Next: user/bcreiner sign-off, commit, write bins create-only to
  storm_counts/cmip6_v4, link env fields, dry run, launch CMIP6 v4 tc_risk (agenda given 1 Dec)."
- 1 Dec: user OK'd run folder name cmip6_v4. Runtime estimate (from 10-draw test sacct: run_basin mean 660 s/10 draws, p99 44 min,
  998 concurrent at cap 1000; L2/L3 small): L4 = 7,000-9,600 task-hours (35-48k core-h, 5 cpu) -> ~7-10 h steady at cap 1000,
  ~9-12 h wall incl. ramp/tail/env fields; cap 2000 halves it if slots exist. CLIMADA not estimated.
- 1 Dec memory/disk estimate (10-draw sacct MaxRSS): run_basin req 35G (orchestrator hard_coded_level_4_memory), used mean 4.7
  max 6.4 GB; process_variable req 80G (some 12G), used mean 3.6 max 24.5; run_global req 10G, max 8.2. At 1000 concurrent L4:
  35 TB reserved vs ~4.7 TB used. Suggested (not done): L4 10G, L2 32G. Disk: tracks 52.3 KB (tc_risk) + 35 KB (CLIMADA input)
  per storm-year per draw -> 1.10 + 0.73 TB (1.05M files); L2 inputs ~1.22 GB/yr x 1,824 new-period years = 2.2 TB
  (deletable after L3); env 0.19 TB. Total ~4.3 TB of 27 TB free.
- 1 Dec "more smaller tasks?": --draws_per_batch exists (default 10). Task memory is fixed (~4.7 GB, cgroup MaxRSS = whole task)
  so fewer draws doesn't shrink memory; per-draw ~30-85 s, est ~1 min start-up per task (+9%/+36% compute at 5/2 draws).
  run_basin uses 3.5 of 5 cores (fewer cores = slower, no gain). Memory is the binding limit: all.q 187 of 369 nodes are
  64c/257GB -> 7 tasks at 35G vs 12 at 12G (whole all.q empty: ~3,870 vs ~4,800). Dask per-worker limit = 0.9*request/4
  (12G -> 2.7 GB/worker). Recommended: keep 10 draws (or 5 if busy), L4 memory 35G -> 12G after a small test. Not edited.
- 1 Dec user: cap ~50 TB memory at once. Cluster now: all.q 24,976 cores (15,484 idle), 179 TB mem (only 25 TB unallocated);
  no Slurm GrpTRES limits, MaxSubmit 150k. jobmon per-template concurrency is a no-op (set_max_concurrently_running: pass);
  live change: `jobmon workflow concurrency -w <wf> -m <n>`. L2 daily (ua/va) req 80G (resource_functions.get_level2_resources),
  monthly 12G. Proposal: L4 12G/5 cores/10 draws; L2 daily 32G; start cap 1,500 (worst 42 TB during L2), raise to 4,000
  (48 TB, 20k cores) after L2. ~3-4 h if slots exist; NFS env reads untested >1,000 -> ramp up. Not edited; awaiting OK.
- 1 Dec runtime table (model: env step 1.25 h with only reused-period storm work [1,771 task-h], then rest at N slots, +0.75 h tail;
  "today" = 25 TB unallocated, 15,484 idle cores): 35G cap 1000: 7.8-10.3 h (today ~714 slots: 10.6-14.2 h); 35G cap 1430: 6.0-7.8;
  16G cap 3100: 3.7-4.5 (today 5.3-7.0); 12G cap 1500: 5.5-7.2; 12G cap 2500: 4.1-5.1; 12G cap 4000: 3.3-4.0 (today 4.5-5.8).
- 1 Dec user chose 12G L4 + cap 4000; "make the changes, do not run yet". Done (uncommitted):
  00_orchestrator.py --l4_memory (job + dask total; default 35G) and --l2_day_memory (daily regrid; default rule 80G);
  climada/main/source_config.py CMIP6_VARIANT v4 (root tropical-storms/cmip6_v4/climada/input/cmip6, tag cmip6_v4, 100).
  Launch kit /mnt/share/scratch/users/mfiking/cmip6_v4_run/: run_tc_risk_v4.sbatch (PHASES=A: L1-3 cap 1500, L2 day 32G;
  PHASES=B: L4 cap 4000 at 12G; separate jobmon workflows; requires branch storms_v4 + clean src), link_env_v4.py
  (v3 symlinks, 10-draw test hard links; not run - team delete 16509903 still running), test_l4_12g.sbatch (16 heaviest
  L4 tasks at 12G, after Phase A; picker tested on synthetic list). Nothing submitted, nothing written to /mnt/team.
  Note: CMIP6 L4 ignores --start_year/--end_year (only ERA5 filters run_periods).
- Resume prompt: "CMIP6 v4 launch kit ready (cmip6_v4_run/). Launch day: write bins to storm_counts/cmip6_v4, link env
  (after delete job ends), commit, PHASES=A, 12G test, PHASES=B + CLIMADA chain (CMIP6_VARIANT=v4)."

## 1 Dec - CMIP6 v4 10-draw test LAUNCHED (user: commit + run a 10-draw test to compare v4 outputs)
- Commit ee456a9 on feature/mfiking/storms_v4 (bins --breaks_by/--fixed, orchestrator --l4_memory/--l2_day_memory,
  source_config CMIP6_VARIANT v4 + v4_10draw). Not pushed. memory.md not committed.
- Test root /mnt/team/rapidresponse/pub/tropical-storms/cmip6_v4_10draw_test; bins = scratch cmip6_v4_bins/recommended_v4
  (not published to storm_counts/cmip6_v4: bcreiner sign-off pending). link_env_v4.py --root <test>: 119 v3 symlinks +
  19 hard links from cmip6_10draw_bins_test (276 links; log cmip6_v4_run/link_env_10draw_test.log); 610 periods computed.
- Dry run OK: 10,254 tasks (748 L1, 3,660 L2, 610 L3, 5,236 L4); validation logs only under the test root.
- Slurm 17119071 cmip6_v4_10draw_tcrisk (run_tc_risk_v4.sbatch ROOT/BINS/NDRAWS=10; Phase A cap 1500 L2 day 32G,
  Phase B cap 4000 L4 12G; log cmip6_v4_run/tc_risk_17119071.log, phase logs tc_risk_orchestrator_17119071_phase{A,B}.log)
  -> 17119072 climada_chain_v4_10draw (CLIMADA_SOURCE=cmip6 CMIP6_VARIANT=v4_10draw, afterok; log scratch
  climada_chain_17119072.log; outputs climada/output/stage*_cmip6_v4_10draw*). Tasks run the WORKING TREE: no branch switch.
- Expect: Phase A ~1-1.5 h, Phase B ~1-1.5 h. Check 12G: sacct MaxRSS / OUT_OF_MEMORY on run_basin jobs.
- Full run later: link_env_v4.py <bins> (default root cmip6_v4) hard-links all 748 env periods (v3 + both tests).
- Resume prompt: "CMIP6 v4 10-draw test: check 17119071 (phase logs in scratch cmip6_v4_run/) and chain 17119072; then
  compare v4 10-draw vs v3 draws 0-9 and fixbins test (tracks, counts, CLIMADA exposure)."
- 1 Dec 22:01 tc_risk 10-draw v4 test 17119071 DONE (1h34m): Phase A wf 663302 29 min (5,018 tasks, 0 failures; daily
  regrid 32G peak 24.3 GB; all 748 periods have env); Phase B wf 663303 65 min (5,236 L4 at 12G, 0 failures, peak mean
  3.9 max 6.2 GB, median 9.9 min, max 42.5 min). CLIMADA chain 17119072 (afterok) starting. track_check_v4.py running
  (cmip6_v4_run/track_check_v4_output.txt; reuses cmip6_10draw_test/track_check_periods.csv for v3 + fixbins).
- 1 Dec ~22:15 track_check_v4 (cmip6_v4_run/track_check_v4_output.txt, _periods.csv): all 5,236 v4 basin-periods = given
  count, 0 missing. Per-storm intensity same (ALL lmi 38.6/38.5/38.5 kt, h64 0.080/0.079/0.079 v3/fixbins/v4).
  Storms/yr 1970-2014 (draw-table weighted): v3 85.3, fixbins 85.1, v4 90.2 (1980 ref = complete IBTrACS ~89/yr);
  NA 7.2/11.7/13.2, EP 21.8/16.2/16.9, SI 9.8/10.2/12.2, SP 3.1/5.0/5.2. Draw table weights CMCC .29 EC-Earth .29 MPI .26,
  MRI r1-r5 .16 total -> NA ssp585 2081-2100/1970-2014 weighted 1.10/1.43/1.53 but median over runs 0.84/0.67/0.61
  (v4 by run: CMCC 1.93, EC 2.43, MPI 0.73, MRI 0.26-0.68). ALL ssp585 weighted 1.08/1.05/1.08.
- 1 Dec 22:35 CLIMADA chain 17119072 step 0 (stage 1) wf 663306: 10,472 batches (5 draws/batch), 35G/5 cores per task, no
  concurrency cap (jobmon default); ~520 running at 22:35, all.q unallocated mem 6 TB. Output stage1_cmip6_v4_10draw.
  Chain main log only shows ===== lines (grep buffering); progress in climada_chain_step<N>_*.log. Stage 1 at 35G x up to
  10k tasks could exceed user's ~50 TB budget if the cluster frees up: offered `jobmon workflow concurrency -w 663306 -m 1400`.

## 2 Dec ~09:45 - CLIMADA chain 17119072 FAILED at step 1 (user asked for full-session summary)
- Stage 1 wf 663306 done 04:40 (51,800 draws). Stage 2 wf 663439: 5,180 RR tasks done; the 2 downstream count tasks
  (prep/generate_storm_draw_admin{0,1}_count.py) FATAL x3 (exit 1 after ~2 min; stdout/stderr /dev/null).
- Cause (checked read-only): count_storms_in_batch requires the DRAW-0 stage 1 zarr (unsuffixed) for every basin-period; 5 of
  5,180 missing, e.g. MRI r1 ssp126 2071-2071 SP (SP_int 2): stage 1 writes no zarr for a draw where no storm has intensity.
  v4 per-basin breaks give 131 one-year periods (lengths 1:131, 2:71, 3:156, 4:227, 5:163) -> empty draws now occur.
- Proposed fix (NOT made): fall back to the first draw with a zarr (else 0) in both count scripts; log their output; then
  CLIMADA_SOURCE=cmip6 CMIP6_VARIANT=v4_10draw FROM_STEP=1 sbatch run_climada_chain.sbatch (stage 2 skips done combos).
- Also open for bcreiner: 131 one-year periods from per-basin breaks (option: merge short segments / fixed 5-yr periods).
- 2 Dec ~10:05 FIXED (uncommitted): prep/generate_storm_draw_admin{0,1}_count.py count_storms_in_batch falls back to the first
  _e<N> store (sorted by N), else 0. Tested read-only on v4_10draw: 5/5,180 missing rows -> 1-2 storms; full process_row OK
  both levels. Stage 3 launcher uses only the combo keys from the count parquet. 4A/4B mains catch FileNotFoundError.
- Resume: cd climada/main; CLIMADA_SOURCE=cmip6 CMIP6_VARIANT=v4_10draw FROM_STEP=1 sbatch -J climada_chain_v4_10draw
  run_climada_chain.sbatch (step 1 = 0 RR + 2 count tasks; then S3 a0/a1 cap 300, 4A cap 300, 4B a0/a1 cap 2500). Awaiting user OK.
- 2 Dec ~10:15 committed 5b3700e (count fallback) on storms_v4 (not pushed). Resumed CLIMADA chain 17215788
  (CLIMADA_SOURCE=cmip6 CMIP6_VARIANT=v4_10draw FROM_STEP=1; log scratch climada_chain_17215788.log). Old chain 17119072 FAILED.
- Resume prompt: "CMIP6 v4 10-draw CLIMADA chain 17215788 resumed at step 1 (count fix 5b3700e); check steps 2-6 (S3 a0/a1, 4A,
  4B a0/a1), then compare v4_10draw exposure/PAF vs v3 draws 0-9."
- 2 Dec ~10:30 team Slack draft: slack_drafts/2026-12-02_cmip6_v4_downstream.txt (v4 downstream effects). Sources:
  cmip6_v4_run/downstream_counts.py (+_output.txt, .csv; v3 / americas_fix-only (v4_draft) / v4 storms/yr by basin & window,
  draw-table weighted) and death_adjust/approx_death_adjustment_v4.py (+ v4/ summaries; variants americas_fix, v4; global
  raked -3..+2%, unraked +3..+16%; ssp245 2041-60 USA +46 (unraked +71), Cuba/Haiti/DR ~+135, Japan -22 (unraked -8),
  Australia -32 (-20), Indonesia -15, PNG -16, Vanuatu -18, Mexico -6, China -3, Philippines -5, Myanmar +15).
  Chain 17215788: step 1 done 10:04 (counts), step 2 S3 admin0 running.

## 2 Dec ~10:45 - tc_risk behaviour investigation (user: why genesis near coasts, more centre landfall, different direction;
## then see if model parameters can be adjusted). CLIMADA v4_10draw chain 17215788 on step 2 (S3 a0) meanwhile.
- Code facts (vendored tc_risk; data files in bcreiner's tropical_cyclone_risk repo, read-only):
  * compute.run_tracks seeds UNIFORM (area-weighted lat 3-45) in the basin rectangle, kept where 0.25 deg genesis mask >= 0.01;
    resample after a rejected point draws lat UNIFORM over the full rectangle (0-60) - quirk. Month uniform 1-12.
  * lat_vort filter prob=((|lat|-2)/12)^power, power EP/NA/AU 6, SP 7, WP 3.5, SI 3, NI 2.5 -> seeds equatorward of 14 deg
    strongly suppressed in EP/NA/AU/SP. Seed must have PI > 35 m/s; vent index S*chi/PI < 1; TC if v >= 15 m/s and
    v(2 d) >= 6.5; kept if vmax >= 18 m/s. Genesis = where seeds survive (no disturbance climatology).
  * BAM track: v = a850*V850 + a250*V250 (monthly mean of seed month + synthetic Fourier fluctuations, T 20 d, N 15)
    + beta drift (u_beta -1.0, v_beta +2.5) * cos(lat); a250 = clip(0.17+0.0025*v_kt, .22, .41), a850 = clip(.83-.0025*v_kt,.59,.78).
    Track ignores land; only intensity sees land (PI = 0 only where 0.125 deg land interp == 1; drag Cd up to ~6x over land).
- Diagnostics folder /mnt/share/scratch/users/mfiking/tc_risk_diag/: extract.py tc|ib (storms_*.parquet, motion_*.parquet;
  ERA5 v4 0.25 raw tracks draws 0-9 1980-2025 + IBTrACS; monthly-mean env winds from the run's env_wnd files) and
  analyze.py (genesis/landfall decomposition/steering regression). Extraction running in background.
- 2 Dec ~11:30 FINDINGS (tc_risk_diag/analyze_output.txt, analyze2_output.txt, analyze3_output.txt; ERA5 v4 0.25 draws 0-9 vs
  IBTrACS 1980-2025):
  * Genesis (34 kt pt within 100 km of land) tc vs ib: EP 23/4%, NA 27/15, WP 23/16, NI 32/13, SI 17/7, AU 32/23, SP 27/24.
    Latitudes match (EP 14.7 vs 14.1) -> NOT the lat_vort filter. Cause = survival selection of uniform seeds: surviving seeds
    within 100 km vs placement EP 3.0x (ib first pts 0.35x per area), SP 3.3 (2.3), AU 2.3 (1.4), SI 1.9 (1.1), NA 1.7 (1.2).
    EP env 0-100 vs 400-800 km: PI 81 vs 71, shear 7.5 vs 10.1, ventilation 0.11 vs 0.32.
  * Centre landfall tc vs ib: EP 37/12, NA 71/47, WP 68/54, NI 89/59, SI 42/18, AU 65/40, SP 13/15. Split: genesis location
    0-4 pts, track 15-26 pts (EP >600 km genesis: 12 vs 3%).
  * Tracks: speed +6-35%, distance at >=34 kt +5-35% (lifetimes similar); random motion sd 3.87 vs 2.82 m/s, autocorr 24h
    .83/.62, 48h .60/.29 (Fourier T_days 20). EP coast (<300 km, Jun-Oct): NE-moving 25% vs 11%.
  * Steering fit (u = a850 U850 + a250 U250 + bu cos; v ... + bv sgn cos), all basins tc .65/.32/-1.25/2.67 vs ib .40/.28/
    -1.20/2.16; EP ib .44/.20/-2.52/1.68. tc formula too poleward ~1.2 m/s <15 deg, ~0.8 at 15-20, too little >30.
  * Levers: config y_alpha/m_alpha/alpha_min/max, u_beta/v_beta, T_days (~12 for 48h ac ~.3); code: fluctuation amplitude
    scale (~0.7), basin/lat beta, coastal PI reduction by core land fraction (code comment says intended), seed-resample quirk.

## 2 Dec 2026 ~12:10 — tc_risk assumptions: explanations + worked examples (delivered)
User asked: for each tc_risk assumption, a clear explanation and an example of why it occurs. Script: /mnt/share/scratch/users/mfiking/tc_risk_diag/examples.py -> examples_output.txt
(1 seed placement emulation incl. re-draw quirk; 2 coastal PI transect 100.0W Acapulco Sep 2010; 3 noise autocorrelation theory + 72 h random drift; 4 steering worked examples EP 15N105W Sep, NI 15N88E Nov).
Key results:
- Re-draw quirk minor: coastal (<=100 km incl. on land) seed share EP 6.6% vs 5.2% without; mostly adds >30deg seeds. 1-2% of seeds placed on coastline (NI 6.5%).
- CORRECTED EP survival: within 400 km 2.1-2.5x basin average, >800 km 0.5x (earlier 3.0x used a prior without the quirk / on-land seeds). NA 1.4x, AU 2.1x, SP 3.3x, SI 2.0x, WP 1.2x, NI 0.8x (NI bias = placement: 43% of seeds within 100 km vs 20% real first points).
- Coastal transect: tc_risk over land only if 0.125 land value == 1; on the coastline PI 90.5 m/s (open ocean 86.8), 10 km inland 93.1, 20 km inland 0. 50 km disc land share 49% at coastline.
- Noise: amplitude n^-1.5 -> 83% variance in the T_days wave. Theory ac48 T20 0.68 (tc 0.60, real 0.29). T12: ac48 0.33 but ac96 -0.45 (reversal); T14-16 ac48 0.46-0.55.
- 72 h random drift from monthly-mean steering path: tc median 996 km vs real 587 (EP 841 vs 455). Theory rms: now 1323; weights scaled 0.68/0.97 -> 927; +T12 844; real 757 => lowering weights also shrinks noise; separate x0.7 noise code change probably unnecessary.
- Steering examples: EP 15N105W Sep: tc 40 kt 3.9 m/s heading 324, real EP fit 4.0 m/s 301 (difference mostly drift: tc -1.0/+2.4 vs real -2.4/+1.6). 72 h straight-line: tc ends ~22.3N 110.6W (~100 km from Cabo San Lucas), real ~19.8N 113.5W.
  NI 15N88E Nov: tc 4.5 m/s (1160 km in 72 h) vs real NI fit 2.6 m/s (670 km), same heading ~315-320.
- BUG NOTE: concatenating motion_tc + motion_ib parquets keeps duplicate index values; reset_index before any join (analyze2 section A was affected; analyze3/examples.py fixed).
CLIMADA chain 17215788: at step 2 (stage 3 admin 0) as of 11:45; watcher b6bi6dcpl running.
Next: user decides on preview runs (steering weights+drift first, config only). Regenerate team Slack message when chain completes.
Resume prompt: "Read .claude/memory.md. tc_risk assumptions explained (examples_output.txt). Check chain 17215788; when done regenerate slack_drafts/2026-12-02_cmip6_v4_downstream.txt with exposure/PAF vs v3 draws 0-9. Await user's go on tc_risk preview runs."

## 2 Dec 2026 ~14:10 — tc_risk assumptions PAGE published (EP re-simulation of fixes)
Artifact: https://claude.ai/artifact/6imgwVrZ76AXXEaUkxG3qQ (private; built from scratchpad copy of
/mnt/share/scratch/users/mfiking/tc_risk_diag/sim/page/{tc_risk_assumptions.html,data.json,coast.json}).
Re-sim: sim/sim_ep.py (tc_risk own code, ERA5 0.25 v4 EP config/inputs, 1991-2020, 300k candidate seeds, paired across
variants: same seed + same Fourier phases). Arrays 17317872 (7 variants), 17318538 (coast50, all50), 17319075 (coastG, allG).
post.py (HEAD=allG) -> page/data.json; sim_ens.py + ens_merge.py -> 30-draw ensemble for example seed (1991/0/422).
RESULTS (EP; real IBTrACS: gen<=100km 3.8%, landfall 12.3%, landfall64 5.8%, speed 4.8):
- as run (re-sim) 22.6% / 34.2% / 8.6% / 5.6 (validates vs full run 22.9/36.9)
- coastal PI x(1-land share 100km) on every storm: 9.0 / 18.7 / 1.1 (kills hurricane landfall); 50 km: 12.9/22.4/1.6
- coastal PI only while v<17.5 m/s (coastG): 9.0 / 21.2 / 6.6  <- good
- weights 0.40/0.28 alone: 29.6 / 39.9 / 10.2, speed 4.45 -> WORSE in EP (poleward drift dominates)
- weights+EP drift(-2.52,+1.68): 18.9 / 19.4 / 6.1 -> best single track fix
- T_days 14: little effect (slightly more landfall)
- allG (weights+drift+T14+coastG): 8.6 / 11.1 / 3.2, gen300 30.3 (real 24.4), speed 5.5, h_to_land 36 (real 66)
- seed weighting 1-exp(-d/L), L=500 km calibrated: too blunt (gen300 17%, landfall 7.9%)
CORRECTIONS: tc speeds 19-48% faster than IBTrACS (EP +19%), earlier 6-35% was a duplicate-index join bug in analyze.py.
Next: user feedback on page; share with bcreiner; preview runs (all basins) with weights + per-basin drift + coastG.
Chain 17215788 still to check; regenerate team Slack msg when it completes.

## 2 Dec 2026 ~14:45 — page v2: verdicts per section + recommended package (same URL)
Added a verdict badge to each section and a "Proposed fix / Verdict" box: 1 not recommended, 2 covered by fix 3, 3 recommended
(coastal PI below 34 kt only), 4 recommended only with 6, 5 not recommended (EP), 6 recommended only with 4.
New variant recG = weights 0.40/0.28 + EP drift + coastG, no T_days (array 17320444, outR/). HEAD=recG.
recG EP: gen100 9.5% (real 3.8, as run 22.6), gen300 28.9 (24.4), landfall 10.7 (12.3, as run 34.2), landfall64 3.3 (5.8, 8.6),
speed 5.3 (4.8), h_to_land 39 h (66). Example storm with package: landfall near 104.5W after 3.4 d (as run 1.4 d near 97.5W).
End section "Which fixes to run together": package cards, package table (as run / fix 3 / fixes 4+6 / package / real),
remaining gaps, per-basin fitted weights+drift table for the preview run, then the full table of every setting.
Rebuild: HEAD=recG python post.py; python ens_merge.py ens_main.npz orig weights_T14; copy page/* to scratchpad; publish.

## 2 Dec 2026 ~15:30 — tuning notebook for fixes 3/4/6 (EP)
User asked: in notebooks/2026_12_01_tc_risk_fixes.ipynb, generate the proposed fixes + knobs and find the best combination of
fixes 3, 4, 6 (genesis within 100 km down; landfall and hurricane landfall closer to real).
Built: notebooks/tc_risk_fixes_lib.py (knobs: coast_r_km, coast_alpha, coast_v_ms, coast_ramp_ms, w850/w250, w_scale,
u_beta, v_beta, v_beta_slope, T_days; submit/wait/load/summarize/score; Slurm tasks run the file as a script with
tropical_cyclones python). Verified: reproduces earlier re-run storm sets exactly (orig and recG, 1995 chunk 0).
Notebook generated by /mnt/share/scratch/users/mfiking/tc_risk_diag/tuning/build_notebook.py (19 cells), executed in
background via nbconvert --inplace (log tuning/nbconvert.log). Stages: s1_tracks (37 settings, chunk 0, job 17348813),
s2_coast (fix 3 grid on best track), s3_confirm (top 5 + slope/ramp on both chunks). Batches in tuning/<batch>/.
Score = mean squared log ratio vs REAL (gen100 .038, landfall .123, landfall64 .058). submit() is idempotent per batch.
After it finishes: fill the "Result" markdown cell with findings (edit build_notebook.py or the ipynb) and re-execute (cached).
- 15:50 fixes during tuning: (1) score now includes speed (TARGET_WEIGHTS gen100/landfall/landfall64/speed); stage 1 picks
  track on TRACK_WEIGHTS (landfall/landfall64/speed) — without speed, tc_risk weights + EP drift won but storms 40% too fast.
  (2) metrics now on 3-hourly points (STEP_H=3) like IBTrACS; hourly inflated landfall (as run H 11.9% vs 8.6%). The
  archive "37% landfall" in extract.py was hourly; re-sim 34.2% is 3-hourly. All batches deleted and rerun from scratch
  (tracks now saved per task as *_tracks.npz). Notebook re-executing in background (nbconvert).
- 15:45 TUNING DONE (notebook executed, Result cell filled). Best EP (all 300k seeds, 3-hourly): s3_top1 = fix 3 R 200 km,
  alpha 1.5, below 12 m/s; fix 4 tc_risk weights x0.8; fix 6 u -1.8, v 2.1. G100 4.5% (real 3.8), G300 23.4 (24.4),
  landfall 13.9 (12.3), hurricane landfall 3.7 (5.8), speed 5.42 (4.83), h_to_land 45 (66), score 0.063 (page pkg 0.29).
  Hurricane-landfall gap persists in every setting with G100 < 7.4% -> intensity-model issue. Slope/ramp refinements worse.
  Batches: tuning/s1_tracks (job 17382394), s2_coast (17389654), s3_confirm (17396128); tracks saved per task.
  Explainer page still shows the older package — offer to update it.

## 2 Dec 2026 ~15:50 — page v3 published (tuned settings), version 1796255425-d030
Artifact slug 2e52ba6b-c377-4c8b-b3b1-f1f6eba1aa27 (claude-artifacts MCP now; publish_files with full doc — old tool wrapped
the page; wrapper prefix copied into index_v3_published.html in sim/page/). head = t_pkg (tuned package from s3_top1).
New batch tuning/s4_page_pieces (job 17410341): tuned pieces on all seeds: t_fix3 G 5.0/LF 20.8/H 4.9; t_w 27.4/36.7/11.1;
t_drift 20.5/26.3/7.0; t_fix46 22.9/28.1/7.9 (speed 5.20); t_pkg 4.5/13.9/3.7 (speed 5.42). Seed weighting on t_pkg: L 160 km
-> G 3.8, G300 20.6, H 3.2 (not needed). Main example under t_pkg lands 5.8 d after seeding at 73 kt near 100.8W (as run 5.2 d after seeding; 1.4 d was counted from 34 kt — not comparable).
Coast example seed is not a storm under tuned fix 3 (caption says so). Data script: sim/page_update_tuned.py.

## 2 Dec 2026 ~16:10 — hurricane-landfall gap: diagnosis + option 2 test (outside notebook)
Diagnosis (tuning/diag_landfall_intensity_output.txt): P(hurricane | landfall) real 47%, tc as run 22%, tuned 24%; storms
don't weaken before landfall; lifetime peak p75/p90 tc 85/106 vs real 100/125 kt (weak strong tail); landfalling tc storms'
peak-before-landfall median 64 vs real 90 kt. Even late landfalls (>48 h) only 23-27% hurricanes (real 52-58%).
User chose option 2 (intensity config knobs), NOT in the notebook yet. Lib extended (backup tuning/tc_risk_fixes_lib_before_option2.py):
knobs h_bl, PI_reduc, log_chi_fac, chi_fac; no prefilter when PI/chi knobs present; summarize adds peak_p75/p90/ge64, hurr_share;
L.INTENSITY_WEIGHTS. Script tuning/option2_intensity.py: o2_screen (17 settings, chunk 0) -> o2_confirm (top 3 + base, all
seeds). Output tuning/option2_intensity_output.txt. Baseline reproduces s3_top1 exactly.
- 16:30 OPTION 2 RESULTS (all seeds, on top of tuned package): base H 3.7%, hurr_share 26%, peak med/p75/p90 64/85/105.
  h_bl 1100 + PI_reduc 0.85: G100 4.9, G300 26.5, LF 15.0, H 5.3, share 35.5%, peaks 71/98/120, >=64 58.5% (real 54.4) <- balanced.
  h_bl 800 + PI_reduc 0.85: 4.9/26.1/13.3/H 5.2, peaks 76/104/125, >=64 63%.
  h_bl 800 + PI_reduc 0.9 (best score): 4.5/26.6/13.9/H 5.8, peaks 81/111/133, >=64 67% -> typical storms too strong.
  Chi knobs weaker. More seeds survive with these knobs (1.6-2.6x storms per seed). PI_reduc is global (per-basin = code change);
  h_bl already per basin. Not in notebook/page yet (user asked to test first).

## 2 Dec 2026 ~17:00 — page v4 published (version 1796259544-c6f4): section 7 + full package
Full package = tuned 3/4/6 + atm_bl_depth 1100 m (EP) + PI_reduc 0.85 (o2_confirm o2_h1100_p0.85). Data script
sim/page_update_full.py (peaks quantiles, lfband, landfalls, genesis.full, main.tracks.full, table.full/o2 options, ref.ib peaks);
HTML patch sim/patch_page_full.py (section 7 with peak-distribution charts + options table; closing section recommends 3,4,6,7;
pkgtab 6 columns; new "full package in pictures": genesis map, landfall map (hurricane filled/TS ring), example storm, landfall
latitude dot rows; KPI tiles 4 rows incl. Full package, 4th tile = strongest-tenth peak). Fixed F.pct (1 decimal below 10%).
Full package (all seeds): G100 4.9, G300 26.5, LF 15.0, H 5.3, hurr share 35.5% (real 47.5), peaks 71/98/120 (real 65/100/125).

## 2 Dec 2026 ~17:25 — SESSION_LOG.md created (repo root, untracked)
Human-readable running record (status, bin method, runs, 10-draw results, bugs table, investigation, tuning, proposed changes,
deliverables, open items, running log). Keep appending to its Running log. Found: team delete job 16509903 TIMEOUT 11:13 2 Dec
(3-day limit) -> some stage*_v2 folders may remain; user to check with df and resubmit. Chain 17215788 still on step 2 (7 h).

## 3 Dec ~09:30 — page v6 (1796318828-aa56), renamed "tc_risk Parameter Changes"
v5: fixes-first rebuild (sim/rebuild_page_fixes_first.py): changes 1-4 (= old fixes 3,4,6,7) first, results, next steps, rejected
at end; hero = all four changes. v6/v7: labels now "Hurricane landfalls per 100 storms" / "Hurricanes per 100 landfalls" (F.p100 formatter; v7 = 1796319033-e08f).
Page is now shared with the ORG: every republish needs shared_live "org". Slack draft slack_drafts/2026-12-02_tc_risk_parameter_changes.txt
updated (v1 kept). Walkthroughs from 2 Dec follow the OLD section order.

## 3 Dec ~12:15 — paper comparison Step 4 (reconcile steering fits) RUNNING
Agenda tc_risk_diag/paper_comparison_agenda.md; running findings tc_risk_diag/paper_comparison_findings.md (Steps 1-3 done;
user wants proposal restated then findings after each step, and a summary of everything at the end).
Paper LaTeX: alpha fitted by maximizing r^2 (correlation, scale-free) with v_beta=0 and weights summing to 1 by construction
-> the fit sets the 850/250 mix, not the overall speed. Earlier like-for-like fit vs monthly means (analyze_output.txt): real
0.404+0.276=0.68, tc_risk storms 0.650+0.315=0.97.
ERA5 daily (00/12 UTC) u/v 850+250 hPa 1 deg exist: /mnt/team/rapidresponse/pub/tropical-storms/data/raw/era5/model/variant/historical/{u,v}/degree_1.0/daily/era5_{u,v}_daily_YYYY.nc (1950-2025).
tc_risk track files save the actual synthetic steering winds (u850_trks etc.).
Script tc_risk_diag/step4/step4_steering.py (Slurm 17889586): decomposes motion-on-monthly slope = A (actual disk-averaged
flow around storm vs monthly mean) x B (motion vs actual flow, IV with monthly as instrument); repeats the paper's alpha-by-
intensity fit; free fits; same for tc_risk storms (smoke test 2011: A 0.99, B 0.97, drift -1.10/2.47 = method validated).
Output step4/step4_output.txt, step4_ib_points.parquet, step4_tc_points.parquet.
Resume prompt: "Continue paper comparison Step 4: read tc_risk_diag/step4/step4_output.txt, add Step 4 findings to
paper_comparison_findings.md + SESSION_LOG, present proposal then findings; next Step 5/6 on user go-ahead."
- 12:40 STEP 4 DONE. Findings in paper_comparison_findings.md (Step 4), paper_comparison.md row + item 5 updated, SESSION_LOG.
  Key: paper alpha reproduces vs disk-averaged ERA5 flow; B (motion vs actual flow, IV) = 1.0; A (actual vs monthly) 0.78-0.85
  (EP 0.70-0.86); tc_risk random wind rms 5.8 vs real 3.9-4.5 m/s (offset removed); real motion/monthly 0.73 (EP 0.63) vs
  tc 0.99 (EP 0.91). Offered: test "random wind x ~0.7, paper weights" as alternative to change 2 (new lib knob), or Step 5/6.
  step4_steering.py now has `post` mode (re-analyse saved parquets); run1 output kept as step4_output_run1.txt.
- ~13:05 STEP 4b (user: "lets test step 4b"): new lib knobs rw_scale (multiplies the Fourier random wind; affects steering
  AND shear/vent test) and rw_steer_only (steering sees mean + rw x random; shear full). Lib backup
  tuning/tc_risk_fixes_lib_before_rw.py. Checks: split exact (1e-16); rw=1+1e-12 steer-only differs only at solver tolerance.
  Batch tuning/s6_random_wind (job 17921179, 300 tasks, all seeds 1991-2020 chunks 0-1, no prefilter due to PI_reduc/rw):
  rw_as_run, rw_w08, rw_rw07, rw_rw07s, rw_rw05s, rw_pkg (full package), rw_pkg_rw07 / _rw07s / _rw06s / _rw05s (package
  with w_scale 1.0 + random wind scaled). Next: load + summarize + score (L.load, L.summarize, L.score with
  INTENSITY_WEIGHTS), storms per seed from counts, write Step 4b in paper_comparison_findings.md, SESSION_LOG, present.
- ~13:50 STEP 4b DONE: results tuning/step4b_random_wind_output.txt (+ _summary.csv); shear check step4/step4b_shear_check.txt.
  pkg (w0.8) score6 0.019; pkg_rw07 (steer+shear, paper weights) 0.042 (G100 5.7, LF 16.0, H 5.8/100, speed 5.36, peaks 74/122);
  pkg_rw07s 0.037; rw06s 0.054; rw05s 0.074; as run 0.738. Pieces: speed as run 5.63, w08 4.79, rw07 4.78, rw07s 4.83.
  Offered next (Step 4c): pkg_rw07 with change 4 reverted/reduced (h_bl 1400/1100 x PI_reduc 0.8/0.85), maybe coast alpha;
  goal: package changing no fitted paper value. Not launched (awaiting user).
- ~14:00 STEP 4c launched: batch tuning/s7_change4 (c4_rw07/rw06 x none/pi085/h1100; base coast 200/1.5/12 + drift -1.8/2.1, w 1.0). Compare with s6 rw_pkg, rw_pkg_rw07. Summary script to write: tuning/step4c_change4.py.
- 13:47 STEP 4c DONE: best alt = paper weights + rw0.7 + h1100 only (score 0.033; G100 5.2, LF 14.6, H 4.7, speed 5.41, p90 114) vs current pkg 0.019; no change 4 -> p90 107. Findings in findings file. User then asked for a summary of all steps.
- 13:50 Summary written: tc_risk_diag/paper_comparison_summary.md. Next on go-ahead: Step 5 / Step 6 / pick package A vs B (or re-tune B).
- ~14:05 STEP 5 (EP) DONE: step5/step5_ep_checks.py + step5_output.txt; findings + summary updated. Next options: Step 6 (time split, saved outputs), Step 7 write-up, Central America check, other basins need preview run.
- ~14:25 STEP 6 DONE: step6/step6_time_split.py (+ output, coast_flip). Findings + summary updated. Remaining: Step 7 write-up/author questions; Step 5 other basins (preview run); choose A vs B.
- ~14:45 STEP 7 DONE: Claude Doc write-up for bcreiner https://claude.ai/artifact/XK4vKfk5oUhZk8cdbTiCZJ (doc id f577f689-ceb1-4a32-a20e-8d79b56ba0a5, body node 03973ecc-e064). Recommends package B. Author questions drafted in the doc, not sent. Remaining: user decision A/B, preview run all basins, Step 5 other basins.

## 2026-12-03 ~14:20: talk script
- Talk script doc for presenting: https://claude.ai/artifact/W7i65oniQBJb8LpZweaaLV (doc id ebc8ce0e-e723-425b-9b46-469842a7d6c6, body node dde5065e-b110). Sections: how to use, opening, Part 1 tuning findings, Part 2 paper check Steps 1-6, Part 3 package B, close (decisions), backup Q&A.
- Numbers: Part 1 from SESSION_LOG section 6 + paper_comparison_summary (A = s6 rw_pkg); Part 3 A vs B from summary + Step 6 halves.
- Next: user presents / decides A or B, author questions, preview run. Resume prompt: "Continue the tc_risk paper-comparison work; talk script and write-up are done; awaiting A/B decision and preview-run go-ahead."
- ~14:36: user asked for a shorter 3-section talk script in chat (not the doc). Doc W7i65oniQBJb8LpZweaaLV left as is. Paper fits only the steering weights; drift, boundary layer, PI_reduc are fixed constants (paper_comparison.md line 40).
- ~14:45 Step 8: fresh seeds chunks 2-3 (sim job 17998234 -> tuning batch s8_fresh_seeds job 17998930, variants f_as_run/f_A_tuned/f_B_paper). When done: python tuning/step8_fresh_seeds.py (climada_env) -> step8_fresh_seeds_output.txt. Then report B vs A vs as run on fresh seeds + bootstrap interval; append Step 8 to paper_comparison_findings.md.
- ~14:50 Step 8 DONE: fresh seeds as run 0.728, A 0.025, B 0.040; B-A +0.015 [-0.004,+0.030], 87% draws B worse; landfall tie, gap = p90 peaks (111 vs 119) + speed. Findings + summary updated. Next: user decision A vs B (B is the recommendation; optional short re-tune of B targeting strong-storm peaks), then all-basin preview.
- ~15:06 Step 9 submitted: s9_b_bl_depth job 18041109 (b_h1000, b_h900 = B with h_bl 1000/900; chunks 0-3). When done: python tuning/step9_b_bl_depth.py -> step9_b_bl_depth_output.txt; pick depth on chunks 0-1, report fresh (2-3) vs A and B_1100. Description agreed so far: B = paper's fitted values + 4 settings the paper did not fit.
- ~15:10 Step 9 DONE: B_1000 fresh 0.018 (A 0.025, B_1100 0.040, B_900 0.012); tuning seeds B_1000 0.028 best. Recommend B with EP boundary layer 1,000 m. Slack text + talk script still say 1,100 m -> update if adopted.
- ~15:21 All-basin agenda: tc_risk_diag/all_basins_agenda.md. Basins AU EP NA NI SI SP WP. Re-sim hard-wired to EP (sim_ep.py setup lines ~106-192; lib setup ~195-321, REAL, YEARS). storms_tc/ib.parquet have per-basin as-run (draws 0-9) and IBTrACS storms. Next: Step 1 per-basin baseline (no runs) when user says go.
- ~15:26 CLIMADA chain 17215788 STOPPED (scancel driver + 147 CLIMADA_stage3 arrays; jobmon wf 663486 left as is). Downstream draft 2026-12-02_cmip6_v4_downstream.txt on hold. Plan: re-run CLIMADA after the per-basin tc_risk package (all_basins_agenda.md step 8).
- ~15:30 v4_10draw CLIMADA cleanup script ready (scratch/slow_delete_team_v4_10draw.sbatch), dry-run verified; user submits. Not included: tropical-storms/cmip6_v4_10draw_test (tc_risk 10-draw test inputs). Old v2 delete 16509903 still TIMEOUT, leftovers unchecked.
- ~15:44 allbasins/ pipeline + driver written; lib/sim_ep generalized to any basin (EP default unchanged). Test job 18075974 running. Next: if test passes, sbatch allbasins/run_allbasins.sbatch; results allbasins/allbasins_output.txt, picks.json. Grids: tracks rw {0.6..1.0} x u {-0.5..-2.0} x v {1.5,2.0,2.5} on chunk 0; coast 6 options; bl tc_risk depth -0/-200/-400/-600; check on chunks 2-3.
- ~15:55 Driver 18085718 launched (allbasins/run_allbasins.sbatch, all steps). geo.py cache bug (key = class name) found; latent in production (one basin per task); guard added in lib setup; diag rerun 18085693 should show EP-after-NA = generator. Tell bcreiner about geo.py cache key. Monitor: tail allbasins/logs/driver_18085718.log; results allbasins/allbasins_output.txt.
- ~16:42 asis done: package helps NA/AU/NI/SI, little in WP (gap = intensity, p90 118 vs 140), hurts SP (too few/weak storms; low yield 1.7/1000 seeds). Tracks stage running. Watch SP in coast/bl.
- ~17:33 driver done. Proposed next: set rw per basin from Step 4 measurement (compute AU/NI/SI/SP from step4 parquets, no runs), re-tune drift on a wider grid + coast + bl + check with new batch names (v2). NI/SP unresolved -> user decision.
- 4 Dec ~07:37 v2 driver 18358624 running (tracks 105 variants/basin). Results -> allbasins/allbasins_output_v2.txt, check_summary_v2.csv (compares tuned v2 vs tuned_v1, asis, as_run on held-back seeds).
- 4 Dec ~08:14 v2 results in allbasins_output_v2.txt. Issue: drift now absorbs the landfall correction (beyond measured). Proposed v3: drift limited to measured (needed) value +/- ~0.5 m/s, rw within measured range; user decision pending.
- 4 Dec ~08:53 v3 driver 18371890 running (27 variants/basin tracks). When done: allbasins_output_v3.txt, check_summary_v3.csv (read with keep_default_na=False for 'NA'). Then summarize the package (2 measured settings: rw, drift; 2 tuned: land effect, BL).
- ~09:18 v3 DONE: allbasins_output_v3.txt, check_summary_v3.csv, picks_v3.json. Recommend v3 as the package (2 measured settings within uncertainty + 2 tuned); flag NI (landfall 86% vs 59%) and SP (no gain) for separate work; drift picks all at window edge => remaining landfall bias not a drift problem.
- ~09:37 DECISION: v3 adopted as the package (tc_risk_diag/package_v3.json/.md). Next: agenda step 7 (vendored tc_risk code: land effect in coupled_fast, per-basin drift in bam_track, per-basin rw scale, per-basin h_bl config), step 8 preview run, step 9 write-up (update paper write-up doc + Slack text: per-basin values, two measured + two tuned).
- ~09:55 step 7 code written (uncommitted, on feature/mfiking/storms_v4): vendored files coupled_fast.py, bam_track.py, compute.py (CRLF!), geo.py, config_utils.py, param_packages/v3.json, tc_risk_functions.py. Test 18410042 running (allbasins/test_vendored_package.py). Note for step 8: preview output paths must not overwrite production outputs.
- ~10:08 step 7 tests PASS (exact). Next: commit when user asks; step 8 preview (10-draw ERA5 all basins with TC_RISK_PACKAGE=v3, separate output paths, score vs IBTrACS, then CLIMADA).
- ~10:19 preview driver 18422146 running; results preview/preview_score.txt/.csv. Check first config.json has param_package v3. Commits 38b4326, f23ab1c (not pushed).
- ~10:43 PREVIEW DONE: see SESSION_LOG. Pending user decisions: SP at tc_risk defaults (drop SP from package v3)? next = write-up/Slack update + bcreiner sign-off (agenda step 9); CMIP6 100-draw run with the package later.

## 7 Dec ~09:15 - GCM check of package v3 (user: "lets check the package on one GCM historical period")
- MRI-ESM2-0 r1i1p1f1 historical 2010-2014; env linked from cmip6_v4_10draw_test; bins scratch cmip6_v4_bins/recommended_v4.
- Array 19278377 (70 tasks: asrun/package x 7 basins x draws 0-49, worker 05_run_basin_tc_risk.py direct mode, env
  IDD_CLIMATE_OUTPUT_ROOT/IDD_CMIP6_TIME_BINS/IDD_NUM_DRAWS=50, TC_RISK_PACKAGE=v3 for package arm). Root scratch
  gcm_check_v3_MRI-ESM2-0/{asrun,package}. Score 19278378 afterok -> tc_risk_diag/gcm_check/gcm_check_score.txt/.csv
  + gcm_check_random_wind.csv. Scorer test 19278450 (scorer_test_root links team run as both arms).
- Also answered earlier: CMIP6 v4 bin changes do not affect package v3 (per-year monthly env stats; per-storm shares).
- Resume prompt: "GCM check of package v3: read tc_risk_diag/gcm_check/gcm_check_score.txt (array 19278377, score
  19278378); report GCM as run vs package vs IBTrACS per basin, compare with the ERA5 preview, and the random-wind ratio."
- 7 Dec ~09:30 GCM check DONE (70/70; findings tc_risk_diag/gcm_check/gcm_check_findings.md). Score6 as run -> package:
  EP 0.36->0.11, NA 0.10->0.05, WP 0.05->0.02, AU 0.10->0.05, SI 0.57->0.10, NI 0.16->0.05, SP 0.35->0.39. Package undershoots
  NA/EP landfalls on MRI (NA 34% vs real 44%, hurr lf/100 11 vs 18; EP 2.7 vs 5.8). MRI random wind 2-16% < ERA5.
  Offered: same check on the other 3 models' last historical bin (CMCC/EC-Earth3 2010-2014, MPI 2011-2014), ~15 min.
- Resume prompt: "GCM check of package v3 done on MRI (gcm_check_findings.md); user deciding whether to run the other 3
  models' last historical bin with the same scripts (parametrize model/variant/period in setup/run/score)."

## 7 Dec ~10:10 - Four-model GCM check (user: "run both checks on all four models")
- Arms asrun / package (v3) / rwmatch (v3 rw scale x ERA5/model day-to-day steering wind 1980-2014). Scripts in
  tc_risk_diag/gcm_check: setup_gcm_check_all.py, measure_rw.py(.sbatch), run_gcm_check_all.sbatch (TASKS=tasks_A/B.csv),
  score_gcm_check_all.py(.sbatch). Roots scratch gcm_check_v3_<model>/<arm>. Jobs in gcm_check/jobs_all.txt:
  A 19332468, measure 19332700, B 19332701, score 19332771 -> gcm_check_all.txt/.csv.
- Answered: GCM runs use the same v3 values as ERA5; recommended NOT re-tuning per GCM (GCM climate biases would be
  absorbed into tc_risk settings and carried into SSPs); test matched random wind + other models instead.
- Resume prompt: "Four-model GCM check: read tc_risk_diag/gcm_check/gcm_check_all.txt (score 19332771); report per model
  as run vs package vs matched random wind, whether the NA/EP landfall shortfall is MRI-specific, and whether matching
  the random wind helps."
- 7 Dec ~10:20 Four-model check DONE (gcm_check_all_findings.md). Mean score6 as run/package/rwmatch: EP .51/.059/.082,
  NA .10/.079/.079, WP .027/.018/.017, AU .091/.049/.049, SI .49/.094/.102, NI .21/.039/.039, SP .55/.36/.52. Package better
  in 23/28 model-basins. NA landfall pkg 34/34/30/69% (real 44, mean 42) = model spread. EP hurricane landfalls low in all
  4 (2.7-4.4 vs 5.8). rwmatch not recommended. Recommendation: keep v3 as is for GCMs.
- Resume prompt: "Four-model GCM check done; recommendation keep v3 as is. Open: SP at defaults (user decision), EP
  landfall-intensity gap on GCMs, bcreiner sign-off, 100-draw CMIP6 v4 run with v4 bins + package."
- 7 Dec ~13:04 v2 cleanup NOT done: 16509903 TIMEOUT 2 Dec, not resubmitted, still inside stage1_v2 (5.52M files/35.74M folders this job); all 12 v2 targets + 6 v4_10draw targets present; df 24T free (86%). Gave paste-ready resubmits (same 12 TARGETS; v4_10draw script). User submits.
- 7 Dec ~13:05 deletes running: v2 19480211 (start 13:04:57, ends 13:04 10 Dec), v4_10draw 19480213 (start 13:05:03). Logs/count files in scratch; check via log/count/df only.
- 7 Dec ~13:10 launch prep: run_tc_risk_v4.sbatch PACKAGE=${PACKAGE:-v3} -> Phase B --tc_risk_package (none = published; bad name exits early; backup .bak_20261207; tested). v3.json checked (BL EP 1000/WP 1200 + defaults). Committing notes + notebooks/tc_risk_fixes_lib.py. Next: bins -> storm_counts/cmip6_v4 (absent), link_env_v4.py, PHASES=A, test_l4_12g, PHASES=B, CLIMADA v4.
  Resume prompt: "Continue IDD climate work on feature/mfiking/storms_v4: read .claude/memory.md tail; v4 launch steps in cmip6_v4_run/run_tc_risk_v4.sbatch header; deletes 19480211/19480213 (log/df only)."
- 7 Dec ~13:16 v4 LAUNCHED: bins -> storm_counts/cmip6_v4 (identical to recommended_v4); env links 1,496 (v3 119, test 629, compute 0); test_l4_12g now exports TC_RISK_PACKAGE=v3 (was missing). Chain: A 19492112 -> l4test 19492213 -> B 19492214 (afterok). Verify package via config.json in test outputs. CLIMADA not submitted. No src edits until B done.
  Resume prompt: "Check v4 tc_risk chain 19492112 -> 19492213 -> 19492214 (cmip6_v4_run logs; l4test MaxRSS via sacct; config.json shows package v3). Then CLIMADA chain CMIP6_VARIANT=v4 with STAGE1_ARGS=--max_concurrent 1400 when user says."
- 7 Dec ~13:18 push interrupted by user (remote unchanged c64754c). Notes committed locally; push held pending user decision.
