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
