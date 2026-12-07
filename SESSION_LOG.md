# Session log: CMIP6 v4 bins and tc_risk parameter changes

Running record of the working session on branch `feature/mfiking/storms_v4` (1–2 Dec 2026). Newest entries go at the
bottom of [Running log](#running-log). The detailed, machine-oriented notes are in `.claude/memory.md`.

Last updated: 7 Dec 2026, 13:10 PST.

## Where things stand

| Item | Status |
|---|---|
| CMIP6 v4 bin method | Implemented and committed (`ee456a9`). Awaiting bcreiner's sign-off. |
| CMIP6 v4 10-draw test, tc_risk | Done (job 17119071, 1 h 34 min, 0 failures). |
| CMIP6 v4 10-draw test, CLIMADA | **Stopped 3 Dec** (user decision: tc_risk settings will change). Chain 17215788 and its 147 stage-3 task arrays cancelled during step 2 (admin 0 PAFs, jobmon workflow 663486). Partial stage-3 outputs left on disk. |
| Team deletes (old `climada/output/stage*_v2`; 10-draw CLIMADA outputs) | 16509903 hit its 3-day limit on 2 Dec while still in `stage1_v2`. **Resubmitted 7 Dec:** v2 = 19480211, 10-draw = 19480213 (both running, limits end 10 Dec ~13:05). Check with logs and `df` only. |
| tc_risk parameter changes | Package v3 adopted 4 Dec, committed (`38b4326`, `f23ab1c`), checked on ERA5 and four GCMs (7 Dec). Launch script passes it to Level 4 by default (`PACKAGE=v3`). |
| Explainer page | v4 published, private: https://claude.ai/artifact/6imgwVrZ76AXXEaUkxG3qQ |
| Team messages | Drafts in `/mnt/share/scratch/users/mfiking/slack_drafts/` (see [Deliverables](#deliverables)). |

## 1. CMIP6 v4 bin method (1 Dec)

Recommended method (`00_create_cmip6_time_bins.py --fixed`):
- use only years with GCM data;
- multipliers from 1980–2014, when IBTrACS is complete;
- multiply raw counts first, then floor each bin's final count at 1;
- find breakpoints per basin on raw counts, with GL left out.

Periods are cut at the union of all basins' breaks: 748 periods (131 of them one year long), against 524 in v3.

Code (commit `ee456a9`):
- `--breaks_by {shared,basin}`, `--ref_years`, `--fixed` in the bin script;
- `--l4_memory` and `--l2_day_memory` in `00_orchestrator.py`;
- `CMIP6_VARIANT` `v4` and `v4_10draw` in `climada/main/source_config.py`.

Run plan for the 100-draw run: Level 4 at 12G with a cap of 4,000 tasks; Phase A (Levels 1–3) at a cap of 1,500 with
daily regrid at 32G; about 50 TB of memory at once; about 3.5–6.5 h. Launch kit: `/mnt/share/scratch/users/mfiking/cmip6_v4_run/`.

## 2. Model runs

| Job | What | Result |
|---|---|---|
| 17119071 | CMIP6 v4 10-draw tc_risk (Phase A wf 663302, Phase B wf 663303) | Done 1 Dec 22:01. 5,236 storm tasks at 12G, peak 6.2 GB, 0 failures. |
| 17119072 | CLIMADA chain, v4_10draw | Failed at step 1 (count bug, see below). |
| 17215788 | CLIMADA chain resumed from step 1 | Running (step 2). |
| 17317671 | EP re-run of tc_risk fixes, first try | Crashed at the first storm (shape bug). |
| 17317872 | EP re-run, 7 settings, 300,000 seeds | Done. |
| 17318538 | EP re-run, coastal fix at 50 km | Done. |
| 17318996 | EP re-run, coastal fix below 34 kt | Cancelled (variable-name bug); rerun as 17319075. |
| 17319075 | Coastal fix below 34 kt, alone and with track fixes | Done. |
| 17320444 | First recommended package (page v2) | Done. |
| local | 30 random-wind draws of one seed (ensemble) | Done. |
| 17348813, 17365390, 17378578 | Tuning, first pass | Discarded: measured on hourly positions. |
| 17382394, 17389654, 17396128 | Tuning stages 1–3, 3-hourly | Done. |
| 17410341 | Tuned fixes run one at a time | Done. |
| 17464187, 17466382 | Intensity settings (option 2): screening, then confirmation | Done. |

## 3. 10-draw CMIP6 v4 test results

- **Storm counts:** tc_risk made exactly the requested number of storms in all 5,236 basin-periods.
- **Storm intensity** is unchanged from v3.
- **Storms per year, 1970–2014:** v3 85.3, v4 90.2. IBTrACS is about 89 once complete.
- **NA under ssp585 (2081–2100 vs 1970–2014):**

  | | v3 | v4 |
  |---|---|---|
  | Draw-table weighted | 1.10× | 1.53× |
  | Median over runs | 0.84× | 0.61× |

  The production draw table gives CMCC, EC-Earth3 and MPI 84% of the weight.
- **Downstream storm counts (production-weighted):**

  | Basin | Change | Main cause |
  |---|---|---|
  | NA | ×1.6–2.6 | basin counts (+ bin method in the future) |
  | EP | ×0.75–0.80 | basin counts |
  | AU | ×0.80–0.86 | basin counts |
  | SP | ×1.4–1.8 | basin counts |
  | WP | ×0.90–0.94 | bin method (1980 factors) |
  | SI | ×1.18–1.27 | bin method (1980 factors) |
  | All basins | ×1.00–1.07 | |
- **Approximate deaths** (shipped estimates rescaled by storm counts):

  | | Change |
  |---|---|
  | Global, after raking | −3% to +2% |
  | Global, before raking | +3% to +16% |
  | USA, ssp245 2041–60 | +46% |

## 4. Bugs found and fixed

| # | Bug | Effect | Fix |
|---|---|---|---|
| 1 | CLIMADA count scripts needed the draw-0 stage 1 store for every basin-period; v4's one-year periods leave some draws empty | Chain 17119072 failed at step 1 | Fall back to the first draw with a store (`generate_storm_draw_admin{0,1}_count.py`, commit `5b3700e`); chain resumed as 17215788 |
| 2 | `downstream_counts.py` KeyError 'ALL' | Script failed | Totals built with groupby + concat |
| 3 | IBTrACS 6-hourly step index used `np.round` on 3Z offsets | Broke lags; random-motion persistence looked like 0 | Absolute step `datetime64[h] // 6` |
| 4 | Concatenating the tc_risk and IBTrACS motion tables kept duplicate row labels | Forward speeds wrong (reported 6–35% too fast; really 19–48%, EP +19%); one noise table invalid | `reset_index` before joins; numbers corrected |
| 5 | Coastal survival compared against an approximate seed placement | EP coastal seeds reported to survive 3.0× the average | Reproduced tc_risk's exact placement: 2.1× |
| 6 | `tc_wind.axi_to_max_wind` returns shape (1, n) | Re-run array crashed at the first storm | `reshape(-1)` |
| 7 | Slurm array piped through `grep` | Failed tasks showed COMPLETED; logs stayed empty | `exit ${PIPESTATUS[0]}`, `grep --line-buffered` |
| 8 | Variable `base` reused in `run_one` | Coastal-fix run crashed | Renamed |
| 9 | Tuning score ignored forward speed | Picked tracks 40% faster than real storms | Speed added to the score; stage 1 uses a track score |
| 10 | Tuning measured landfall on hourly positions; IBTrACS is 3-hourly | Hurricane landfall as run read 11.9% instead of 8.6%; the full run's "37% landfall" is also hourly (34% at 3-hourly) | Measures on 3-hourly positions (`STEP_H = 3`); all tuning rerun; page text fixed |
| 11 | Explainer page rounded percentages to whole numbers | 3.8% showed as "4%" | One decimal below 10% |
| 12 | Page arrowheads used `context-stroke` | May not render in some browsers | Explicit coloured markers |

Operational notes: `jobmon workflow status` shows zeros (use sacct by job name). The CLIMADA chain's main log only
shows `=====` lines (read `climada_chain_step<N>_*.log`).

## 5. tc_risk investigation (East Pacific focus)

tc_risk (ERA5 0.25° v4, draws 0–9) vs IBTrACS, 1980–2025:

| | tc_risk | Real |
|---|---|---|
| Genesis within 100 km of land | 23% | 4% |
| Centre crosses land | 34% (3-hourly) | 12% |
| Forward speed | 19% faster | |
| Random wind push | 37% stronger, persists about twice as long | |
| Steering weights, fitted against monthly-mean winds | sum to 0.97 | sum to 0.68 (0.40 + 0.28) |

Six assumptions explain the first three behaviours:

1. Seeds are scattered at random over the ocean.
2. A seed survives on the conditions at its centre, and coastal water has the best conditions.
3. Land only counts once the centre is fully over it.
4. Storms move at 100% of the steering wind.
5. The random wind is mostly one slow 20-day wave.
6. One drift for every basin and latitude.

A seventh came out of the tuning:

7. Storms strengthen too slowly and stop short. The strongest tenth peak at 106 kt against 125 kt, so landfalls are
   rarely hurricanes.

Checked and not causes: the latitude filter, the seed re-draw quirk, seeds placed on the coastline.

## 6. Re-simulation and tuning

Every setting goes through tc_risk's own code (vendored copy) with the ERA5 0.25° v4 EP inputs, 1991–2020. The same
300,000 candidate seeds, each with its own random wind draw, go through every setting. As run, the re-run reproduces
the full run.

**First round** (fixed guesses):
- **Coastal PI penalty on every storm:** fixes genesis but removes most hurricane landfalls (1.1%).
- **Penalty only below 34 kt:** keeps them (6.6%).
- **Steering weights alone:** make EP worse (landfall 34% → 40%).
- **EP drift:** the largest single track improvement.
- **`T_days` 14 and seed weighting:** little effect, or overshoot.

**Tuning** (`notebooks/2026_12_01_tc_risk_fixes.ipynb`, helper `notebooks/tc_risk_fixes_lib.py`):
- Three stages, 84 settings, screened on half the seeds and confirmed on all.
- Scored on genesis within 100 km, landfall, hurricane landfall and forward speed.
- No combination of fixes 3, 4 and 6 brought hurricane landfall above 5% without at least 7% of storms forming within
  100 km of land.

**Intensity settings** (option 2, outside the notebook for now; `tuning/option2_intensity.py`):
- 17 combinations of boundary-layer depth, `PI_reduc` and the dry-air settings.
- Chosen: `atm_bl_depth` 1,100 m with `PI_reduc` 0.85.

| EP, same seeds, 3-hourly | Real | As run | First package (page v2) | Tuned 3 + 4 + 6 | Full package |
|---|---|---|---|---|---|
| Genesis within 100 km | 3.8% | 22.6% | 9.5% | 4.5% | 4.9% |
| Genesis within 300 km | 24.4% | 38.2% | 28.9% | 23.4% | 26.5% |
| Centre crosses land | 12.3% | 34.2% | 10.7% | 13.9% | 15.0% |
| Landfall as a hurricane | 5.8% | 8.6% | 3.3% | 3.7% | 5.3% |
| Landfalls that are hurricanes | 47% | 25% | 31% | 27% | 36% |
| Forward speed (m/s) | 4.8 | 5.6 | 5.3 | 5.4 | 5.3 |
| Hours from 34 kt to landfall | 66 | 24 | 39 | 45 | 42 |
| Peak wind, typical / strongest 10% (kt) | 65 / 125 | 65 / 109 | – | 64 / 106 | 71 / 120 |

## 7. Proposed tc_risk changes

Run these together (page numbering in brackets):

1. **Coastal PI for developing storms [fix 3]** (code, `coupled_fast.py`): PI × max(0, 1 − 1.5 × share of land within
   200 km), only while the storm's wind is below 12 m/s.
2. **Steering weights [fix 4]** (config): tc_risk's weights × 0.8:
   - `y_alpha = [0.136, 0.664]`;
   - `m_alpha = [0.002, −0.002]`;
   - `alpha_min = [0.176, 0.472]`;
   - `alpha_max = [0.328, 0.624]`.
3. **Drift per basin [fix 6]** (code, per-basin `u_beta` / `v_beta`): EP 1.8 m/s west, 2.1 poleward. Use only together
   with change 2.
4. **Intensity [fix 7]** (config): EP `atm_bl_depth` 1,400 → 1,100 m; `PI_reduc` 0.8 → 0.85. `PI_reduc` is global:
   check every basin or make it per-basin.

Left out after testing: seed weighting (fix 1), `T_days` (fix 5), the coastal penalty on every storm, latitude-dependent
drift, a gradual fade of the coastal penalty.

Still off with the full package:
- landfall a little high (15% vs 12%);
- landfalls that are hurricanes 36% vs 47%;
- typical storms peak a little high (71 vs 65 kt);
- storms reach land sooner (42 vs 66 h).

## Deliverables

- **Explainer page** (private; share from its Share menu): https://claude.ai/artifact/6imgwVrZ76AXXEaUkxG3qQ
  - v1: the six assumptions;
  - v2: verdicts and the first package;
  - v3: tuned settings;
  - v4: section 7 (intensity) and the full package, with maps and tables.
- **Tuning notebook:** `notebooks/2026_12_01_tc_risk_fixes.ipynb`, ignored by git via `*.ipynb`.
- **Tuning helper:** `notebooks/tc_risk_fixes_lib.py`, untracked.
- **Diagnostics and re-runs:** `/mnt/share/scratch/users/mfiking/tc_risk_diag/` (`sim/`, `tuning/`).
- **Slack drafts** in `/mnt/share/scratch/users/mfiking/slack_drafts/`:
  - `2026-12-01_bin_method_recommendation.txt`;
  - `2026-12-02_cmip6_v4_downstream.txt`, to regenerate after the CLIMADA chain;
  - `2026-12-02_tc_risk_parameter_changes.txt` (headline *TC_RISK PARAMETER CHANGES*).

## Open items and next steps

1. **CLIMADA chain 17215788:** when it finishes, regenerate the downstream team message with exposure and PAFs vs v3
   draws 0–9.
2. **bcreiner decisions:**
   - the bin method;
   - NA weighting by the draw table;
   - the 131 one-year periods;
   - the four tc_risk changes.
3. **Full 100-draw CMIP6 v4 run**, after sign-off:
   1. write bins to `storm_counts/cmip6_v4`;
   2. `link_env_v4.py`;
   3. `PHASES=AB sbatch run_tc_risk_v4.sbatch`;
   4. CLIMADA chain with `CMIP6_VARIANT=v4`.
4. **Delete job 16509903 timed out:** check what's left with `df`, then resubmit the remaining deletes.
5. **tc_risk:**
   - fit weights and drift per basin;
   - decide on a per-basin `PI_reduc`;
   - add the intensity settings to the notebook;
   - 10-draw ERA5 preview run in all basins, scored against IBTrACS and in CLIMADA.
6. **Git:**
   - decide whether to commit `notebooks/tc_risk_fixes_lib.py` and force-add the notebook;
   - commits stay on `feature/mfiking/storms_v4`, nothing pushed to main.

## Running log

- **1 Dec** — Recommended bin method, then a concise Slack version. Added it to the bin script; planned the CMIP6 v4 run
  (folder `cmip6_v4`; runtime, memory, smaller-task options; 12G Level 4, cap 4,000).
- **1 Dec 20:25** — Commit `ee456a9`. Launched the 10-draw test (tc_risk 17119071, CLIMADA 17119072).
- **1 Dec 22:01** — tc_risk test done; track check and downstream counts.
- **2 Dec ~09:45** — CLIMADA chain failed at step 1. Full-session summary given.
- **2 Dec 09:57** — Commit `5b3700e` (count fallback). Chain resumed as 17215788.
- **2 Dec ~10:30** — Team message drafted on what the bin changes do downstream.
- **2 Dec ~11:30** — tc_risk investigation: genesis near coasts, landfall, direction.
- **2 Dec ~12:10** — Explanations and worked examples for each assumption.
- **2 Dec ~14:10** — Explainer page v1, backed by the EP re-run of the fixes.
- **2 Dec ~14:45** — Page v2: verdicts per section, the first package.
- **2 Dec ~15:45** — Tuning notebook built and run; the speed guard and 3-hourly measures added on the way.
- **2 Dec ~15:50** — Page v3 with the tuned settings.
- **2 Dec ~16:10** — Diagnosed the hurricane-landfall gap (weak strongest storms); listed options.
- **2 Dec ~16:30** — Tested option 2 (intensity settings): 1,100 m + `PI_reduc` 0.85.
- **2 Dec ~17:00** — Page v4: section 7 and the full package in pictures.
- **2 Dec ~17:10** — Team message *TC_RISK PARAMETER CHANGES* drafted.
- **2 Dec 17:25** — This log created. Found that delete job 16509903 hit its time limit.
- **2 Dec ~17:45** — Presenter walkthrough of the page, section by section
  (`slack_drafts/2026-12-02_tc_risk_page_walkthrough.md`). Correction: the example storm lands 5.2 days after seeding as run
  and 5.8 with fixes 3, 4, 6. An earlier chat summary compared it with 1.4 days, which was counted from 34 kt; the page was right.
- **2 Dec ~17:55** — Plain-language version of the page walkthrough (`slack_drafts/2026-12-02_tc_risk_page_walkthrough_plain.md`); the detailed version stays as backup for questions.
- **2 Dec ~18:05** — Balanced walkthrough (plain language with key numbers): `slack_drafts/2026-12-02_tc_risk_page_walkthrough_balanced.md`.
- **3 Dec ~09:25** — Page v5 (version 1796318445-067c), renamed "tc_risk Parameter Changes": changes 1–4 and results first (fixes 3, 4, 6, 7 renamed changes 1–4), rejected options at the end; opening animation now shows all four changes and starts when scrolled into view. Slack message reordered to match (v1 kept as `_v1.txt`). Build: `sim/rebuild_page_fixes_first.py`.
- **3 Dec ~09:30** — Renamed the two hurricane measures on the page (version 1796318828-aa56) and in the Slack draft: "Hurricane landfalls (share of all storms)" and "Hurricane share of landfalls (share of storms that make landfall)". The page is now shared with the org, so republishes need `shared_live: org`.
- **3 Dec ~09:35** — Renamed again, to per-100 wording: "Hurricane landfalls per 100 storms" and "Hurricanes per 100 landfalls", shown as counts rather than percentages (page version 1796319033-e08f; Slack draft table realigned).
- **3 Dec ~09:40** — Added a TL;DR to the Slack draft.
- **3 Dec ~09:45** — CLIMADA chain 17215788 still on step 2 (stage 3 admin 0, jobmon 663486): 11,694 of 16,968 tasks done, 295 running, 0 failed, about 230/h; heaviest tasks (240–450 min, 32–102 GB) running now. Step 2 estimated to finish around the morning of 4 Dec; steps 3–6 follow. all.q has 15 TB unallocated. Occasional jobmon HTTP 502 warnings, no effect on progress.
- **3 Dec ~10:05** — Team question: are the scaling numbers forced to fit, and why change published tc_risk settings? Checked resolution: with published settings, EP coastal genesis / landfall / hurricanes per 100 landfalls = ERA5 0.25° 23%/34%/26, ERA5 1° 24%/34%/27, CMIP6 historical 1° 16%/26%/26 (real 4%/12%/47); bias is not a 0.25° artifact and is in production (`tuning/resolution_check_output.txt`). Drafted an honest reply (`slack_drafts/2026-12-03_reply_tuning_question.txt`): diagnosis is evidence-based, exact values are calibration and can overfit; suggest the least-tuned version first and an out-of-sample test before using tuned values.
- **3 Dec ~10:10** — Shortened the reply to the tuning question (long version kept as `_long.txt`).
- **3 Dec ~10:20** — User requested the published tc_risk paper link. Prepared `tc_risk_diag/paper_comparison.md`: defaults vs real-storm fits vs our EP tuning, with an empty "Paper" column and a checklist. Noted our runs use `total_track_time_days` 30 vs the default config's 15.
- **3 Dec ~10:30** — Clarified `T_days` (20, random-wind period) vs `total_track_time_days` (storm duration; 30 in our runs, 15 in the default config). The 30 days barely matters: in EP tracks 2.3% of storms are still at 34 kt+ after day 15, and 14 of 3,059 landfalls (0.5%) come after it.
- **3 Dec ~10:50** — Found and read the tc_risk paper (Lin, Rousseau-Rizzi, Lee & Sobel 2023, JAMES, doi:10.1029/2023MS003686) and the repo namelist; filled `tc_risk_diag/paper_comparison.md`. Paper: steering α fitted to vortex-removed winds (2011–2021), beta drift not fitted, PI_reduc "loosely based" on Powell 1980, h not documented; EP genesis/track density low and W Mexico weak landfalls too rare in their setup (global count normalization); reports too few intense storms; parameters "should not be thought of as fixed". No checks of coastal genesis, landfall share or speed.
- **3 Dec ~10:55** — Added the paper findings to the reply on the tuning question (previous version kept as `_v2.txt`).
- **3 Dec ~11:00** — User had already replied (asking for the paper link). Drafted a follow-up with the paper findings: `slack_drafts/2026-12-03_followup_paper_findings.txt`.
- **3 Dec ~11:10** — Agenda to compare our results to the paper: `tc_risk_diag/paper_comparison_agenda.md` (7 steps; start with recreating the paper checks and the storm-count explanation).
- **3 Dec ~11:25** — Paper comparison Step 1 done in 1 min 22 s (Slurm 17826183, 16 cores; `tc_risk_diag/step1/`). Our as-run tc_risk reproduces the biases the paper reports (genesis latitude OK, peak-season overweight, WP genesis too far east, missing NW Australia genesis, too few NA storms north of 30N, too few intense storms, year-to-year skill in EP/NA but not WP, EP tracks shifted south). Main difference: Western Mexico and Caribbean get 2.7x and 1.8x too many landfalls in our setup, while the paper reports too few weak landfalls there; points to storm-count scaling (Step 2).
- **3 Dec ~11:40** — Paper comparison Step 2 (Slurm 17829896, 30 s): the paper's global scaling gives EP 0.79x real storms (matches its "too few EP storms") but West Mexico still 2.3x too many landfalls, Caribbean 2.0x, Bay of Bengal 1.2x. Count-scaling explanation rejected; the landfall excess is per storm. Findings file: `tc_risk_diag/paper_comparison_findings.md`.
- **3 Dec ~11:55** — Paper comparison Step 3 (Slurm 17833058, ~1.5 min): verified values in the arXiv LaTeX source. Steering slope and Table 1 alpha_max are typos in the paper (code is right); day-2 threshold 7 vs 6.5 and NA equator filter 7 vs 6 are real differences. Paper values change EP results by under 1 point (v2d 7: landfall 35.2% vs 34.2%). The paper measures landfall on land points within 50 km of the coast (Lee et al. 2018), a different measure from ours.
- **3 Dec ~12:15** — Paper comparison Step 4 started (reconcile the steering fits). The paper's α fit maximizes r² (a correlation), so it fixes the 850/250 mix but not overall speed; weights sum to 1 by assumption. Found ERA5 12-hourly 1° winds on disk and the synthetic steering winds in tc_risk's track files. Script `tc_risk_diag/step4/step4_steering.py` (Slurm 17889586) splits the 0.68 into (A) actual flow around storms vs the monthly mean and (B) storm motion vs the actual flow; method checks out on tc_risk's own storms (2011: 0.99 × 0.97, drift −1.10/2.47 vs true −1.0/2.5).
- **3 Dec ~12:40** — Paper comparison Step 4 done (Slurm 17889586, 1 min 27 s; re-analysis 16 s; `tc_risk_diag/step4/`). The paper's α fit reproduces against the actual flow around storms (ERA5 12-hourly, 500 km disk: 0.76 → 0.54–0.57 by intensity; paper 0.73 → 0.59), and real storms move at 1.0× that flow, so weights summing to 1 are right for actual winds. The gap is in tc_risk's input: the real flow around storms follows the monthly mean only ~80% (tc_risk random wind: 1.02), and tc_risk's random wind is 30–50% stronger than the real day-to-day changes around storms (5.8 vs 3.9–4.5 m/s; its variance includes passing storms). Real storms move at 0.73 of the monthly flow at their position (EP 0.63) vs tc_risk 0.99 (EP 0.91); the gap of 0.69–0.91 brackets change 2's ×0.8. Alternative: shrink the random wind and keep the paper's weights (needs a new knob to test).
- **3 Dec ~13:05** — Step 4b started: test "paper weights + weaker random wind" as an alternative to change 2. New helper knobs `rw_scale` (random wind × factor, for steering and shear as in tc_risk) and `rw_steer_only` (steering only). Checked: the mean/random split matches tc_risk exactly. Paired EP batch `tuning/s6_random_wind` (job 17921179, 10 settings, all seeds 1991–2020).
- **3 Dec ~13:40** — Step 4b done (batch `tuning/s6_random_wind`, 300 tasks, 30 min queue + ~2 min run). Random wind × 0.7 alone slows EP storms as much as change 2 (5.63 → 4.78 vs 4.79 m/s). Inside the package with the paper's weights: score 0.042 (steering + shear) / 0.037 (steering only) vs 0.019 for the current package (as run 0.74). Steering + shear version: hurricane landfalls 5.8 per 100 storms (= real), p90 122 kt, but typical storms slightly too strong (median 74 kt) → change 4 may be reducible. tc_risk's random shear is 1.25× real (EP 1.29×). Findings in `paper_comparison_findings.md` (Step 4b).
- **3 Dec ~13:41** — Step 4c launched: package with paper weights + random wind × 0.7 / 0.6 (steering + shear), change 4 undone in steps (none / PI_reduc 0.85 only / 1,100 m only). Batch `tuning/s7_change4` (6 settings, all seeds); compared with Step 4b's package runs (same seeds).
- **3 Dec ~13:47** — Step 4c done (batch `tuning/s7_change4`, ~3 min). Without change 4 the strongest storms stay too weak (p90 107 kt vs real 125); the 1,100 m boundary layer alone is the best alternative (score 0.033 vs current package 0.019; PI_reduc can stay 0.8). Two candidate packages: best fit (current) vs fewest published values changed (coastal fix, EP drift, random wind × 0.7, 1,100 m).
- **3 Dec ~13:50** — Summary of the paper comparison so far (Steps 1–4c): `tc_risk_diag/paper_comparison_summary.md` (bottom line, step table, two candidate packages, still to do).
- **3 Dec ~14:05** — Paper comparison Step 5, East Pacific (`tc_risk_diag/step5/`, 14 s on saved tracks). Both packages keep what the paper got right (seasonal r 0.99; year-to-year r 0.73 → 0.77 / 0.76) and reduce its reported biases (genesis map r 0.74 → 0.90 / 0.87; major hurricanes 18% → 27% / 23% vs 29%; West Mexico landfalls 2.9× → 1.3×). Tracks are still too far south. Watch item: Central America (Pacific) landfalls now too few (0.25–0.3×; only 4 real in 30 years). The paper's own landfall measure (land within 50 km of the coast) also gives 3× too many weak West Mexico landfalls as run, so it doesn't explain the Fig. 12 disagreement. Summary file updated.
- **3 Dec ~14:25** — Paper comparison Step 6, out-of-sample (`tc_risk_diag/step6/`, 15 s on saved outputs). Replaying each tuning choice on 1991–2005 only and scoring on 2006–2020: every early pick cuts the held-out mismatch 10–100× vs as run; packages A/B score the same in both halves (A 0.013/0.013, B 0.028/0.025, as run 0.59/0.68). Track and intensity choices stable; coastal-fix strength flips between halves (driven by genesis-within-100 km targets that differ within sampling noise) → treat as a range. Central America: 0 and 4 real landfalls, can't be judged.
- **3 Dec ~14:45** — Paper comparison Step 7: write-up for bcreiner as a Claude Doc, "tc_risk changes checked against the published paper (Lin et al. 2023)" (https://claude.ai/artifact/XK4vKfk5oUhZk8cdbTiCZJ, private until shared). Sections: summary + decisions needed, the problem, what the paper did and didn't check, steps 1–6, packages A vs B (recommends B), caveats, 8 draft questions for the authors (not sent), files.
- **3 Dec ~14:20** — Wrote a talk script for presenting the work: "Talk script: tc_risk tuning, the paper check, and the recommended change" (Claude Doc, https://claude.ai/artifact/W7i65oniQBJb8LpZweaaLV). About 12 minutes: opening, Part 1 (findings vs IBTrACS + the four tuned changes), Part 2 (Steps 1-6 of the paper check), Part 3 (package B, why, what it leaves), close (three decisions), backup Q&A table. Also set Claude Code auto-compact back to 1M tokens (user settings).
- **3 Dec ~14:36** — Shorter talk script kept in chat only (three sections: tuning to IBTrACS, paper check per parameter, recommendation to keep the paper's fitted values). The talk-script doc is left unchanged.
- **3 Dec ~14:45** — Step 8 (independent test of package B): 300,000 fresh EP seeds (chunks 2-3, never used in tuning) via `sim/sim_ep_fresh.sbatch` (job 17998234, as-run only), then batch `s8_fresh_seeds` (job 17998930, afterok; as run, A, B; 180 tasks). First submit 17998527 had no dependency (SBATCH_DEPENDENCY env ignored) and was cancelled before writing anything. Analysis: `tuning/step8_fresh_seeds.py` (dry-run reproduces 0.738 / 0.019 / 0.033).
- **3 Dec ~14:50** — Step 8 done: on 300,000 fresh EP seeds, as run 0.728, A 0.025 [0.018-0.044], B 0.040 [0.030-0.057]; B worse than A in 87% of bootstrap draws (gap in strong-storm peaks and speed; landfall measures tie). Recorded in paper_comparison_findings.md and the summary table.
- **3 Dec ~15:06** — Step 9: package B with EP boundary layer 1,000 m and 900 m (batch `s9_b_bl_depth`, job 18041109, 240 tasks, chunks 0-3). Choose depth on tuning seeds (0-1), check on fresh seeds (2-3). Script `tuning/step9_b_bl_depth.py`.
- **3 Dec ~15:10** — Step 9 done: B with 1,000 m chosen on tuning seeds (0.028); on fresh seeds 0.018 [0.011-0.032] vs A 0.025 and B 1,100 m 0.040 (better than B 1,100 in every draw, level with A). 900 m 0.012 on fresh seeds but 0.033 on tuning seeds: treat 900-1,000 m as a range. Recorded in findings + summary.
- **3 Dec ~15:21** — Agenda for the all-basin work written: `tc_risk_diag/all_basins_agenda.md` (9 steps: per-basin baseline from saved storms, generalize re-sim to any basin, seeds for 6 basins, EP package as is in every basin, per-basin tuning where needed, fresh-seed + paper checks, vendored code, 10-draw preview + CLIMADA, write-up/sign-off). Package now B with EP boundary layer 1,000 m.
- **3 Dec ~15:26** — Stopped the CLIMADA v4_10draw chain (user decision; tc_risk settings will change): scancel 17215788 (driver, step 2, jobmon workflow 663486) and 147 CLIMADA_stage3 task arrays. Left running: obm_stats_arm, interactive. Partial stage-3 outputs left on disk; the downstream Slack draft is on hold.
- **3 Dec ~15:30** — Delete script for the stopped chain's outputs: `/mnt/share/scratch/users/mfiking/slow_delete_team_v4_10draw.sbatch` (whitelist: names containing cmip6_v4_10draw, owned by user; files handled). Targets: stage1_cmip6_v4_10draw(+_log), stage2_cmip6_v4_10draw, stage3_cmip6_v4_10draw_admin0, storm_draw_admin{0,1}_count_cmip6_v4_10draw.parquet. Dry run OK. User to submit (team volume deletes are the user's).
- **3 Dec ~15:44** — All-basin Slurm setup (user: run the agenda on Slurm, not the interactive node). Basin support added to `sim/sim_ep.py` (BASIN env; non-EP seeds in sim/out/<basin>/) and `notebooks/tc_risk_fixes_lib.py` (setup/run_one basin arg, run_task reads basin.txt, submit(basin=), real_for(), seed_file(), score(real=)); backups `sim/sim_ep_before_basins.py`, `tuning/tc_risk_fixes_lib_before_basins.py`. New `tc_risk_diag/allbasins/`: `pipeline.py` (steps targets, seeds, asis, tracks, coast, bl, check, report) and driver `run_allbasins.sbatch` (FROM_STEP/TO_STEP). Test job 18075974 (EP regression on 400 seeds + NA smoke test).
- **3 Dec ~15:55** — Test 18075974 passed (EP regression identical to s8; NA seeds and runs work). Diagnostic 18077980 found a latent tc_risk bug: `intensity/geo.py` caches basin-cut land/bathymetry/drag fields under `basin.__class__.__name__` ("TC_Basin" for every basin), so a process that sets up a second basin reuses the first basin's fields (also in bcreiner's upstream). Production and our tuning tasks run one basin per process, so unaffected; the lib's setup now clears that cache. Diagnostic rerun 18085693 to confirm; all-basin driver launched as job 18085718 (log allbasins/logs/driver_18085718.log).
- **3 Dec ~16:42** — Driver 18085718: targets, seeds and asis done (16:41); tracks running. EP targets reproduce REAL (gen100 4.0% vs 3.8%). Score6 as run -> as it stands: NA 0.109 -> 0.028, AU 0.120 -> 0.054, NI 0.180 -> 0.057, SI 0.319 -> 0.154, WP 0.048 -> 0.043, SP 0.785 -> 0.826 (worse: SP has too few landfalls and too-weak storms, opposite problem; 517 storms only). Diag rerun 18085693 confirmed the geo cache fix (EP after NA: 0/300 differ).
- **3 Dec ~17:33** — All-basin driver 18085718 finished 17:31 (allbasins/allbasins_output.txt, picks.json). Held-back score6 as run -> tuned: EP 0.728->0.018, NA 0.127->0.011, AU 0.120->0.033, WP 0.044->0.009, SI 0.298->0.088, NI 0.172->0.057 (= as it stands), SP 1.010->0.390 (wide interval). Issues: random-wind scale 0.6 in NA/AU is below Step 4's measured range (NA 0.71-0.93); several picks at grid edges (drift u -0.5/-2.0, v 1.5, rw 0.6/1.0); NI landfall 83% vs 59% and SP weak/few storms not fixed by the four settings.
- **4 Dec ~07:37** — All-basin version 2 (random-wind scale limited to Step 4's measured range per basin; drift grid u 0..-3, v 1..3): new step `rwranges` (job 18358622; reproduces Step 4's EP/NA/WP ratios; new ranges AU 0.68-0.92, NI 0.70-0.99, SI 0.61-0.86, SP 0.70-0.97). Driver 18358624 (AB_VERSION=2, FROM_STEP=tracks; batches ab2_*, picks_v2.json, *_v2 outputs; v1 kept; pipeline_v1.py backup).
- **4 Dec ~08:14** — Version 2 done (driver 18358624, 07:36-08:11). Held-back score6 v1 -> v2: NA 0.011 -> 0.005, SI 0.088 -> 0.039, NI 0.057 -> 0.048, WP 0.009 = 0.009, SP 0.390 = 0.390, AU 0.033 -> 0.044 (worse, 91% of draws). Random wind now inside measured ranges, but drift picks hit the new grid edge (poleward 3.0 in AU/NA/NI/SI; westward 0 in NA/SI/WP). Drift measurement (allbasins/drift_measured.py/.txt): needed drift with the paper's weights EP -1.25/2.05, NA -0.97/2.37, WP -0.28/1.87, AU +0.47/1.90, SI +0.29/1.21, NI -0.52/2.11, SP -0.42/1.96 -> tuned poleward drift exceeds it by 0.6-1.8 m/s in AU/NA/NI/SI. Fixed report NA parsing (pandas read 'NA' as NaN).
- **4 Dec ~08:53** — Version 3 launched (user go-ahead): drift limited to each basin's measured need +/- 0.5 m/s (new step `driftranges` -> drift_ranges.json), random wind within measured range, land effect and boundary layer tuned. Driver 18371890 (AB_VERSION=3; batches ab3_*, picks_v3.json, *_v3 outputs; check compares with v1, v2). pipeline_v2.py backup; v1/v2 batch names verified unchanged.
- **4 Dec ~09:18** — Version 3 done (driver 18371890, 08:53-09:17). Settings (land / drift u,v / rw / BL): AU 100,1.5 / +0.48,2.40 / 0.68 / 1800; NA 200,1.0 / -0.47,2.87 / 0.71 / 1400; NI 200,1.5 / -1.02,2.60 / 0.83 / 1500; SI 300,1.5 / +0.79,1.71 / 0.72 / 1600; SP 100,1.5 / +0.08,2.47 / 0.70 / 2000; WP off / +0.22,1.37 / 0.59 / 1200. Held-back score6 as run -> v3: EP 0.728->0.018, NA 0.127->0.016, WP 0.044->0.004, AU 0.120->0.048, SI 0.298->0.011, NI 0.172->0.053, SP 1.010->0.925 (wide). v3 best for WP and SI; costs NA (v2 0.005) and AU (v1 0.033); SP worse than v1/v2 (0.39, which needed drift outside the measured window). Every v3 drift pick sits on its +/-0.5 window edge.
- **4 Dec ~09:37** — **Decision (user): the third version (v3) is the tc_risk package.** Canonical files: `tc_risk_diag/package_v3.json` and `package_v3.md` (per-basin land effect, drift, random wind, boundary layer; steering weights and PI_reduc as published). Flags: NI landfall excess, SP weak/sparse storms (v3 SP ~ as run). Next per agenda: implement in vendored tc_risk (step 7), 10-draw ERA5 preview + CLIMADA (step 8), write-up and sign-off (step 9).
- **4 Dec ~09:55** — Agenda step 7 started (user go-ahead): package v3 in the vendored tc_risk, opt-in. New `tc_risk_vendored/param_packages/v3.json` (generated from tc_risk_diag/package_v3.json); `config_utils.apply_param_package` + `create_tc_risk_config(param_package=)`; `tc_risk_functions.create_tc_risk_config_dict` passes args.tc_risk_package or env TC_RISK_PACKAGE (default None = as published). Code: Coupled_FAST.init_land_share/set_basin_params/_land_factor/pi_at, land factor in _get_current_vpot (only while v < v_ms), rw scaling in gen_track (both track classes), run_tracks builds land-share fields and uses set_basin_params + pi_at in the seed test; geo.land_share_field (port of the lib's land_share); geo cache key now the basin id (latent bug fix). CRLF kept in coupled_fast.py, bam_track.py, compute.py (first edit had converted two to LF; restored). Test job 18410042 (EP, WP, SI, NA: new code vs lib, package off and on; land share; run_tracks end to end).
- **4 Dec ~10:08** — Step 7 test 18410042: ALL PASS in EP, WP, SI, NA. 300 seeds each, package off (new code = lib as run) and on (new code = lib as tuned): 0 seeds with a different outcome, largest track difference 0.0; land-share fields identical (200 and 300 km); run_tracks end to end in SI with and without the package runs. Code uncommitted on feature/mfiking/storms_v4 (git diff: coupled_fast.py, bam_track.py, compute.py, geo.py, config_utils.py, tc_risk_functions.py + new param_packages/v3.json).
- **4 Dec ~10:19** — Committed (feature/mfiking/storms_v4, not pushed): 38b4326 (package v3 in the vendored tc_risk) and f23ab1c (orchestrator --tc_risk_package). Preview launched (user: tc_risk only, no CLIMADA, outputs in scratch): driver 18422146 (`tc_risk_diag/preview/run_preview.sbatch`), root `/mnt/share/scratch/users/mfiking/era5_tc_risk_preview_v3_deg0p25` (Level 3 fields linked from era5_tc_risk_run_v4_deg0p25; task list = its draws 0-9, 1980-2025, renumbered: 322 tasks, 3,220 draws), Level 4 only, --tc_risk_package v3, same bayespoisson storm counts as the v4 run. Dry run 18422047 OK (322 tasks, package reaches the task env). Then score_preview.py: preview vs as run (draws 0-9) vs IBTrACS per basin -> preview/preview_score.txt.
- **4 Dec ~10:43** — Preview done (driver 18422146: tc_risk 10:19-10:36, 3,220 draws, 0 missing files; scoring 5 min). Score6 as run -> package (draws 0-9, 1980-2025, same counts): EP 0.755 -> 0.044, NA 0.105 -> 0.009, WP 0.051 -> 0.005, AU 0.117 -> 0.045, SI 0.331 -> 0.017, NI 0.179 -> 0.044, SP 0.736 -> 0.985 (worse). Consistent with the tuning in 6 of 7 basins; EP near-coast genesis 5.8% (5.6% for 1991-2020) vs 4.6-5.2% in tuning (seed-noise scale; score sensitive as real is 3.8%). SP: package worse than as run -> propose SP at tc_risk defaults. WP typical-storm peak now 86 kt vs 75. First config confirmed param_package v3 (AU 1980). Results: tc_risk_diag/preview/preview_score.txt/.csv; tracks in /mnt/share/scratch/users/mfiking/era5_tc_risk_preview_v3_deg0p25.
- **7 Dec ~07:35** — Checked whether the CMIP6 v4 bin changes affect package v3: no. env_wnd statistics are per calendar month of each year (env_wind.calc_wnd_stat), and run_downscaling runs year by year, so period length does not change the random wind or other fields the package acts on; tuning measures are per-storm shares, independent of counts. Interactions to note: downstream landfalls = bin counts x package landfall share (attribute separately); package tuned on ERA5, not yet checked on a GCM historical run.
- **7 Dec ~09:15** — GCM check of package v3 (user: check the package on one GCM historical period). MRI-ESM2-0 r1i1p1f1 historical 2010-2014 (most members in the ensemble; last full 5-year historical bin), environment fields linked from the CMIP6 v4 10-draw test, same storm counts (recommended_v4 bins). Level 4 worker run directly (orchestrator in CMIP6 mode would rebuild all 5,236 basin-periods): 70-task array 19278377 = as run / package v3 x 7 basins x draws 0-49; outputs `/mnt/share/scratch/users/mfiking/gcm_check_v3_MRI-ESM2-0/{asrun,package}`. Scoring 19278378 (afterok): score6 vs IBTrACS 1980-2025 with draw bootstrap, team 10-draw as-run and ERA5 preview as reference rows, plus GCM vs ERA5 day-to-day steering wind 2010-2014. Scripts `tc_risk_diag/gcm_check/` (setup, run, score); scorer test 19278450 on the team as-run tracks.
- **7 Dec ~09:30** — GCM check done (array 19278377: 70/70 completed, ~14 min; scoring 19278378). MRI-ESM2-0 r1 2010-2014, 50 draws per arm. Score6 GCM as run -> package: EP 0.36 -> 0.11, NA 0.10 -> 0.05, WP 0.05 -> 0.02, AU 0.10 -> 0.05, SI 0.57 -> 0.10, NI 0.16 -> 0.05, SP 0.35 -> 0.39 (no gain, as in ERA5). Better in 6 of 7 basins but less than in ERA5: MRI as run already has fewer EP/NA landfalls than ERA5, and the package pushes them below IBTrACS (NA landfall 34% vs 44%, hurricane landfalls per 100 storms 11.1 vs 17.6; EP 2.7 vs 5.8). Near-coast genesis on target (EP 4.1% vs 3.8%, NA 14.9% = real). MRI day-to-day steering wind 2-16% weaker than ERA5 -> package storms slightly too slow in WP/AU. Rerun matches the team 10-draw as run. Findings: `tc_risk_diag/gcm_check/gcm_check_findings.md`.
- **7 Dec ~09:40** — User asked whether the GCM runs use the ERA5 tuning and whether to tune on the GCM instead. Answer: same package v3 values for every data source; recommended not re-tuning per GCM (MRI as run already gives fewer landfalls than ERA5 with identical settings, so the shortfall comes from the GCM's climate; near-coast genesis is on target; a GCM-fitted package would build MRI's biases into tc_risk and carry them into the SSP runs). Proposed instead: (1) same check on the other 3 models; (2) input-matched random wind per GCM (scale x ERA5/GCM day-to-day wind ratio, measured on historical, held for SSPs; no IBTrACS fitting); (3) if absolute levels matter, a per-GCM historical correction outside tc_risk, like the storm-count multipliers.
- **7 Dec ~10:10** — Four-model GCM check launched (user: run both checks on all four models). Models r1i1p1f1, last historical bin: MRI-ESM2-0 / CMCC-ESM2 / EC-Earth3 2010-2014, MPI-ESM1-2-HR 2011-2014. Arms: as run, package v3 as is, package v3 with random wind matched to the model (v3 scale x ERA5/model day-to-day steering wind, 1980-2014, season-weighted basin boxes; `measure_rw.py` -> `rw_match.csv`, `packages/v3_rwmatch_<model>_<variant>.json`, loaded via TC_RISK_PACKAGE=<absolute path>, nothing added under src/). Jobs: array A 19332468 (as run + package, 3 new models, 210 tasks), measure 19332700, array B 19332701 (matched, 4 models, 140 tasks; after measure), score 19332771 (after A and B) -> `tc_risk_diag/gcm_check/gcm_check_all.txt/.csv`. First measure submit 19332467 used --wrap under /bin/sh (PIPESTATUS) and was cancelled with its dependent array 19332469.
- **7 Dec ~10:20** — Four-model GCM check done (all tasks completed, 0 missing files; ~11 min wall clock). Mean score6 over the four models, as run -> package v3 -> v3 + matched random wind: EP 0.51/0.059/0.082, NA 0.10/0.079/0.079, WP 0.027/0.018/0.017, AU 0.091/0.049/0.049, SI 0.49/0.094/0.102, NI 0.21/0.039/0.039, SP 0.55/0.36/0.52. Package better in 23 of 28 model-basin pairs. NA landfall with the package: MRI 34%, CMCC 34%, EC-Earth3 30%, MPI 69% (real 44%, mean 42%): spread between models, not a consistent bias. EP hurricane landfalls low in all four (2.7-4.4 per 100 storms vs real 5.8; landfall share itself right). All GCMs have 0-25% weaker day-to-day wind than ERA5, but matching it doesn't help (not recommended). Conclusion: keep v3 as is for GCMs. Findings: `tc_risk_diag/gcm_check/gcm_check_all_findings.md`.
- **7 Dec ~10:35** — Slack message on the four-model GCM check drafted: `/mnt/share/scratch/users/mfiking/slack_drafts/2026-12-07_gcm_check_package_v3.txt` (how tested: 4 models, 3 settings, 50 draws per model/setting/basin = 4,200 draws, ~243,000 storms; five findings with numbers; recommendation).
- **7 Dec ~10:45** — Summarized the proposed v4 pipeline for the user (americas_fix TE counts, recommended bin method with bin-level floor, package v3). Noted to-dos before launch: bcreiner sign-off; SP decision; write bins to storm_counts/cmip6_v4; add --tc_risk_package v3 to Phase B of cmip6_v4_run/run_tc_risk_v4.sbatch (not there yet); ERA5 v4 rerun with the package if ERA5 stays in the downstream.
- **7 Dec ~13:04** — v2 cleanup check: delete 16509903 TIMEOUT 2 Dec 11:13, never resubmitted. Still on the first target (stage1_v2): 5.52M files + 35.74M folders removed in 3 days (plus ~31.85M files by 14775928). All 12 v2 targets still present; the v4_10draw cleanup (6 targets) was never submitted. Team volume 24T free of 160T (86%, inodes 86%); 27T free on 1 Dec. Gave the user both resubmit commands.
- **7 Dec ~13:05** — User resubmitted both team deletes; both running: v2 = 19480211 (gen-slurm-sexec-p0152, start 13:04:57, limit ends 13:04 10 Dec; log slow_delete_team_19480211.log), 10-draw = 19480213 (p0156, start 13:05:03, ends 13:05 10 Dec; log slow_delete_v4_10draw_19480213.log). Both deleting (count files rising). Check with logs/count files/df only.
- **7 Dec ~13:10** — Ready to launch the v4 pipeline (user: "we want the three changes"). Launch script `cmip6_v4_run/run_tc_risk_v4.sbatch` now passes `--tc_risk_package v3` to Phase B by default (`PACKAGE=v3`; `PACKAGE=none` = as published; unknown name stops the job before Phase A; backup `.bak_20261207`; syntax and option logic tested). Checked v3.json against the adopted table (boundary layer: EP 1000, WP 1200 set; NA 1400, AU 1800, SI 1600, NI 1500, SP 2000 are tc_risk defaults). Committed the session notes and `notebooks/tc_risk_fixes_lib.py` (tuning/scoring helpers). Code for all three changes was already committed. Still to do at launch: write bins to `storm_counts/cmip6_v4` (not there yet), link env fields, Phase A, 12G test, Phase B, CLIMADA chain (`CMIP6_VARIANT=v4`).
- **7 Dec ~13:11** — Broke the v4 pipeline into pre-tc_risk (counts done; bins to storm_counts/cmip6_v4; env links), tc_risk (Phase A, 12G test, Phase B with package v3) and CLIMADA (run_climada_chain.sbatch, CLIMADA_SOURCE=cmip6 CMIP6_VARIANT=v4, 7 steps). Noted: stage 1 launcher has no concurrency cap by default (35G x 104,720 tasks), so pass STAGE1_ARGS="--max_concurrent 1400" (~49 TB).
- **7 Dec ~13:16** — v4 pipeline launched (user: steps 2-6). Step 2: bins written to `storm_counts/cmip6_v4` (git 4f6ce2a, 33 s; all 7 files byte-identical to scratch `cmip6_v4_bins/recommended_v4`; log `cmip6_v4_run/bins_v4.log`). Step 3: `link_env_v4.py` made 1,496 links (119 periods v3 symlinks, 629 hard links from the 10-draw test, 0 to compute). Fixed `test_l4_12g.sbatch`: it now sets `TC_RISK_PACKAGE=v3` (its draws are kept and Phase B skips them, so without this 160 draws would have run without the package; backup `.bak_20261207`). Submitted chain: Phase A 19492112 (long.q, started 13:16) -> 12G test 19492213 (afterok) -> Phase B 19492214 (afterok); ids in `cmip6_v4_run/jobs_v4.txt`. No CLIMADA yet. Do not edit src/ until Phase B ends (launch script and tasks run the working tree).
- **7 Dec ~13:18** — Push of storms_v4 stopped by the user before it ran (remote still c64754c; main eeff05a untouched). User asked whether to hold pushes until approval. Committed the launch notes locally.
