# source /ihme/code/central_comp/miniconda/bin/activate gbd_env # activate the environment through the command line

# Builds the all-location population totals (both sexes, all ages) used by CLIMADA stages 3 and 4:
# GBD 2023 estimates from START_YEAR to 2024, then the FHS forecast from 2025 to 2100.
# Output names carry the year range, so the 1950 version sits next to the original 1970 files
# (fhs_population_2023.parquet, fhs_population_2023_all_years.parquet) without replacing them.
# The team folder only ever gets new files: an existing output is left as is.

from pathlib import Path

# Shared Functions
from db_queries import get_location_metadata, get_population
import pandas as pd
import xarray as xr

START_YEAR = 1950          # first GBD estimate year (the original run used 1970)
LAST_ESTIMATE_YEAR = 2024  # GBD estimates up to here, FHS forecast after
END_YEAR = 2100

OUT_DIR = Path("/mnt/team/rapidresponse/pub/tropical-storms")
ESTIMATES_PATH = OUT_DIR / f"fhs_population_2023_{START_YEAR}_{LAST_ESTIMATE_YEAR}.parquet"
FUTURE_PATH = OUT_DIR / "fhs_population_2023_future.parquet"  # 2025-2100, unchanged by START_YEAR
ALL_YEARS_PATH = OUT_DIR / f"fhs_population_2023_all_years_{START_YEAR}_{END_YEAR}.parquet"
FUTURE_SOURCE = "/mnt/share/forecasting/data/32/future/population/future_population_s130v41/population_agg.nc"


def write_new(df: pd.DataFrame, path: Path) -> None:
    """Write a parquet file only if it does not exist yet (the team folder is create-only)."""
    if path.exists():
        raise FileExistsError(f"{path} already exists; left as is")
    df.to_parquet(path, index=False)
    print(f"Wrote {path} ({len(df)} rows, years {df['year_id'].min()}-{df['year_id'].max()})")


# GBD 2023 population estimates, START_YEAR to 2024
gbd_2023_release_id = 16
fhs_location_set_id = 39
fhs_hierarchy_2023 = get_location_metadata(location_set_id = fhs_location_set_id, release_id = gbd_2023_release_id)
fhs_hierarchy_2023 = fhs_hierarchy_2023[['location_set_id', 'location_id', 'parent_id', 'path_to_top_parent', 'level', 'most_detailed', 'sort_order',
                         'location_name', 'location_name_short', 'location_type', 'map_id', 'super_region_id', 'super_region_name',
                         'region_id', 'region_name', 'ihme_loc_id', 'local_id', 'lancet_label']]

location_ids = fhs_hierarchy_2023[fhs_hierarchy_2023['level'] <= 4]['location_id'].tolist()
all_population = get_population(
    age_group_id=22,
    release_id=gbd_2023_release_id,
    year_id=list(range(START_YEAR, LAST_ESTIMATE_YEAR + 1)),
    location_id=location_ids,
    sex_id=3
)
all_population = all_population[["age_group_id", "location_id", "year_id", "sex_id", "population"]]
write_new(all_population, ESTIMATES_PATH)

# Future population, 2025 to 2100 (FHS forecast, mean across draws)
if FUTURE_PATH.exists():
    df = pd.read_parquet(FUTURE_PATH)
else:
    pop_future = xr.open_dataset(FUTURE_SOURCE)
    # Both sexes, all ages, mean across draws
    pop_mean = pop_future.sel(sex_id=3, age_group_id=22)["draws"].mean(dim='draw')
    df = pop_mean.to_dataframe(name='population').reset_index()
    df = df[['location_id', 'year_id', 'age_group_id', 'sex_id', 'population']]
    # Drop years covered by the GBD estimates
    df = df[df['year_id'] > LAST_ESTIMATE_YEAR]
    write_new(df, FUTURE_PATH)

# Combine all
combined_pop = pd.concat([all_population, df])
write_new(combined_pop, ALL_YEARS_PATH)
