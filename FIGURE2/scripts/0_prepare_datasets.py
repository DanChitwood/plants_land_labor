import os
import unicodedata
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# 1. Paths & Layout Controls (relative to ./scripts/)
# ---------------------------------------------------------------------
DATA_DIR = os.path.join("..", "data")
DATASETS_DIR = os.path.join("..", "outputs", "datasets")
os.makedirs(DATASETS_DIR, exist_ok=True)

NASS_CSV = os.path.join(DATA_DIR, "nass_universal_export.csv")
TOTALS_CSV = os.path.join(DATA_DIR, "nass_total_physical_acres_2022.csv")
CENSUS_CSV = os.path.join(DATA_DIR, "full_census_data_2022.csv")

FINAL_NASS_OUT = os.path.join(DATASETS_DIR, "Final_NASS_Data.csv")
CENSUS_DEMO_OUT = os.path.join(DATASETS_DIR, "census_demographics_2022.csv")
CENSUS_INCOME_OUT = os.path.join(DATASETS_DIR, "census_income_2022.csv")
CENSUS_DEMO_PREPPED_OUT = os.path.join(DATASETS_DIR, "census_demographics_prepped.csv")
CENSUS_INCOME_PREPPED_OUT = os.path.join(DATASETS_DIR, "census_income_prepped.csv")
MERGE_OUT = os.path.join(DATASETS_DIR, "nass_census_merge.csv")


# ---------------------------------------------------------------------
# 2. Helpers
# ---------------------------------------------------------------------
def standardize_name(name):
    if pd.isna(name):
        return name
    s = str(name).upper().strip()
    s = unicodedata.normalize("NFKD", s).encode("ASCII", "ignore").decode("utf-8")
    return s.replace(".", "")


def extract_state_county(name_str):
    if pd.isna(name_str):
        return pd.Series([None, None])
    parts = str(name_str).split(",")
    if len(parts) == 2:
        county_name = (
            parts[0].strip().upper()
            .replace(" COUNTY", "")
            .replace(" PARISH", "")
            .replace(" BOROUGH", "")
            .replace(" CENSUS AREA", "")
        )
        state_name = parts[1].strip().upper()
        return pd.Series([state_name, county_name])
    return pd.Series([None, None])


def format_census_geography(df):
    new_cols = df["NAME"].apply(extract_state_county)
    new_cols.columns = ["state_name", "county_name"]
    return pd.concat([new_cols, df], axis=1)


def transform_nass_demographics(df):
    filtered_df = df[
        (df["unit_desc"] == "ACRES") & (df["domaincat_desc"] == "NOT SPECIFIED")
    ].copy()
    filtered_df["Value"] = pd.to_numeric(
        filtered_df["Value"].astype(str).str.replace(",", ""),
        errors="coerce",
    )
    pivot_df = filtered_df.pivot_table(
        index=["state_alpha", "state_name", "county_name"],
        columns="class_desc",
        values="Value",
        aggfunc="sum",
    ).reset_index()

    asian_subgroups = [
        "ASIAN, CHINESE", "ASIAN, FILIPINO", "ASIAN, JAPANESE",
        "ASIAN, KOREAN", "ASIAN, OTHER",
    ]
    existing_subgroups = [c for c in asian_subgroups if c in pivot_df.columns]
    if "ASIAN" in pivot_df.columns:
        pivot_df["ASIAN, UNSPECIFIED"] = (
            pivot_df["ASIAN"].fillna(0) - pivot_df[existing_subgroups].fillna(0).sum(axis=1)
        ).clip(lower=0)
    return pivot_df


# ---------------------------------------------------------------------
# 3. NASS Transformation & Percentage Calculations
# ---------------------------------------------------------------------
nass_raw = pd.read_csv(NASS_CSV, low_memory=False)
pivot_df = transform_nass_demographics(nass_raw)
totals_df = pd.read_csv(TOTALS_CSV, low_memory=False)

master_nass = pd.merge(
    pivot_df,
    totals_df,
    on=["state_alpha", "county_name"],
    how="left",
)

target_columns = [
    "WHITE",
    "BLACK OR AFRICAN AMERICAN",
    "AMERICAN INDIAN OR ALASKA NATIVE",
    "ASIAN",
    "ASIAN, CHINESE",
    "ASIAN, FILIPINO",
    "ASIAN, JAPANESE",
    "ASIAN, KOREAN",
    "ASIAN, OTHER",
    "ASIAN, UNSPECIFIED",
    "NATIVE HAWAIIAN",
    "PACIFIC ISLANDER, (EXCL NATIVE HAWAIIAN)",
    "MULTI-RACE",
    "HISPANIC",
    "MALE",
    "FEMALE",
]

for col in target_columns:
    if col in master_nass.columns:
        pct_col = f"{col} (% of Total Acres)"
        master_nass[pct_col] = ((master_nass[col] / master_nass["Total_Physical_Acres"]) * 100).round(2)

columns_to_drop = [
    "ALL CLASSES",
    "AGE LT 35",
    "MILITARY SERVICE, ACTIVE DUTY NOW OR IN THE PAST",
    "AMERICAN INDIAN OR ALASKA NATIVE, ALONE OR COMBINED WITH OTHER RACES",
    "ASIAN, ALONE OR COMBINED WITH OTHER RACES",
    "BLACK OR AFRICAN AMERICAN, ALONE OR COMBINED WITH OTHER RACES",
    "NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER",
    "NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER, ALONE OR COMBINED WITH OTHER RACES",
    "WHITE, ALONE OR COMBINED WITH OTHER RACES",
]
master_nass = master_nass.drop(columns=columns_to_drop, errors="ignore")

rename_nass = {
    col: f"{col} (Farm Acres)"
    for col in master_nass.columns
    if col not in ["state_name", "state_alpha", "county_name", "Total_Physical_Acres"]
    and "(%" not in col
}
master_nass = master_nass.rename(columns=rename_nass)
master_nass.to_csv(FINAL_NASS_OUT, index=False)
print(f"Saved NASS dataset to: {FINAL_NASS_OUT}")


# ---------------------------------------------------------------------
# 4. Census Split, Missing Code Cleanup & Demographics Crosswalk
# ---------------------------------------------------------------------
census_df = pd.read_csv(CENSUS_CSV, low_memory=False)
base_cols = ["state", "county", "NAME"]
income_cols = [
    c for c in census_df.columns
    if c not in base_cols and ("income" in c.lower() or "dollars" in c.lower())
]
demo_cols = [c for c in census_df.columns if c not in base_cols and c not in income_cols]

df_income = census_df[base_cols + income_cols].copy()
df_demographics = census_df[base_cols + demo_cols].copy()

replace_values = [
    -666666666, -888888888, -999999999, -222222222, -333333333,
    -666666666.0, -888888888.0, -999999999.0, -222222222.0, -333333333.0,
]
numeric_cols = df_income.select_dtypes(include=[np.number]).columns
for val in replace_values:
    df_income[numeric_cols] = df_income[numeric_cols].replace(val, np.nan)

df_demographics = format_census_geography(df_demographics)
df_income = format_census_geography(df_income)

df_demographics.to_csv(CENSUS_DEMO_OUT, index=False)
df_income.to_csv(CENSUS_INCOME_OUT, index=False)

demo_mappings = {
    "TOTAL POPULATION": "Total Population | Total",
    "MALE": "Sex by Age | Total: - Male:",
    "FEMALE": "Sex by Age | Total: - Female:",
    "WHITE": "Race | Total: - White alone",
    "BLACK OR AFRICAN AMERICAN": "Race | Total: - Black or African American alone",
    "AMERICAN INDIAN OR ALASKA NATIVE": "Race | Total: - American Indian and Alaska Native alone",
    "ASIAN": "Race | Total: - Asian alone",
    "ASIAN, CHINESE": "Asian Alone by Selected Groups | Total: - East Asian: - Chinese, except Taiwanese",
    "ASIAN, FILIPINO": "Asian Alone by Selected Groups | Total: - Southeast Asian: - Filipino",
    "ASIAN, JAPANESE": "Asian Alone by Selected Groups | Total: - East Asian: - Japanese",
    "ASIAN, KOREAN": "Asian Alone by Selected Groups | Total: - East Asian: - Korean",
    "NATIVE HAWAIIAN": "Native Hawaiian and Other Pacific Islander Alone by Selected Groups | Total: - Polynesian: - Native Hawaiian",
    "MULTI-RACE": "Race | Total: - Two or More Races:",
    "HISPANIC": "Hispanic or Latino Origin by Specific Origin | Total: - Hispanic or Latino:",
}

df_demo_mapped = pd.DataFrame({
    "state_name": df_demographics["state_name"],
    "county_name": df_demographics["county_name"],
})
for out_col, src_col in demo_mappings.items():
    if src_col in df_demographics.columns:
        df_demo_mapped[out_col] = pd.to_numeric(df_demographics[src_col], errors="coerce").fillna(0)
    else:
        print(f"Warning: {src_col} not found in Census demographics.")

other_asian_cols = [
    "Asian Alone by Selected Groups | Total: - Other Asian, specified",
    "Asian Alone by Selected Groups | Total: - Other Asian, not specified",
]
existing_other_asian = [c for c in other_asian_cols if c in df_demographics.columns]
if existing_other_asian:
    df_demo_mapped["ASIAN, OTHER"] = df_demographics[existing_other_asian].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)

if "Race | Total: - Asian alone" in df_demographics.columns:
    subgroups = [c for c in ["ASIAN, CHINESE", "ASIAN, FILIPINO", "ASIAN, JAPANESE", "ASIAN, KOREAN", "ASIAN, OTHER"] if c in df_demo_mapped.columns]
    asian_total = pd.to_numeric(df_demographics["Race | Total: - Asian alone"], errors="coerce").fillna(0)
    df_demo_mapped["ASIAN, UNSPECIFIED"] = (asian_total - df_demo_mapped[subgroups].sum(axis=1)).clip(lower=0)

if "Race | Total: - Native Hawaiian and Other Pacific Islander alone" in df_demographics.columns:
    nhpi_total = pd.to_numeric(df_demographics["Race | Total: - Native Hawaiian and Other Pacific Islander alone"], errors="coerce").fillna(0)
    nh_val = df_demo_mapped.get("NATIVE HAWAIIAN", pd.Series(0.0, index=df_demo_mapped.index)).fillna(0)
    df_demo_mapped["PACIFIC ISLANDER, (EXCL NATIVE HAWAIIAN)"] = (nhpi_total - nh_val).clip(lower=0)

rename_map = {
    c: f"{c} (Pop)"
    for c in df_demo_mapped.columns
    if c not in ["state_name", "county_name", "TOTAL POPULATION"]
}
df_demo_mapped = df_demo_mapped.rename(columns=rename_map)

if "TOTAL POPULATION" in df_demo_mapped.columns:
    total_pop = pd.to_numeric(df_demo_mapped["TOTAL POPULATION"], errors="coerce").replace(0, np.nan)
    for pop_col in rename_map.values():
        base = pop_col.replace(" (Pop)", "")
        pop_vals = pd.to_numeric(df_demo_mapped[pop_col], errors="coerce")
        df_demo_mapped[f"{base} (% of Pop)"] = ((pop_vals / total_pop) * 100).round(2)

df_demo_mapped.to_csv(CENSUS_DEMO_PREPPED_OUT, index=False)
print(f"Saved prepped Census demographics to: {CENSUS_DEMO_PREPPED_OUT}")


# ---------------------------------------------------------------------
# 5. Census Income Mapping
# ---------------------------------------------------------------------
income_mappings = {
    "COUNTY OVERALL (Median Income)": "Median Household Income in the Past 12 Months (in 2022 Inflation-Adjusted Dollars) | Median household income in the past 12 months (in 2022 inflation-adjusted dollars)",
    "WHITE (Median Income)": "Median Household Income in the Past 12 Months (in 2022 Inflation-Adjusted Dollars) (White Alone Householder) | Median household income in the past 12 months (in 2022 inflation-adjusted dollars)",
    "BLACK OR AFRICAN AMERICAN (Median Income)": "Median Household Income in the Past 12 Months (in 2022 Inflation-Adjusted Dollars) (Black or African American Alone Householder) | Median household income in the past 12 months (in 2022 inflation-adjusted dollars)",
    "AMERICAN INDIAN OR ALASKA NATIVE (Median Income)": "Median Household Income in the Past 12 Months (in 2022 Inflation-Adjusted Dollars) (American Indian and Alaska Native Alone Householder) | Median household income in the past 12 months (in 2022 inflation-adjusted dollars)",
    "ASIAN (Median Income)": "Median Household Income in the Past 12 Months (in 2022 Inflation-Adjusted Dollars) (Asian Alone Householder) | Median household income in the past 12 months (in 2022 inflation-adjusted dollars)",
    "NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER (Median Income)": "Median Household Income in the Past 12 Months (in 2022 Inflation-Adjusted Dollars) (Native Hawaiian and Other Pacific Islander Alone Householder) | Median household income in the past 12 months (in 2022 inflation-adjusted dollars)",
    "MULTI-RACE (Median Income)": "Median Household Income in the Past 12 Months (in 2022 Inflation-Adjusted Dollars) (Two or More Races Householder) | Median household income in the past 12 months (in 2022 inflation-adjusted dollars)",
    "HISPANIC (Median Income)": "Median Household Income in the Past 12 Months (in 2022 Inflation-Adjusted Dollars) (Hispanic or Latino Householder) | Median household income in the past 12 months (in 2022 inflation-adjusted dollars)",
}

df_income_mapped = pd.DataFrame({
    "state_name": df_income["state_name"],
    "county_name": df_income["county_name"],
})
for new_col, census_col in income_mappings.items():
    if census_col in df_income.columns:
        df_income_mapped[new_col] = df_income[census_col]

df_income_mapped.to_csv(CENSUS_INCOME_PREPPED_OUT, index=False)
print(f"Saved prepped Census income to: {CENSUS_INCOME_PREPPED_OUT}")


# ---------------------------------------------------------------------
# 6. Standardize Keys, Alaska Corrections & Merge
# ---------------------------------------------------------------------
df_nass = master_nass.copy()
df_census_demo = df_demo_mapped.copy()
df_census_income = df_income_mapped.copy()

for d in [df_nass, df_census_demo, df_census_income]:
    if "state_name" in d.columns:
        d["state_name"] = d["state_name"].apply(standardize_name)
    if "county_name" in d.columns:
        d["county_name"] = d["county_name"].apply(standardize_name)

alaska_census_to_nass = {
    "ANCHORAGE MUNICIPALITY": "ANCHORAGE",
    "JUNEAU CITY AND": "JUNEAU",
    "ALEUTIANS EAST": "ALEUTIAN ISLANDS",
    "ALEUTIANS WEST": "ALEUTIAN ISLANDS",
}

is_alaska_demo = df_census_demo["state_name"] == "ALASKA"
df_census_demo.loc[is_alaska_demo, "county_name"] = df_census_demo.loc[is_alaska_demo, "county_name"].replace(alaska_census_to_nass)
demo_group_cols = [c for c in ["state_alpha", "state_name", "county_name"] if c in df_census_demo.columns]
df_census_demo = df_census_demo.groupby(demo_group_cols).sum(numeric_only=True).reset_index()

is_alaska_inc = df_census_income["state_name"] == "ALASKA"
df_census_income.loc[is_alaska_inc, "county_name"] = df_census_income.loc[is_alaska_inc, "county_name"].replace(alaska_census_to_nass)
inc_group_cols = [c for c in ["state_alpha", "state_name", "county_name"] if c in df_census_income.columns]
df_census_income = df_census_income.groupby(inc_group_cols).mean(numeric_only=True).reset_index()

merged_df = pd.merge(df_nass, df_census_demo, on=["state_name", "county_name"], how="inner")
merged_df = pd.merge(merged_df, df_census_income, on=["state_name", "county_name"], how="left")

merged_df.to_csv(MERGE_OUT, index=False)
print(f"Saved merged dataset to: {MERGE_OUT} ({merged_df.shape})")

