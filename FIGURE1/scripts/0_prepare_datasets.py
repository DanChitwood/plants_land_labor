from collections import Counter
import datetime
import os
import re
import numpy as np
import pandas as pd

# 1. Define relative paths (assuming execution from ./scripts/)
maize_input_path = os.path.join("..", "data", "BaseMaicesNativos_maize.csv")
teocintle_input_path = os.path.join(
    "..", "data", "BaseMaicesNativos_teocintle.csv"
)
output_dir = os.path.join("..", "outputs", "datasets")

maize_output_path = os.path.join(output_dir, "maize_df.csv")
teocintle_output_path = os.path.join(output_dir, "teocintle_df.csv")
usos_wc_path = os.path.join(output_dir, "usos_word_count.csv")
cultivos_wc_path = os.path.join(
    output_dir, "cultivos_asociados_policultivo_word_count.csv"
)

os.makedirs(output_dir, exist_ok=True)


def normalize_nd_to_nan(series):
  return series.apply(
      lambda x: np.nan if isinstance(x, str) and x.strip().upper() == "ND" else x
  )


# =====================================================================
# PART 1: MAIZE DATASET
# =====================================================================
maize_base_columns = [
    "Raza primaria",
    "Estado",
    "Municipio",
    "Altitud",
    "Longitud",
    "Latitud",
    "Usos",
    "Usos del grano",
    "Época de siembra_uniformizada1",
    "Época de siembra_uniformizada2",
    "Época de cosecha_uniformizada1",
    "Época de cosecha_uniformizada2",
    "Sistema de Cultivo",
    "Indicar cultivos asociados en el policultivo",
]

df = pd.read_csv(maize_input_path, usecols=maize_base_columns, low_memory=False)
df = df.replace(r"^\s*$", np.nan, regex=True)

# Convert 'ND' to NaN in specified columns
for col in [
    "Raza primaria",
    "Municipio",
    "Indicar cultivos asociados en el policultivo",
]:
  df[col] = normalize_nd_to_nan(df[col])

# Convert Altitud 9999 sentinel values to NaN
df["Altitud"] = pd.to_numeric(df["Altitud"], errors="coerce")
df.loc[df["Altitud"] == 9999, "Altitud"] = np.nan

# Standardize 'Sistema de Cultivo'
df["Sistema de Cultivo"] = df["Sistema de Cultivo"].replace(
    {"Monocultivo, Policultivo": "Policultivo"}
)

# Date parsing to 365-day calendar (non-leap reference year: 2023)
MONTH_MAP = {
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9,
    "setiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
}
KNOWN_INVALID_DATES = {"nd", "mayo", "31 de noviembre"}
unprocessed_dates = {}


def spanish_date_to_doy(val, col_name):
  if pd.isna(val):
    return np.nan
  s = str(val).strip().lower()
  if s in KNOWN_INVALID_DATES:
    return np.nan

  match = re.match(r"^(\d{1,2})\s+de\s+([a-záéíóú]+)$", s)
  if match:
    day = int(match.group(1))
    month_str = match.group(2)
    if month_str in MONTH_MAP:
      try:
        dt = datetime.date(2023, MONTH_MAP[month_str], day)
        return dt.timetuple().tm_yday
      except ValueError:
        pass

  unprocessed_dates.setdefault(col_name, Counter())[val] += 1
  return np.nan


date_col_mapping = {
    "Época de siembra_uniformizada1": "plant_day_1",
    "Época de siembra_uniformizada2": "plant_day_2",
    "Época de cosecha_uniformizada1": "harvest_day_1",
    "Época de cosecha_uniformizada2": "harvest_day_2",
}

for src_col, new_col in date_col_mapping.items():
  df[src_col] = df[src_col].apply(
      lambda x: np.nan
      if isinstance(x, str) and x.strip().lower() in KNOWN_INVALID_DATES
      else x
  )
  df[new_col] = df[src_col].apply(lambda x: spanish_date_to_doy(x, src_col))


def export_word_counts(series_list, filepath):
  counter = Counter()
  for series in series_list:
    for val in series.dropna():
      cleaned = re.sub(r"[^\w\s]", " ", str(val).lower())
      cleaned = cleaned.replace("_", " ")
      counter.update(cleaned.split())
  wc_df = pd.DataFrame(counter.most_common(), columns=["word", "count"])
  wc_df.to_csv(filepath, index=False)
  return len(wc_df)


usos_unique_words = export_word_counts(
    [df["Usos"], df["Usos del grano"]], usos_wc_path
)
cultivos_unique_words = export_word_counts(
    [df["Indicar cultivos asociados en el policultivo"]], cultivos_wc_path
)

maize_final_columns = maize_base_columns + list(date_col_mapping.values())
df = df[maize_final_columns]
df.to_csv(maize_output_path, index=False, na_rep="NaN")

print(f"Saved maize dataset to: {maize_output_path} ({len(df)} rows)")
print(
    f"Saved Usos word counts to: {usos_wc_path} ({usos_unique_words} unique"
    " words)"
)
print(
    f"Saved Cultivos asociados word counts to: {cultivos_wc_path}"
    f" ({cultivos_unique_words} unique words)\n"
)

print("=" * 70)
print("MAIZE DATE CONVERSION DIAGNOSTICS (Unexpected unprocessed values):")
if not unprocessed_dates:
  print("  All non-NaN date strings converted cleanly to 1-365 day numbers!")
else:
  for col, counts in unprocessed_dates.items():
    print(f"  * {col}:")
    for bad_val, cnt in counts.most_common():
      print(f"      - '{bad_val}': {cnt} occurrences")
print("=" * 70)

maize_continuous_cols = {
    "Altitud",
    "Longitud",
    "Latitud",
    "plant_day_1",
    "plant_day_2",
    "harvest_day_1",
    "harvest_day_2",
}

for col in maize_final_columns:
  valid_count = df[col].notna().sum()
  nan_count = df[col].isna().sum()

  print(f"\nMAIZE VARIABLE: {col}")
  print(f"  - Valid entries : {valid_count}")
  print(f"  - Missing (NaN) : {nan_count}")

  if valid_count == 0:
    print("  - No valid entries to summarize.")
  elif col in maize_continuous_cols:
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    print("  - Continuous Summary Stats (excluding NaNs):")
    print(f"      * Mean   : {s.mean():.4f}")
    print(f"      * SD     : {s.std():.4f}")
    print(f"      * Min    : {s.min():.4f}")
    print(f"      * 25%    : {s.quantile(0.25):.4f}")
    print(f"      * Median : {s.median():.4f}")
    print(f"      * 75%    : {s.quantile(0.75):.4f}")
    print(f"      * Max    : {s.max():.4f}")
  else:
    print("  - Top factor levels (excluding NaNs):")
    counts = df[col].value_counts().head(10)
    percents = (df[col].value_counts(normalize=True).head(10)) * 100
    for level, count in counts.items():
      print(f"      * {level}: {count} ({percents[level]:.2f}%)")
  print("-" * 70)


# =====================================================================
# PART 2: TEOCINTLE DATASET
# =====================================================================
teo_columns = ["Taxa", "Raza", "Estado", "Municipio", "Longitud", "Latitud"]

teo_df = pd.read_csv(teocintle_input_path, usecols=teo_columns, low_memory=False)
teo_df = teo_df.replace(r"^\s*$", np.nan, regex=True)

for col in teo_columns:
  teo_df[col] = normalize_nd_to_nan(teo_df[col])

for coord_col in ["Longitud", "Latitud"]:
  teo_df[coord_col] = pd.to_numeric(teo_df[coord_col], errors="coerce")
  teo_df.loc[teo_df[coord_col].isin([9999, -9999]), coord_col] = np.nan

teo_df = teo_df[teo_columns]
teo_df.to_csv(teocintle_output_path, index=False, na_rep="NaN")

print(
    f"\nSaved teocintle dataset to: {teocintle_output_path} ({len(teo_df)}"
    " rows)"
)
print("=" * 70)

for col in ["Taxa", "Raza", "Estado", "Municipio"]:
  valid_count = teo_df[col].notna().sum()
  nan_count = teo_df[col].isna().sum()
  print(f"\nTEOCINTLE VARIABLE: {col}")
  print(f"  - Valid entries : {valid_count}")
  print(f"  - Missing (NaN) : {nan_count}")
  if valid_count > 0:
    counts = teo_df[col].value_counts()
    percents = teo_df[col].value_counts(normalize=True) * 100
    print("  - All detected levels (excluding NaNs):")
    for level, cnt in counts.items():
      print(f"      * {level}: {cnt} ({percents[level]:.2f}%)")
  else:
    print("  - No valid entries to summarize.")

for coord_col in ["Longitud", "Latitud"]:
  s = teo_df[coord_col].dropna()
  valid_count = len(s)
  nan_count = teo_df[coord_col].isna().sum()
  print(f"\nTEOCINTLE VARIABLE: {coord_col}")
  print(f"  - Valid entries : {valid_count}")
  print(f"  - Missing (NaN) : {nan_count}")
  if valid_count > 0:
    print("  - Continuous Summary Stats (excluding NaNs):")
    print(f"      * Mean   : {s.mean():.6f}")
    print(f"      * SD     : {s.std():.6f}")
    print(f"      * Min    : {s.min():.6f}")
    print(f"      * 25%    : {s.quantile(0.25):.6f}")
    print(f"      * Median : {s.median():.6f}")
    print(f"      * 75%    : {s.quantile(0.75):.6f}")
    print(f"      * Max    : {s.max():.6f}")
  else:
    print("  - No valid entries to summarize.")

taxa_raza_pairs = (
    teo_df[["Taxa", "Raza"]]
    .drop_duplicates()
    .sort_values(["Taxa", "Raza"], na_position="last")
)
print("\nUNIQUE Taxa + Raza COMBINATIONS (TEOCINTLE):")
for _, r in taxa_raza_pairs.iterrows():
  t_val = "NaN" if pd.isna(r["Taxa"]) else r["Taxa"]
  r_val = "NaN" if pd.isna(r["Raza"]) else r["Raza"]
  print(f"  - Taxa: {t_val} | Raza: {r_val}")
print("=" * 70)

