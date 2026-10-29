"""Which columns are model features, what role each plays, and the feature sets a model may draw from.

Shared by data_inputs.ipynb, visualizations.ipynb and leakage_check.py so there is one definition.

Two kinds of hazard information must never meet in one feature set:
- HINDCAST: known only after the storm (best track `_bt`, observed rain/soil moisture, anything timed off
  the best-track landfall or arrival).
- FORECAST: known at the advisory time (NHC OFCL `fc_`, wind speed probabilities `wsp`, WPC QPF `qpf72`,
  P-Surge `psurge`).
Static exposure / vulnerability / time features are available at forecast time and go in every set.
"""
import inputs_pipeline as ip

HAZARD_BT = ["dist_km_bt", "signed_dist_km_bt", "speed_kmh_bt", "vmax_kt_near_bt", "r34_max_near_bt",
             "r50_max_near_bt", "r64_max_near_bt", "track_vmax_kt_bt", "dist_landfall_km_bt",
             "landfall_vmax_kt", "wind_peak_kt_bt", "wind_peak_max_kt_bt", "gust_peak_kt_bt",
             "hrs_ge34kt_bt", "hrs_ge50kt_bt", "hrs_ge64kt_bt"]
HAZARD_OBS = ["rain_obs_mm_mean", "rain_obs_mm_max", "soil_moisture_7d"]
HAZARD_FC48 = ["fc48_" + c.removeprefix("fc_") for c in ip.FC_SNAPSHOT_COLS]
# `customers` is EAGLE-I's modeled customer count (the label denominator): kept in the table, not a feature.
EXPOSURE = ["population", "pop_density_per_km2", "n_substations", "substations_per_1000km2",
            "tx_line_km", "tx_line_km_per_km2", "tx_line_km_ge230kv", "road_km", "road_km_per_km2"]
VULNERABILITY = ["tree_canopy_pct", "nlcd_forest_pct", "nlcd_developed_pct", "nlcd_wetland_pct", "canopy_height_m",
                 "pct_mobile_homes", "median_year_built", "pct_age65plus", "median_hh_income", "svi_overall",
                 "saidi_noMED", "saifi_noMED", "n_utilities", "util_share_iou", "util_share_coop",
                 "util_share_public", "elev_mean_m", "pct_below_3m"]
TIME = ["landfall_month"]
STATIC = EXPOSURE + VULNERABILITY + TIME

FEATURE_GROUPS = {
    "hazard (best track)": HAZARD_BT,
    "hazard (observed)": HAZARD_OBS,
    "hazard (forecast ~48 h)": HAZARD_FC48,
    "exposure": EXPOSURE,
    "vulnerability": VULNERABILITY,
    "time": TIME,
}
FEATURES = [c for g in FEATURE_GROUPS.values() for c in g]
VALIDATION_ONLY = ["era5_gust_kt_mean", "era5_gust_kt_max"]

# per-advisory forecast features, as they appear in forecast_leads.parquet / inputs_forecast.parquet
FC_LEAD_FEATURES = ["fc_dist_km", "fc_signed_dist_km", "fc_vmax_kt_near", "fc_speed_kmh", "fc_hrs_to_closest",
                    "fc_hrs_to_34kt", "fc_wind_peak_kt", "fc_wind_peak_max_kt", "fc_gust_peak_kt", "fc_hrs_ge34kt",
                    "fc_hrs_ge50kt", "fc_hrs_ge64kt", "wsp34_mean_pct", "wsp34_max_pct", "wsp50_mean_pct",
                    "wsp50_max_pct", "wsp64_mean_pct", "wsp64_max_pct", "qpf72_mean_mm", "qpf72_max_mm",
                    "psurge3_mean_pct", "psurge3_max_pct", "psurge6_mean_pct", "psurge6_max_pct",
                    "n_subst_psurge3_ge10pct"]

FEATURE_SETS = {
    "hindcast_bt": HAZARD_BT + HAZARD_OBS + STATIC,       # "perfect forecast" upper bound
    "forecast_fc48": HAZARD_FC48 + STATIC,                # one ~48 h advisory per storm (pairs table)
    "forecast_leads": FC_LEAD_FEATURES + STATIC,          # one advisory per pair per lead bucket
}

# label and label-derived columns (EAGLE-I outages); none may be a feature
LABEL_COLUMNS = ["peak_customers_out", "peak_customers_out_raw", "n_eaglei_rows", "peak_time", "peak_frac",
                 "peak_frac_clipped", "label_status", "window_truncated", "customers", "customers_source"]

# hindcast columns without a `_bt` suffix
HINDCAST_EXTRA = ["landfall_vmax_kt", "landfall_pmin_mb", "lifetime_vmax_kt", "landfall_time", "lead_time_h",
                  "lead_to_mainland_h", "fc48_lead_time_h", "rain_obs_mm_mean", "rain_obs_mm_max",
                  "soil_moisture_7d", "sm_ref", "era5_gust_kt_mean", "era5_gust_kt_max", "ref_time_kind",
                  "first_us_landfall", "us_mainland_landfall", "mainland_landfall_vmax_kt", "mainland_minus_first_h",
                  "actual_lead_h"]
FORECAST_PREFIXES = ("fc_", "fc48_", "wsp", "qpf72", "psurge", "n_subst_psurge")


def is_hindcast(col):
    return col.endswith("_bt") or col in HINDCAST_EXTRA


def is_forecast(col):
    return col.startswith(FORECAST_PREFIXES) and not is_hindcast(col)
