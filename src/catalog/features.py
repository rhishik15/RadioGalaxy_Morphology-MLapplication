from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "Source_Name",
    "RA",
    "DEC",
    "Total_flux",
    "Peak_flux",
    "Isl_rms",
    "DC_Maj",
    "DC_Min",
    "Maj",
    "Min",
    "S_Code",
]

CANDIDATE_OUTPUT_COLUMNS = [
    "Source_Name",
    "RA",
    "DEC",
    "Total_flux",
    "Peak_flux",
    "Isl_rms",
    "DC_Maj",
    "DC_Min",
    "Maj",
    "Min",
    "S_Code",
    "flux_ratio",
    "snr",
    "major_axis",
    "minor_axis",
    "axis_ratio",
    "feature_quality_status",
    "feature_exclusion_reason",
]


def fix_big_endian_array(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.byteorder == ">":
        return array.byteswap().view(array.dtype.newbyteorder("="))
    return array


def fits_chunk_to_frame(fits_data: Any, start: int, stop: int, columns: list[str]) -> pd.DataFrame:
    chunk = fits_data[start:stop]
    frame_data: dict[str, np.ndarray] = {}
    for column in columns:
        values = fix_big_endian_array(chunk[column])
        if values.dtype.kind == "S":
            values = np.char.decode(values, encoding="utf-8")
        frame_data[column] = values
    return pd.DataFrame(frame_data)


def add_candidate_features(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    for column in ["Total_flux", "Peak_flux", "Isl_rms", "DC_Maj", "DC_Min", "Maj", "Min"]:
        output[column] = pd.to_numeric(output[column], errors="coerce")
    output["major_axis"] = np.where(output["DC_Maj"] > 0, output["DC_Maj"], output["Maj"])
    output["minor_axis"] = np.where(output["DC_Min"] > 0, output["DC_Min"], output["Min"])
    output["flux_ratio"] = np.nan
    output["snr"] = np.nan
    output["axis_ratio"] = np.nan
    reasons = pd.Series("", index=output.index, dtype=object)

    total_flux_valid = _positive_finite(output["Total_flux"])
    peak_flux_valid = _positive_finite(output["Peak_flux"])
    isl_rms_valid = _positive_finite(output["Isl_rms"])
    major_axis_valid = _positive_finite(pd.Series(output["major_axis"], index=output.index))
    minor_axis_valid = _positive_finite(pd.Series(output["minor_axis"], index=output.index))

    reasons = _append_reason(reasons, ~total_flux_valid, "missing_total_flux")
    reasons = _append_reason(reasons, ~peak_flux_valid, "invalid_peak_flux")
    reasons = _append_reason(reasons, ~isl_rms_valid, "invalid_isl_rms")
    reasons = _append_reason(reasons, ~major_axis_valid, "invalid_major_axis")
    reasons = _append_reason(reasons, ~minor_axis_valid, "invalid_minor_axis")
    if "S_Code" in output.columns:
        s_code = output["S_Code"].astype(str).str.strip()
        invalid_s_code = output["S_Code"].isna() | s_code.eq("") | s_code.str.lower().isin({"nan", "none"})
        reasons = _append_reason(reasons, invalid_s_code, "invalid_s_code")

    flux_ok = total_flux_valid & peak_flux_valid
    snr_ok = peak_flux_valid & isl_rms_valid
    axis_ok = major_axis_valid & minor_axis_valid
    output.loc[flux_ok, "flux_ratio"] = output.loc[flux_ok, "Total_flux"] / output.loc[flux_ok, "Peak_flux"]
    output.loc[snr_ok, "snr"] = output.loc[snr_ok, "Peak_flux"] / output.loc[snr_ok, "Isl_rms"]
    output.loc[axis_ok, "axis_ratio"] = output.loc[axis_ok, "major_axis"] / output.loc[axis_ok, "minor_axis"]

    axis_ratio_valid = _positive_finite(output["axis_ratio"])
    reasons = _append_reason(reasons, axis_ok & ~axis_ratio_valid, "invalid_axis_ratio")
    finite_features = output[["flux_ratio", "snr", "major_axis", "minor_axis", "axis_ratio"]].apply(np.isfinite).all(axis=1)
    reasons = _append_reason(reasons, ~finite_features, "non_finite_feature")

    output["feature_exclusion_reason"] = reasons.replace("", pd.NA)
    output["feature_quality_status"] = np.where(output["feature_exclusion_reason"].isna(), "OK", "EXCLUDED")
    return output


def required_columns_present(columns: list[str]) -> set[str]:
    return set(REQUIRED_COLUMNS).difference(columns)


def filter_candidates(frame: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    required_for_filter = [
        "Total_flux",
        "Peak_flux",
        "Isl_rms",
        "major_axis",
        "minor_axis",
        "axis_ratio",
        "flux_ratio",
        "snr",
        "S_Code",
    ]
    usable = frame.dropna(subset=required_for_filter).copy()
    s_code = usable["S_Code"].astype(str).str.strip()
    usable.loc[:, "feature_exclusion_reason"] = usable["feature_exclusion_reason"].fillna("")
    invalid_s_code = s_code.eq("") | s_code.str.lower().isin({"nan", "none"})
    usable.loc[invalid_s_code, "feature_exclusion_reason"] = usable.loc[invalid_s_code, "feature_exclusion_reason"].map(
        lambda value: _join_reason(value, "invalid_s_code")
    )
    usable.loc[invalid_s_code, "feature_quality_status"] = "EXCLUDED"
    mask = (
        usable["feature_quality_status"].eq("OK")
        & (usable["snr"] > float(filters["snr_min"]))
        & (usable["flux_ratio"] > float(filters["flux_ratio_min"]))
        & (usable["major_axis"] > float(filters["major_axis_min"]))
        & (usable["axis_ratio"] > float(filters["axis_ratio_min"]))
        & (s_code != str(filters["exclude_s_code"]))
        & ~invalid_s_code
    )
    return usable.loc[mask, CANDIDATE_OUTPUT_COLUMNS].reset_index(drop=True)


def feature_quality_summary(frame: pd.DataFrame) -> pd.DataFrame:
    if "feature_exclusion_reason" not in frame.columns:
        return pd.DataFrame(columns=["reason", "count"])
    reasons = frame["feature_exclusion_reason"].dropna().astype(str).str.split(";").explode()
    reasons = reasons[reasons.ne("")]
    if reasons.empty:
        return pd.DataFrame([{"reason": "OK", "count": int(len(frame))}])
    summary = reasons.value_counts().rename_axis("reason").reset_index(name="count")
    ok_count = int(frame["feature_quality_status"].eq("OK").sum()) if "feature_quality_status" in frame.columns else 0
    return pd.concat([pd.DataFrame([{"reason": "OK", "count": ok_count}]), summary], ignore_index=True)


def _positive_finite(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return np.isfinite(numeric) & (numeric > 0.0)


def _append_reason(reasons: pd.Series, mask: pd.Series, reason: str) -> pd.Series:
    output = reasons.copy()
    output.loc[mask] = output.loc[mask].map(lambda value: _join_reason(value, reason))
    return output


def _join_reason(value: object, reason: str) -> str:
    current = "" if pd.isna(value) else str(value)
    if not current:
        return reason
    parts = current.split(";")
    if reason in parts:
        return current
    return f"{current};{reason}"
