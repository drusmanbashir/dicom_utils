"""The one place a profile's candidates, selection and regions blocks are applied: case folder -> series to convert.

case_table fills one row per series with every fact the rules read; apply_rules only filters that table, keeping one
series per study date, or per kept body region (z-group) when the profile lists regions. Rules and their reasons:
.spec/series_selection.md.
"""

import logging
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd

from dicom_utils.regions import group_segments, region_groups
from dicom_utils.series import Series, read_case_series

KEY = ["date", "zgroup"]  # one pick per study date and z-group
VARIANT = KEY + ["kernel", "phase"]  # reconstructions of one selected series differ only in thickness


def select(case_folder: Path, prof: dict) -> list:
    """Series of case_folder to convert, each with .region set to its token. Raises when nothing is selected."""
    min_files = prof["candidates"]["min_files"]
    series = read_case_series(case_folder, min_files)
    if not series:
        raise ValueError(f"No series folder with at least {min_files} files")
    table = case_table(series, prof)
    chosen = apply_rules(table, prof)
    if chosen.empty:
        raise ValueError("No series passes the profile's selection")
    picks = []
    for row in chosen.itertuples():
        row.series.region = row.region
        picks.append(row.series)
    logging.info("Case %s: %d series selected", case_folder, len(picks))
    return picks


def series_facts(s: Series, prof: dict) -> dict:
    """Table row of one series; the study and region columns start at defaults and case_table sets them."""
    candidates = prof["candidates"]
    modalities = [m.upper() for m in candidates["modalities"]]
    excluded = [val.upper() for val in candidates["exclude_image_type"]]
    modality = str(s.header.get("Modality", "")).upper()
    image_type = [str(x).upper() for x in s.header.get("ImageType", [])]
    excluded_type = any(val in im for val in excluded for im in image_type)
    has_z = not math.isnan(s.z0)
    row = {
        "series": s,
        "date": str(s.header.get("StudyDate", "")),
        "number": s.header.get("SeriesNumber"),
        "description": str(s.header.get("SeriesDescription", "")),
        "modality": modality,
        "excluded_type": excluded_type,
        "has_z": has_z,
        "candidate": modality in modalities and not excluded_type and has_z,
        "orientation": s.orientation,
        "kernel": s.kernel_class(prof["kernel_map"]),
        "phase": s.phase,
        "contrast": s.contrast,
        "contrast_in_header": s.contrast_in_header,
        "t0": s.t0,
        "t1": s.t1,
        "study_contrast": False,
        "zgroup": -1,
        "region": "",
        "region_kept": False,
        "contrast_ok": False,
        "wants_none": False,
    }
    return row


def case_table(series: list, prof: dict) -> pd.DataFrame:
    """One row per series of a case with every column the rules read, all filled here: per-series facts, then per
    study date (candidates only) the study's contrast and the z-group and region rule of its series in a kept orientation."""
    orientations = prof["selection"]["orientation"]
    rows = [series_facts(s, prof) for s in series]
    by_date = defaultdict(list)
    for row in rows:
        if row["candidate"]:
            by_date[row["date"]].append(row)
    for study in by_date.values():
        study_contrast = any(row["contrast"] for row in study)
        for row in study:
            row["study_contrast"] = study_contrast
        oriented = [row for row in study if row["orientation"] in orientations]
        if oriented:
            set_regions(oriented, prof)
    table = pd.DataFrame(rows)
    return table


def set_regions(rows: list, prof: dict) -> None:
    """z-group, region token and the profile's region rule for one study's candidate rows in a kept orientation; one group
    when the profile lists no regions."""
    regions = prof["regions"]
    series = [row["series"] for row in rows]
    if regions:
        groups = region_groups(series, prof["selection"]["region_overlap"])
        segments = group_segments(groups)
    else:
        groups = [series]
        segments = [()]
    row_of = {id(row["series"]): row for row in rows}
    for zgroup, (group, segs) in enumerate(zip(groups, segments)):
        wanted = [seg for seg in segs if seg in regions]
        rules = [regions[seg]["contrast"] for seg in wanted]
        for s in group:
            row = row_of[id(s)]
            row["zgroup"] = zgroup
            row["region"] = "".join(segs) or "noregion"
            row["region_kept"] = not segs or bool(wanted)
            row["contrast_ok"] = all(not rule or row["contrast"] in rule for rule in rules)
            row["wants_none"] = any(False in rule for rule in rules)


SCAN_GAP_S = 5.0  # reconstructions of one scan: same window, or instants < 0.1 s apart (Philips stamps one time per
                  # series, DAR043 case 1); separate scans: >= ~25 s apart (CPTAC-UCEC C3N-00729 pre/post: 2.5 min)


def scan_count(group: pd.DataFrame) -> int:
    """Separate scans in a group: AcquisitionTime windows (t0, t1) more than SCAN_GAP_S apart; untimed series are not
    counted."""
    timed = group.dropna(subset=["t0"]).sort_values("t0")
    count = 0
    end = -math.inf
    for t0, t1 in zip(timed.t0, timed.t1):
        if t0 > end + SCAN_GAP_S:
            count += 1
        end = max(end, t1)
    return count


def apply_rules(table: pd.DataFrame, prof: dict) -> pd.DataFrame:
    """Profile rules over the case table, in order: candidates, selection.contrast, selection.orientation, regions keep
    rule, contrast-tagged over untagged (unless a region rule is [false]), selection.kernels, selection.phase, one scan
    per region, lowest SeriesNumber, then thickness_pick among that series' reconstructions. One row per pick, by date
    then z."""
    sel = prof["selection"]
    df = table[table.candidate]
    if sel["contrast"] != "any":
        wants_contrast = sel["contrast"] == "required"
        df = df[df.study_contrast == wants_contrast]
    df = df[df.orientation.isin(sel["orientation"])]
    unknown = sorted(set(df.kernel[df.kernel.str.startswith("unknown:")]))
    if unknown:
        logging.warning("Kernels not in kernels.yaml: %s", unknown)
    df = df[df.region_kept & df.contrast_ok]
    group_has_header_contrast = df.groupby(KEY)["contrast_in_header"].transform("any")
    df = df[df.contrast_in_header | ~group_has_header_contrast | df.wants_none]
    if sel["kernels"] != "any":
        df = df[df.kernel.isin(sel["kernels"])]
    routine = df.phase == "routine"
    has_routine = routine.groupby([df.date, df.zgroup]).transform("any")
    phase_keep = {"prefer_routine": routine | ~has_routine, "routine_only": routine, "any": routine | ~routine}
    df = df[phase_keep[sel["phase"]]]
    if prof["regions"]:  # without regions a group is the whole study, not one region
        for _, group in df.groupby(KEY):
            if scan_count(group) > 1:
                found = list(zip(group.description, group.number))
                raise ValueError(f"Study {group.date.iloc[0]}, region {group.region.iloc[0]}: separate scans "
                                 f"(AcquisitionTime) that no contrast tag or phase word tells apart "
                                 f"(SeriesDescription, SeriesNumber): {found}")
    by_number = df.sort_values("number", kind="stable")
    selected = by_number.groupby(KEY).head(1)
    variants = by_number.merge(selected[VARIANT], on=VARIANT)
    picks = thickness_pick(variants, sel["min_mm"])
    picks = picks.sort_values(KEY)
    return picks


def thickness_pick(variants: pd.DataFrame, min_mm: float) -> pd.DataFrame:
    """One row per (date, z-group) from the reconstructions of its selected series: the thickest thinner than min_mm,
    else the thinnest. Ties go to more files, then the lower SeriesNumber."""
    thickness = [s.thickness_mm for s in variants.series]
    fewer_files = [-s.nfiles for s in variants.series]
    table = variants.assign(thickness=thickness, fewer_files=fewer_files)
    below = table.thickness < min_mm
    any_below = below.groupby([table.date, table.zgroup]).transform("any")
    none_below = ~any_below
    pool = table[below | none_below]
    thinner_last = -pool.thickness
    order = pool.thickness.where(pool.thickness >= min_mm, thinner_last)
    ranked = pool.assign(order=order)
    ranked = ranked.sort_values(["order", "fewer_files", "number"], kind="stable")
    picks = ranked.groupby(KEY).head(1)
    return picks
