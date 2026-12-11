"""The one place a profile's candidates, selection and regions blocks are applied: case folder -> series to convert.

Per study date: one series, or one per kept body region when the profile lists regions; the lowest SeriesNumber
passing the kernel and phase filters. Rules and their reasons: series_selection.md (repo root).
"""

import logging
import math
from collections import defaultdict
from pathlib import Path

from dicom_utils.regions import group_segments, region_groups, token
from dicom_utils.series import Series, read_case_series


def select(case_folder: Path, prof: dict, study_date=None) -> list:
    """Series of case_folder to convert (only study_date when given), each with .region set.

    Raises when nothing is selected or the picks span more than selection.max_studies_per_case study dates.
    """
    series = read_case_series(case_folder, prof["candidates"]["min_files"])
    by_date = defaultdict(list)
    for s in series:
        if is_candidate(s, prof["candidates"]):
            date = str(s.header.get("StudyDate", ""))
            by_date[date].append(s)
    dates = sorted(by_date)
    if study_date:
        dates = [study_date] if study_date in by_date else []
    picks = []
    for date in dates:
        picks += select_study(by_date[date], prof)
    if not picks:
        raise ValueError("No suitable axial CT series")
    picked_dates = {str(s.header.get("StudyDate", "")) for s in picks}
    max_studies = prof["selection"]["max_studies_per_case"]
    if len(picked_dates) > max_studies:
        raise ValueError(f"Number of study dates exceeds max_studies_per_case={max_studies}")
    logging.info("Case %s: %d series selected", case_folder, len(picks))
    return picks


def is_candidate(s: Series, candidates: dict) -> bool:
    """candidates block: Modality listed, no excluded ImageType value, and z positions (an image volume)."""
    modality = str(s.header.get("Modality", "")).upper()
    modalities = {m.upper() for m in candidates["modalities"]}
    if modality not in modalities:
        return False
    image_type = [str(x).upper() for x in s.header.get("ImageType", [])]
    excluded = [val.upper() for val in candidates["exclude_image_type"]]
    if any(val in im for val in excluded for im in image_type):
        return False
    has_z = not math.isnan(s.z0)
    return has_z


def has_contrast(s: Series) -> bool:
    """This series' own contrast: a Contrast/Bolus tag set, else contrast named in StudyDescription."""
    given = s.contrast_tagged or s.contrast_given
    return given


def passes_contrast(s: Series, rules: list) -> bool:
    """Every regions contrast rule ([] any, [true], [false]) holds for has_contrast(s)."""
    given = has_contrast(s)
    passes = all(not rule or given in rule for rule in rules)
    return passes


def scan_count(series: list) -> int:
    """Separate scans among series: AcquisitionTime windows that do not overlap; series without one are not counted."""
    timed = sorted((s for s in series if not math.isnan(s.t0)), key=lambda s: s.t0)
    count = 0
    end = -math.inf
    for s in timed:
        if s.t0 > end:
            count += 1
        end = max(end, s.t1)
    return count


def select_study(series: list, prof: dict) -> list:
    """One study's candidates -> picks: selection.contrast, axial only, then per study or per z-group region:
    regions keep rule, contrast-tagged series over untagged ones (unless a region rule is [false]), selection.kernels,
    selection.phase, lowest SeriesNumber; raises when what remains spans separate scans."""
    sel = prof["selection"]
    regions = prof["regions"]
    date = series[0].header.get("StudyDate", "")
    wants_contrast = sel["contrast"] == "required"
    if sel["contrast"] != "any" and series[0].contrast_given != wants_contrast:
        logging.info("Study %s skipped: profile contrast=%s", date, sel["contrast"])
        return []
    axial = [s for s in series if s.is_axial]
    if not axial:
        descs = [s.header.get("SeriesDescription", "") for s in series]
        raise ValueError(f"No axial CT series in study {date}; series: {descs}")
    kernels = {s.kernel_class(prof["kernel_map"]) for s in axial}
    unknown = sorted(k for k in kernels if k.startswith("unknown:"))
    if unknown:
        logging.warning("Study %s: kernels not in kernels.yaml: %s", date, unknown)
    if regions:
        groups = region_groups(axial, sel["region_overlap"])
        segments = group_segments(groups)
    else:
        groups = [axial]
        segments = [()]
    picks = []
    for group, segs in zip(groups, segments):
        rules = []
        if segs:
            wanted = [seg for seg in segs if seg in regions]
            if not wanted:
                continue
            rules = [regions[seg]["contrast"] for seg in wanted]
            group = [s for s in group if passes_contrast(s, rules)]
        wants_none = any(False in rule for rule in rules)
        if not wants_none:
            tagged = [s for s in group if s.contrast_tagged]
            group = tagged or group
        kept = [s for s in group if sel["kernels"] == "any" or s.kernel_class(prof["kernel_map"]) in sel["kernels"]]
        routine = [s for s in kept if s.phase == "routine"]
        routine_or_kept = routine or kept
        pools = {"prefer_routine": routine_or_kept, "routine_only": routine, "any": kept}
        pool = pools[sel["phase"]]
        if not pool:
            continue
        if regions and scan_count(pool) > 1:  # without regions the pool is the whole study, not one region
            descs = [(s.header.get("SeriesDescription", ""), int(s.header.SeriesNumber)) for s in pool]
            raise ValueError(f"Study {date}, region {token(segs)}: separate scans (AcquisitionTime) that no contrast tag "
                             f"or phase word tells apart (SeriesDescription, SeriesNumber): {descs}")
        pick = min(pool, key=lambda s: int(s.header.SeriesNumber))
        pick.region = segs
        picks.append(pick)
    return picks
