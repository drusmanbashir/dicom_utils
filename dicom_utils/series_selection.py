"""Which axial CT series of a study are converted, under a profile's selection block (dicom_utils.profiles).

Per study: one series per (body region, contrast phase, kernel class, metal-artifact reduction),
the thickness variant chosen by pick_by_thickness. Rules and their reasons: series_selection.md (repo root).
"""

import math
import re
from collections import defaultdict

import numpy as np
from pydicom.multival import MultiValue

from dicom_utils.helpers import contrast_phase
from dicom_utils.regions import RegionRules
from dicom_utils.series import Series

MAR = re.compile(r"\b(?:o-?mar|imar|mar)\b", re.I)
NON_MAR = re.compile(r"\bnon[\s-]?(?:o-?|i)?mar\b", re.I)


def _desc(header) -> str:
    return str(getattr(header, "SeriesDescription", ""))


def is_axial(header) -> bool:
    """False if SeriesDescription names cor/sag or the IOP slice normal has |z| <= 0.8.

    Missing or degenerate ImageOrientationPatient counts as axial.
    """
    desc = _desc(header).lower()
    is_cor = re.search(r"\bcor\b", desc) is not None
    is_sag = re.search(r"\bsag\b", desc) is not None
    if is_cor or is_sag:
        return False
    iop = getattr(header, "ImageOrientationPatient", None)
    if iop is None or len(iop) < 6:
        return True
    row = np.array(iop[:3], float)
    col = np.array(iop[3:6], float)
    normal = np.cross(row, col)
    nnorm = float(np.linalg.norm(normal))
    if nnorm == 0:
        return True
    z_fraction = abs(normal[2]) / nnorm
    axial = z_fraction > 0.8
    return axial


def slice_thickness_mm(header) -> float:
    """SliceThickness in mm; 999 when the tag is missing."""
    value = getattr(header, "SliceThickness", 999)
    if value is None or str(value).strip() == "":
        raise ValueError("Empty SliceThickness")
    thickness = float(value)
    if not math.isfinite(thickness) or thickness <= 0:
        raise ValueError(f"Invalid SliceThickness: {value}")
    return thickness


def kernel_class(header, kernel_map: dict) -> str:
    """kernels.yaml class of the ConvolutionKernel code; 'unknown:<vendor>:<code>' when the map lacks it."""
    kernel = header.get("ConvolutionKernel", "")
    if isinstance(kernel, MultiValue):  # 'I70f\\3' reads as 2 values
        kernel = kernel[0]
    code = str(kernel).strip()
    manufacturer_words = str(header.get("Manufacturer", "")).split()
    vendor = manufacturer_words[0] if manufacturer_words else ""
    vendor_kernels = kernel_map.get(vendor, {})
    kclass = vendor_kernels.get(code)
    if not kclass:
        kclass = f"unknown:{vendor}:{code}"
    return kclass


def is_mar(header) -> bool:
    """Metal-artifact-reduced reconstruction (O-MAR, iMAR); 'Non O-MAR' is not."""
    desc = _desc(header)
    has_mar = MAR.search(desc) is not None
    has_non_mar = NON_MAR.search(desc) is not None
    mar = has_mar and not has_non_mar
    return mar


def same_region(a: Series, b: Series, region_overlap: float) -> bool:
    top = min(a.z1, b.z1)
    bottom = max(a.z0, b.z0)
    overlap = top - bottom
    length_a = a.z1 - a.z0
    length_b = b.z1 - b.z0
    shorter = min(length_a, length_b)
    threshold = region_overlap * shorter
    same = overlap >= threshold
    return same


def region_groups(series: list, region_overlap: float) -> list:
    """Connected components of same_region, ordered by lowest z."""
    series = sorted(series, key=lambda s: s.z0)
    parent = list(range(len(series)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(len(series)):
        for j in range(i):
            if same_region(series[i], series[j], region_overlap):
                root_i = root(i)
                root_j = root(j)
                parent[root_i] = root_j
    groups = defaultdict(list)
    for i, s in enumerate(series):
        groups[root(i)].append(s)
    outs = list(groups.values()) 
    return outs


def pick_by_thickness(series: list, min_mm: float) -> Series:
    """Any series thinner than min_mm: the thickest of those. Else the thinnest. Ties: more files."""
    below = [s for s in series if slice_thickness_mm(s.header) < min_mm]
    if below:
        thickest_below = max(below, key=lambda s: (slice_thickness_mm(s.header), s.nfiles))
        return thickest_below
    thinnest = min(series, key=lambda s: (slice_thickness_mm(s.header), -s.nfiles))
    return thinnest


def select_series(series: list, sel: dict, kernel_map: dict) -> list:
    """Axial series of one study -> the series to convert, ordered by region then variant (profile selection block)."""
    picks = []
    regions = region_groups(series, sel["region_overlap"])
    segments = RegionRules.group_segments(regions)
    for region, region_segments in zip(regions, segments):
        kept = []
        for s in region:
            kclass = kernel_class(s.header, kernel_map)
            kernel_ok = sel["kernels"] == "any" or kclass in sel["kernels"]
            mar_kind = "mar" if is_mar(s.header) else "plain"
            mar_ok = mar_kind in sel["mar"]
            if kernel_ok and mar_ok:
                kept.append(s)
        routine = [s for s in kept if contrast_phase(s.header) == "routine"]
        routine_or_kept = routine or kept
        pools = {"prefer_routine": routine_or_kept, "routine_only": routine, "any": kept}
        pool = pools[sel["phase"]]
        variants = defaultdict(list)
        for s in pool:
            phase = contrast_phase(s.header)
            kclass = kernel_class(s.header, kernel_map)
            mar = is_mar(s.header)
            key = (phase, kclass, mar)
            variants[key].append(s)
        for key in sorted(variants):
            pick = pick_by_thickness(variants[key], sel["min_mm"])
            pick.region = region_segments
            picks.append(pick)
    return picks
