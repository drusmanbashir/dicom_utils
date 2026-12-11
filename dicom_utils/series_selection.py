"""Which axial CT series of a study are converted, under a profile's selection block (dicom_utils.profiles).

Per study: one series per (body region, contrast phase, kernel class, metal-artifact reduction),
the thickness variant chosen by pick_by_thickness. Rules and their reasons: series_selection.md (repo root).
"""

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

from dicom_utils.helpers import contrast_phase

MAR = re.compile(r"\b(?:o-?mar|imar|mar)\b", re.I)
NON_MAR = re.compile(r"\bnon[\s-]?(?:o-?|i)?mar\b", re.I)


@dataclass
class Series:
    """One DICOM series folder: first-file header, z extent over all its images, image count."""

    folder: Path
    header: Dataset
    z0: float
    z1: float
    nfiles: int


def _desc(header) -> str:
    return str(getattr(header, "SeriesDescription", ""))


def is_axial(header) -> bool:
    """False if SeriesDescription names cor/sag or the IOP slice normal has |z| <= 0.8.

    Missing or degenerate ImageOrientationPatient counts as axial.
    """
    desc = _desc(header).lower()
    if re.search(r"\bcor\b", desc) or re.search(r"\bsag\b", desc):
        return False
    iop = getattr(header, "ImageOrientationPatient", None)
    if iop is None or len(iop) < 6:
        return True
    normal = np.cross(np.array(iop[:3], float), np.array(iop[3:6], float))
    nnorm = float(np.linalg.norm(normal))
    if nnorm == 0:
        return True
    return abs(normal[2]) / nnorm > 0.8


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
    code = str(kernel[0] if isinstance(kernel, MultiValue) else kernel).strip()  # 'I70f\\3' reads as 2 values
    vendor = (str(header.get("Manufacturer", "")).split() or [""])[0]
    return kernel_map.get(vendor, {}).get(code) or f"unknown:{vendor}:{code}"


def is_mar(header) -> bool:
    """Metal-artifact-reduced reconstruction (O-MAR, iMAR); 'Non O-MAR' is not."""
    desc = _desc(header)
    return bool(MAR.search(desc)) and not NON_MAR.search(desc)


def same_region(a: Series, b: Series, region_overlap: float) -> bool:
    overlap = min(a.z1, b.z1) - max(a.z0, b.z0)
    shorter = min(a.z1 - a.z0, b.z1 - b.z0)
    return overlap >= region_overlap * shorter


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
                parent[root(i)] = root(j)
    groups = defaultdict(list)
    for i, s in enumerate(series):
        groups[root(i)].append(s)
    outs = list(groups.values()) 
    return outs


def pick_by_thickness(series: list, min_mm: float) -> Series:
    """Any series thinner than min_mm: the thickest of those. Else the thinnest. Ties: more files."""
    below = [s for s in series if slice_thickness_mm(s.header) < min_mm]
    if below:
        return max(below, key=lambda s: (slice_thickness_mm(s.header), s.nfiles))
    return min(series, key=lambda s: (slice_thickness_mm(s.header), -s.nfiles))


def select_series(series: list, sel: dict, kernel_map: dict) -> list:
    """Axial series of one study -> the series to convert, ordered by region then variant (profile selection block)."""
    picks = []
    for region in region_groups(series, sel["region_overlap"]):
        kept = [s for s in region
                if (sel["kernels"] == "any" or kernel_class(s.header, kernel_map) in sel["kernels"])
                and ("mar" if is_mar(s.header) else "plain") in sel["mar"]]
        routine = [s for s in kept if contrast_phase(s.header) == "routine"]
        pool = {"prefer_routine": routine or kept, "routine_only": routine, "any": kept}[sel["phase"]]
        variants = defaultdict(list)
        for s in pool:
            variants[(contrast_phase(s.header), kernel_class(s.header, kernel_map), is_mar(s.header))].append(s)
        picks += [pick_by_thickness(variants[key], sel["min_mm"]) for key in sorted(variants)]
    return picks
