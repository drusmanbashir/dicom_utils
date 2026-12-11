"""DICOM series folders: read once, facts from their tags (orientation, thickness, kernel class, contrast),
conversion to one image file.

Facts only: which series are converted is decided in series_selection, output names in dcm_to_sitk.
"""

import logging
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

NON_DICOM = ("SECTRA", "README", "ComponentUpdate", "Viewer", "DICOMDIR")  # viewer and media files in exports
ARTERIAL = re.compile(r"\b(?:arterial|art|angio\w*|cta)\b", re.I)
UNENHANCED = re.compile(r"\b(?:non[\s-]?contrast|non[\s-]?con|unenhanced|plain|pre[\s-]?contrast|nc)\b", re.I)
NO_CONTRAST = re.compile(r"\b(?:non[\s-]?contrast|without contrast|unenhanced)\b", re.I)
CONTRAST_TAGS = ("ContrastBolusAgent", "ContrastBolusRoute", "ContrastBolusStartTime")
PLANES = ("sagittal", "coronal", "axial")  # by the patient axis (x, y, z) the slice normal mainly runs along


@dataclass
class Series:
    """One DICOM series folder: first-file header, z extent over all its images, image count."""

    folder: Path
    header: Dataset
    z0: float
    z1: float
    nfiles: int
    t0: float = math.nan  # AcquisitionTime window over its images, seconds since midnight; nan when no image has it
    t1: float = math.nan
    region: str = "noregion"  # file-name token of the segments its z-group covers, e.g. 'chestabdomen'; set by series_selection.select

    @property
    def orientation(self) -> str:
        """'axial', 'coronal' or 'sagittal': the patient axis the slice normal (row x column of ImageOrientationPatient)
        mainly runs along."""
        row, col = np.array(self.header.ImageOrientationPatient, float).reshape(2, 3)
        normal = np.abs(np.cross(row, col))
        plane = PLANES[normal.argmax()]
        return plane

    @property
    def is_axial(self) -> bool:
        axial = self.orientation == "axial"
        return axial

    @property
    def thickness_mm(self) -> float:
        """SliceThickness in mm; 999 when the tag is missing."""
        value = self.header.get("SliceThickness", 999)
        if value is None or str(value).strip() == "":
            raise ValueError("Empty SliceThickness")
        thickness = float(value)
        if not math.isfinite(thickness) or thickness <= 0:
            raise ValueError(f"Invalid SliceThickness: {value}")
        return thickness

    def kernel_class(self, kernel_map: dict) -> str:
        """kernels.yaml class of the ConvolutionKernel code; 'unknown:<vendor>:<code>' when the map lacks it."""
        kernel = self.header.get("ConvolutionKernel", "")
        if isinstance(kernel, MultiValue):  # 'I70f\\3' reads as 2 values
            kernel = kernel[0]
        code = str(kernel).strip()
        manufacturer_words = str(self.header.get("Manufacturer", "")).split()
        vendor = manufacturer_words[0] if manufacturer_words else ""
        vendor_kernels = kernel_map.get(vendor, {})
        kclass = vendor_kernels.get(code)
        if not kclass:
            kclass = f"unknown:{vendor}:{code}"
        return kclass

    @property
    def phase(self) -> str:
        """'arterial' | 'unenhanced' | 'routine', from SeriesDescription."""
        desc = str(self.header.get("SeriesDescription", ""))
        if ARTERIAL.search(desc):
            return "arterial"
        if UNENHANCED.search(desc):
            return "unenhanced"
        return "routine"

    @property
    def contrast_in_header(self) -> bool:
        """A Contrast/Bolus tag is set (ContrastBolusAgent, ContrastBolusRoute or ContrastBolusStartTime).

        Set means contrast; unset proves nothing (sites leave them empty on contrast series)."""
        values = [str(self.header.get(k, "")).strip() for k in CONTRAST_TAGS]
        tagged = any(values)
        return tagged

    @property
    def contrast(self) -> bool:
        """Contrast given: a Contrast/Bolus tag set, else contrast named (not negated) in StudyDescription."""
        if self.contrast_in_header:
            return True
        desc = str(self.header.get("StudyDescription", ""))
        named = "contrast" in desc.lower() and not NO_CONTRAST.search(desc)
        return named

    def to_sitk(self, output_name: Path, overwrite=False) -> int:
        """Write the series to output_name (kept if it exists and not overwrite); number of DICOM files read."""
        reader = sitk.ImageSeriesReader()
        uid = str(self.header.SeriesInstanceUID)
        nms = reader.GetGDCMSeriesFileNames(str(self.folder), uid)
        if not nms:
            raise ValueError(f"No DICOM files for SeriesInstanceUID {uid} in {self.folder}")
        if overwrite or not output_name.exists():
            reader.SetFileNames(nms)
            img = reader.Execute()
            write_sitk(img, output_name)
        else:
            logging.info(" File {} exists. Skipping..".format(output_name))
        return len(nms)


def read_case_series(case_folder: Path, min_files: int) -> list:
    """read_series for every folder below case_folder holding at least min_files entries, NON_DICOM paths skipped."""
    files = [p for p in case_folder.rglob("*") if p.is_file()]
    folders = {p.parent for p in files} - {case_folder}
    series = []
    for folder in sorted(folders):
        rel = str(folder.relative_to(case_folder))
        nfiles = len(os.listdir(folder))
        if any(x in rel for x in NON_DICOM):
            continue
        if nfiles < min_files:
            logging.info("Folder %s has %d files (< candidates.min_files): skipped", folder, nfiles)
            continue
        series.append(read_series(folder))
    return series


def acquisition_seconds(value) -> float:
    """DICOM TM 'HHMMSS.ffffff' -> seconds since midnight."""
    text = str(value).strip()
    seconds = int(text[0:2]) * 3600 + int(text[2:4]) * 60 + float(text[4:])
    return seconds


def read_series(dcm_fldr: Path) -> Series:
    """First file's header plus every file's z position and AcquisitionTime, after verifying the folder holds one series.

    Files without ImagePositionPatient (SR, PR, REG) leave z0 = z1 = nan; without AcquisitionTime, t0 = t1 = nan.
    """
    files = sorted(p for p in dcm_fldr.iterdir() if p.is_file() and not any(x in p.name for x in NON_DICOM))
    if not files:
        raise ValueError(f"No DICOM files in {dcm_fldr}")
    header = dcmread(files[0], stop_before_pixels=True)
    uid = str(header.SeriesInstanceUID)
    zs = []
    ts = []
    tags = ["SeriesInstanceUID", "ImagePositionPatient", "AcquisitionTime"]
    for path in files:
        other = header if path == files[0] else dcmread(path, stop_before_pixels=True, specific_tags=tags)
        if str(other.SeriesInstanceUID) != uid:
            raise ValueError(f"Multiple SeriesInstanceUID values in {dcm_fldr}")
        if "ImagePositionPatient" in other:
            zs.append(float(other.ImagePositionPatient[2]))
        if str(other.get("AcquisitionTime", "")).strip():
            ts.append(acquisition_seconds(other.AcquisitionTime))
    z0, z1 = (min(zs), max(zs)) if zs else (math.nan, math.nan)
    t0, t1 = (min(ts), max(ts)) if ts else (math.nan, math.nan)
    series = Series(dcm_fldr, header, z0, z1, len(files), t0, t1)
    return series


def write_sitk(dcm_img, output_name) -> None:
    """Write an image; .nii/.nii.gz go through a temporary file so a failed write keeps any existing file."""
    print("Saving dicom series as {}".format(output_name))
    output_name = Path(output_name)
    writer = sitk.ImageFileWriter()
    if not output_name.name.endswith((".nii", ".nii.gz")):
        writer.SetFileName(str(output_name))
        writer.Execute(dcm_img)
        return
    with tempfile.TemporaryDirectory(dir=output_name.parent) as temporary_dir:
        temp_name = Path(temporary_dir) / output_name.name
        writer.SetFileName(str(temp_name))
        writer.Execute(dcm_img)
        temp_name.replace(output_name)
