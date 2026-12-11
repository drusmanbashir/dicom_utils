"""One DICOM series folder: read once, the profile candidates check, conversion to one image file.

Knows nothing of cases, study dates or output names; those are dcm_to_sitk.DCMCaseToSITK's.
"""

import logging
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import SimpleITK as sitk
from pydicom import dcmread
from pydicom.dataset import Dataset

NON_DICOM = ("SECTRA", "README", "ComponentUpdate", "Viewer", "DICOMDIR")  # viewer and media files in exports


@dataclass
class Series:
    """One DICOM series folder: first-file header, z extent over all its images, image count."""

    folder: Path
    header: Dataset
    z0: float
    z1: float
    nfiles: int
    region: tuple = ()  # segments its z-group covers, head to foot; set by series_selection.select_series

    def is_candidate(self, candidates: dict) -> bool:
        """Passes the profile candidates block (modality, ImageType) and has z positions (an image volume)."""
        modality = str(self.header.get("Modality", "")).upper()
        if modality not in {m.upper() for m in candidates["modalities"]}:
            return False
        image_type = [str(x).upper() for x in self.header.get("ImageType", [])]
        if any(val.upper() in im for val in candidates["exclude_image_type"] for im in image_type):
            return False
        return not math.isnan(self.z0)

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


def read_series(dcm_fldr: Path) -> Series:
    """First file's header plus every file's z position, after verifying the folder holds one series.

    Files without ImagePositionPatient (SR, PR, REG) leave z0 = z1 = nan.
    """
    files = sorted(p for p in dcm_fldr.iterdir() if p.is_file() and not any(x in p.name for x in NON_DICOM))
    if not files:
        raise ValueError(f"No DICOM files in {dcm_fldr}")
    header = dcmread(files[0], stop_before_pixels=True)
    uid = str(header.SeriesInstanceUID)
    zs = [float(header.ImagePositionPatient[2])] if "ImagePositionPatient" in header else []
    for path in files[1:]:
        other = dcmread(path, stop_before_pixels=True, specific_tags=["SeriesInstanceUID", "ImagePositionPatient"])
        if str(other.SeriesInstanceUID) != uid:
            raise ValueError(f"Multiple SeriesInstanceUID values in {dcm_fldr}")
        if "ImagePositionPatient" in other:
            zs.append(float(other.ImagePositionPatient[2]))
    z0, z1 = (min(zs), max(zs)) if zs else (math.nan, math.nan)
    return Series(dcm_fldr, header, z0, z1, len(files))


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
