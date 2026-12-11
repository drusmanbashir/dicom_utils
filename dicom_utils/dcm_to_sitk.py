# %%
"""Convert DICOM case folders into SimpleITK images, one file per selected axial series per study.
DCMDatasetToSITK tracks cases in a cases_summary.csv; DCMCaseToSITK converts a single case (folders, study dates,
selection, output names). Reading, checking and converting one series: dicom_utils.series."""
import logging
import os
import re
import string
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from dicom_utils.dcm_tags import translate_tag
from fastcore.basics import Union
from dicom_utils.helpers import delete_unwanted_files_folders
from dicom_utils.helpers import contrast_given
from dicom_utils.profiles import load_profile
from dicom_utils.regions import RegionRules
from dicom_utils.series import NON_DICOM, read_series
from dicom_utils.series_selection import _desc, is_axial, kernel_class, select_series, slice_thickness_mm
from pydicom import dcmread

from utilz.helpers import multiprocess_multiarg
from utilz.stringz import int_to_str


def int_from_string(s) -> int:
    """First run of digits in s as an int, e.g. 'litq_00012' -> 12."""
    a = re.search(r"\d+", s)
    b = int(a.group())
    return b


def non_empty_subfolders(folder, min_files=1) -> list:
    """Folders below folder (not folder itself) that directly hold files.

    min_files: folders with fewer entries are skipped and logged.
    """
    fldrs =list(folder.rglob("*"))
    ser_f = [fldr.parent for fldr in fldrs if fldr.is_file()]
    ser_f = set(ser_f)
    ser_f = ser_f.difference([folder])
    final = []
    for ser in ser_f:
        nfiles = len(os.listdir(ser))
        if nfiles < min_files:
            logging.info(
                "Folder {0} has {1} files and is being skipped. Decrease min_files_per_series threshold to include".format(
                    ser, nfiles
                )
            )
        else:
            final.append(ser)
    return final


def select_series_by_study(series: list, prof: dict, study_date=None, case_folder=None) -> list:
    """Per StudyDate (or only study_date), the axial series chosen by series_selection.select_series under prof."""
    sel = prof["selection"]
    by_date = defaultdict(list)
    for s in series:
        date = str(getattr(s.header, "StudyDate", ""))
        by_date[date].append(s)
    dates = sorted(by_date)
    if study_date:
        dates = [study_date] if study_date in by_date else []
    selected = []
    rules = RegionRules(prof["regions"])
    wants_contrast = sel["contrast"] == "required"
    for sd in dates:
        has_contrast = contrast_given(by_date[sd][0].header)
        if sel["contrast"] != "any" and has_contrast != wants_contrast:
            logging.info("Case %s study_date %s skipped: profile contrast=%s", case_folder, sd, sel["contrast"])
            continue
        axial = [s for s in by_date[sd] if is_axial(s.header)]
        if not axial:
            candidates = [(_desc(s.header), slice_thickness_mm(s.header)) for s in by_date[sd]]
            logging.error("No axial series case_folder=%s study_date=%s candidates=%s", case_folder, sd, candidates)
            raise ValueError(f"No axial CT series for case_folder {case_folder} study_date {sd}")
        kernels = {kernel_class(s.header, prof["kernel_map"]) for s in axial}
        unknown = sorted(k for k in kernels if k.startswith("unknown:"))
        if unknown:
            logging.warning("Case %s study_date %s: kernels not in kernels.yaml: %s", case_folder, sd, unknown)
        picks = select_series(axial, sel, prof["kernel_map"])
        kept = [s for s in picks if rules.keeps(s)]
        selected += kept
    return selected


class DCMDatasetToSITK:
    """
    wrapper class processes all dicom cases inside a folder into sitk files. Maintains records in a csv file. If cases already present, it skips (unless overwrite)
    folder: Contains subfolders, each of which is a unique case

    """

    def __init__(
        self,
        dataset_name,
        input_folder,
        output_folder=None,
        starting_ind: Union[None, int] = 0,
        profile="default",
    ):
        """
        if starting_ind=None, no names are generated. Instead folder names are used as unique ids
        """
        self.dataset_name = dataset_name
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.starting_ind = starting_ind
        self.profile = load_profile(profile)
        self.rename_sitk = True if isinstance(starting_ind, int) else False
        self.cases = [case for case in self.input_folder.glob("*") if case.is_dir()]
        self.colnames = ["case_folder", "sitk_id"]
        self.logfile = self.output_folder.parent / "log.txt"
        if not self.output_folder.exists():
            os.makedirs(self.output_folder)
        legacy_summary = self.input_folder.parent / "cases_summary.csv"
        summary_to_load = self.cases_summary_fn if self.cases_summary_fn.exists() else legacy_summary
        if summary_to_load.exists():
            print("A Summary exists. Loading")
            self.cases_summary = pd.read_csv(summary_to_load, dtype=str)
        else:
            print(
                "A new dataset is initialized in folder {}".format(self.output_folder)
            )
            self.cases_summary = pd.DataFrame(columns=self.colnames)
        root = logging.getLogger()
        for handler in root.handlers[:]:
            if getattr(handler, "_dicom_converter", False):
                root.removeHandler(handler)
                handler.close()
        handler = logging.FileHandler(self.logfile, mode="a", encoding="utf-8")
        handler._dicom_converter = True
        root.addHandler(handler)
        root.setLevel(logging.INFO)

    def generate_sitk_id(self, ind: int) -> str:
        id_number = int_to_str(ind, 5)
        return "_".join([self.dataset_name, id_number])

    @property
    def new_cases(self) -> Union[list, set]:
        if len(self.cases_summary) == 0:
            new_cases = self.cases
        else:
            cases_in_csv = list(self.cases_summary.case_folder)
            existing = map(Path, cases_in_csv)
            new_cases = set(self.cases).difference(set(existing))
            return new_cases
        return new_cases

    def create_cases_summary(self) -> None:
        """
        append: does not overwrite existing id's when new cases are added. Ensures data integrity
        """

        if len(self.new_cases) == 0:
            print(
                "No new cases have been added. the cases_summary on file is not changed"
            )

        else:
            print(
                "Summary file {} exists. Set append to False if you want a fresh start".format(
                    self.cases_summary_fn
                )
            )
            new_cases = sorted(self.new_cases)
            if self.rename_sitk == True:
                indices = self.generate_indices(fill_gaps=True)
            else:
                # Folder names are the ids: pair each case with its own name, not a
                # position in self.cases (new_cases is a subset once a summary exists).
                indices = [fn.name for fn in new_cases]
            cases_summary = [
                [str(case), self.generate_sitk_id(ind)]
                for case, ind in zip(new_cases, indices)
            ]
            dftmp = pd.DataFrame(cases_summary, columns=self.colnames)
            self.cases_summary = pd.concat([self.cases_summary, dftmp], ignore_index=True)
        print(self.cases_summary)

    def save_cases_summary(self) -> None:
        destination = self.cases_summary_fn
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary_dir:
            temporary_csv = Path(temporary_dir) / destination.name
            self.cases_summary.to_csv(temporary_csv, index=False)
            temporary_csv.replace(destination)

    def generate_indices(self, fill_gaps=True) -> list:
        taken_ids = list(self.cases_summary.sitk_id)
        if len(taken_ids) > 0:
            bb = list(map(int_from_string, taken_ids))
            largest_ind = max(bb)
            ref = list(range(largest_ind))
            gaps = list(set(ref).difference(bb)) if fill_gaps == True else []
            num_new_inds = len(self.new_cases) - len(gaps)
            starting_ind = largest_ind + 1
            new_inds = gaps + list(range(starting_ind, starting_ind + num_new_inds))
        else:
            new_inds = list(
                range(self.starting_ind, self.starting_ind + len(self.cases))
            )
        return new_inds

    def process_all_cases(self, debug=False, overwrite=False) -> None:
        args = [
            [row.case_folder, row.sitk_id, overwrite]
            for i, row in self.cases_summary.iterrows()
        ]
        results = multiprocess_multiarg(self.process_single_case, args, 16, True, debug)
        for i, result in zip(self.cases_summary.index, results):
            if result is None:
                result = {"status": "failed", "reason": "Worker failed without returning a result"}
            logging.info("Case %s: %s; %s", self.cases_summary.loc[i, "case_folder"],
                         result["status"], result["reason"])
            for key, value in result.items():
                self.cases_summary.loc[i, key] = value
        self.save_cases_summary()
        print("Check {} for errors".format(self.logfile))

    def process_single_case(self, dcm_folder, sitk_id, overwrite=False) -> dict:
        try:
            case = DCMCaseToSITK(self.dataset_name, dcm_folder, self.output_folder, case_id=sitk_id,
                                 profile=self.profile)
            return case.process(overwrite=overwrite)
        except Exception as exc:
            logging.exception("Case %s failed", dcm_folder)
            return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}",
                    "output": "", "SeriesInstanceUID": "", "SeriesDescription": "", "SliceThickness": "",
                    "source_file_count": ""}

    @property
    def cases_summary_fn(self) -> Path:
        return self.output_folder.parent / "cases_summary.csv"

    @property
    def input_folder(self) -> Path:
        return self._input_folder

    @input_folder.setter
    def input_folder(self, value) -> None:
        self._input_folder = Path(value)

    @property
    def output_folder(self) -> Path:
        return self._output_folder

    @output_folder.setter
    def output_folder(self, value) -> None:
        if value:
            self._output_folder = Path(value)
        else:
            self._output_folder = self.input_folder/ ("sitk/images")


class DCMCaseToSITK:
    def __init__(
        self,
        dataset_name,
        case_folder,
        output_folder,
        case_id=None,
        profile="default",
        study_date: Union[None, str] = None,
    ):
        """Convert the series of one case folder that the profile selects; profile is a name, .yaml path or dict."""
        case_folder = Path(case_folder)
        output_folder = Path(output_folder)
        if not case_id:
            case_id = case_folder.name
        self.dataset_name = dataset_name
        self.case_folder = case_folder
        self.output_folder = output_folder
        self.case_id = case_id
        self.profile = load_profile(profile)
        self.study_date = study_date
        self._series = {}
        if not self.output_folder.exists():
            os.makedirs(self.output_folder)

    def sitk_name_from_series(self, series) -> Path:
        """Profile output.filename with case_id, project, region and DICOM keywords filled in."""
        template = self.profile["output"]["filename"]
        ext = self.profile["output"]["ext"]
        fields = {field for _, field, _, _ in string.Formatter().parse(template) if field}
        keywords = fields - {"case_id", "project", "region"}
        values = {k: translate_tag(series.header, k) for k in keywords}
        region = RegionRules.token(series.region)
        stem = template.format(case_id=self.case_id, project=self.dataset_name, region=region, **values)
        path = self.output_folder / (stem + ext)
        return path

    def output_paths(self, series: list) -> list:
        """sitk_name_from_series per series; names shared by several series get _s<SeriesNumber>."""
        paths = [self.sitk_name_from_series(s) for s in series]
        shared = {p for p in paths if paths.count(p) > 1}
        ext = self.profile["output"]["ext"]
        unique_paths = []
        for path, s in zip(paths, series):
            if path in shared:
                stem = path.name[: -len(ext)]
                path = path.with_name(f"{stem}_s{s.header.SeriesNumber}{ext}")
            unique_paths.append(path)
        return unique_paths

    def process(self, overwrite=False) -> dict:
        candidates = [self._series[f] for f in self.exclude_unsuitable()]
        picks = select_series_by_study(
            candidates, self.profile, study_date=self.study_date, case_folder=self.case_folder
        )
        if not picks:
            raise ValueError("No suitable axial CT series")
        dates = {str(getattr(s.header, "StudyDate", "")) for s in picks}
        n_dates = len(dates)
        max_studies = self.profile["selection"]["max_studies_per_case"]
        if n_dates > max_studies:
            raise ValueError(f"Number of study dates exceeds max_studies_per_case={max_studies}")
        logging.info("Case %s: %d series selected", self.case_folder, len(picks))
        paths = self.output_paths(picks)
        all_skipped = all(path.exists() and not overwrite for path in paths)
        counts = self.process_all_series(picks, paths, overwrite)
        result = {
            "status": "skipped" if all_skipped else "converted",
            "reason": "Output already exists" if all_skipped else "",
            "output": ";".join(p.name for p in paths),
            "SeriesInstanceUID": ";".join(str(s.header.SeriesInstanceUID) for s in picks),
            "SeriesDescription": ";".join(_desc(s.header) for s in picks),
            "SliceThickness": ";".join(str(slice_thickness_mm(s.header)) for s in picks),
            "source_file_count": ";".join(str(n) for n in counts),
        }
        return result

    def process_all_series(self, series: list, paths: list, overwrite) -> list:
        """Convert each series to its path; DICOM file count per series."""
        self.output_names = paths
        counts = []
        for s, path in zip(series, paths):
            print("Processing folder {}".format(s.folder))
            counts.append(s.to_sitk(path, overwrite=overwrite))
        return counts

    def exclude_unsuitable(self) -> list:
        """Series folders of the case that pass the profile candidates block; each is read once into self._series."""
        crit = self.profile["candidates"]
        folders = []
        for f in non_empty_subfolders(self.case_folder, min_files=crit["min_files"]):
            rel = str(f.relative_to(self.case_folder))
            if not any(x in rel for x in NON_DICOM):
                folders.append(f)
        self._series = {f: read_series(f) for f in folders}
        folders_suitable = [f for f, s in self._series.items() if s.is_candidate(crit)]
        return folders_suitable


def mp_cleanup_folders(folder) -> None:
    case_folders = [case_folder for case_folder in folder.glob("*")]
    res = multiprocess_multiarg(
        delete_unwanted_files_folders, case_folders, num_processes=6
    )


class LITQToSITK(DCMDatasetToSITK):
    def __init__(self, dataset_name, input_folder, output_folder=None, *args, **kwargs):
        super().__init__(
            dataset_name,
            input_folder,
            output_folder=output_folder,
            *args,
            **kwargs
        )


# %%

if __name__ == "__main__":
#SECTION:-------------------- DCMCaseToSITK on demo studies: step through with dap ------------------------------------------
    # synthetic_study (14 series, made from one real slice): chest/abdomen/pelvis regions, 0.6/1.0/2.0/3.0 mm, lung and
    # soft kernels, arterial / non-contrast / portal phases, O-MAR and Non O-MAR, a coronal MPR, a topogram, injector images
    # (no orientation or z). Real studies: k3_cap (ax/cor/sag + Br40/Br60), k5_cap_lcad (CAP + lung recon), hcc011_liver.
    DEMO = Path("/s/agent_rw/tmp/series_selection_demo")
    case_folder = DEMO / "synthetic_study"
    C = DCMCaseToSITK(
        "demo",
        case_folder,
        DEMO / "out" / case_folder.name,
        profile="default",
    )
    result = C.process(overwrite=True)
    result["SeriesDescription"]

# %%
    case_folder = DEMO / "k3_cap"
    C = DCMCaseToSITK("demo", case_folder, DEMO / "out" / case_folder.name, profile="default")
    C.process(overwrite=True)["SeriesDescription"]

# %%
    case_folder = DEMO / "k5_cap_lcad"
    C = DCMCaseToSITK("demo", case_folder, DEMO / "out" / case_folder.name, profile="default")
    C.process(overwrite=True)["SeriesDescription"]

# %%
    case_folder = DEMO / "hcc011_liver"
    C = DCMCaseToSITK("demo", case_folder, DEMO / "out" / case_folder.name, profile="default")
    C.process(overwrite=True)["SeriesDescription"]

# %%
#SECTION:-------------------- series parser: k3_cap, one series folder at a time -----------------------------------------
    case_folder = Path("/s/agent_rw/tmp/series_selection_demo/k3_cap")
    prof = load_profile("default")
    folders = sorted(non_empty_subfolders(case_folder, min_files=prof["candidates"]["min_files"]))
    [f.name for f in folders]

# %%
    s = read_series(folders[0])
    s.folder.name, s.z0, s.z1, s.nfiles
    _desc(s.header), slice_thickness_mm(s.header), is_axial(s.header)
    kernel_class(s.header, prof["kernel_map"])

# %%
    s.is_candidate(prof["candidates"])  # False: dropped before selection

# %%
    s = read_series(folders[2])  # change the index to step to another series
    s.folder.name, s.z0, s.z1, s.nfiles
    _desc(s.header), slice_thickness_mm(s.header), is_axial(s.header)
    kernel_class(s.header, prof["kernel_map"])

# %%
#SECTION:-------------------- setup --------------------------------------------------------------------------------------

    from dataclasses import replace

    from dicom_utils.helpers import contrast_phase
    from dicom_utils.series_selection import is_mar, kernel_class, pick_by_thickness, region_groups, same_region

    PROF = load_profile("default")
    SEL, KM = PROF["selection"], PROF["kernel_map"]

    import pandas as pd

    ROOT = Path("/s/agent_rw/tmp/series_selection_demo")  # symlinks to real series, one subfolder per study

    def table(series):
        return pd.DataFrame([dict(name=s.folder.name, desc=_desc(s.header), z0=s.z0, z1=s.z1, length=s.z1 - s.z0,
                                  nfiles=s.nfiles, axial=is_axial(s.header), kernel=kernel_class(s.header, KM),
                                  phase=contrast_phase(s.header), mar=is_mar(s.header), mm=slice_thickness_mm(s.header))
                             for s in series])

# %%
#SECTION:-------------------- k3: one CAP study, ax/cor/sag reconstructions + injector images ---------------------------
    k3 = {f.name: read_series(f) for f in sorted((ROOT / "k3_cap").iterdir())}
    table(k3.values())

# %%
#SECTION:-------------------- is_axial: slice normal from ImageOrientationPatient ---------------------------------------
    h = k3["cor_Br60_1.0mm"].header
    iop = np.array(h.ImageOrientationPatient, float)
    row, col = iop[:3], iop[3:6]  # direction cosines of image rows and columns
    normal = np.cross(row, col)  # slice normal; axial slices have it along z
    abs(normal[2]) / np.linalg.norm(normal)  # > 0.8 means axial
    is_axial(h)

# %%
    h = k3["ax_Br40_1.5mm"].header
    normal = np.cross(np.array(h.ImageOrientationPatient[:3], float), np.array(h.ImageOrientationPatient[3:6], float))
    abs(normal[2]) / np.linalg.norm(normal)
    is_axial(h)

# %%
    h = k3["medrad_injection"].header  # no ImageOrientationPatient -> counted as axial
    "ImageOrientationPatient" in h, is_axial(h), k3["medrad_injection"].z0

# %%
#SECTION:-------------------- same_region: overlap of z ranges / length of the shorter -----------------------------------
    k5 = {f.name: read_series(f) for f in sorted((ROOT / "k5_cap_lcad").iterdir())}
    table(k5.values())

# %%
    a = k5["cap_I26f_1.5mm"]  # chest-abdomen-pelvis
    b = k5["lcad_I70f_1.0mm"]  # lung reconstruction, chest only
    overlap = min(a.z1, b.z1) - max(a.z0, b.z0)  # mm of z shared by both
    shorter = min(a.z1 - a.z0, b.z1 - b.z0)  # length of the shorter series
    overlap, shorter, overlap / shorter  # chest lies inside CAP -> 1.0
    same_region(a, b, SEL["region_overlap"])  # True: overlap >= region_overlap * shorter

# %%
    # Made-up split of the CAP range (z rises towards the head): a chest-only and an abdomen-only series.
    chest = replace(a, z0=a.z1 - 300)  # top 300 mm
    abdo = replace(a, z1=a.z0 + 300)  # bottom 300 mm
    overlap = min(chest.z1, abdo.z1) - max(chest.z0, abdo.z0)  # negative: a gap, they do not touch
    shorter = min(chest.z1 - chest.z0, abdo.z1 - abdo.z0)
    overlap, shorter
    same_region(chest, abdo, SEL["region_overlap"])  # False

# %%
    abdo2 = replace(a, z1=a.z1 - 200)  # shares 100 mm of chest's 300 mm: 0.33 < 0.8
    same_region(chest, abdo2, SEL["region_overlap"])
    abdo3 = replace(a, z1=a.z1 - 50)  # shares 250 mm of 300: 0.83 >= 0.8
    same_region(chest, abdo3, SEL["region_overlap"])

# %%
#SECTION:-------------------- region_groups: connected components of same_region -----------------------------------------
    series = [chest, abdo, b]  # chest-only, abdomen-only, lung recon (chest)
    series = sorted(series, key=lambda s: s.z0)  # lowest first: abdo, b, chest
    [(_desc(s.header), s.z0, s.z1) for s in series]
    parent = list(range(len(series)))  # each series starts as its own group

# %%
    same_region(series[1], series[0], SEL["region_overlap"])  # lung recon vs abdomen
    same_region(series[2], series[0], SEL["region_overlap"])  # chest vs abdomen
    same_region(series[2], series[1], SEL["region_overlap"])  # chest vs lung recon -> merge: parent[2] = 1
    parent[2] = 1
    parent  # groups: {0}, {1, 2}

# %%
    groups = region_groups([chest, abdo, b], SEL["region_overlap"])
    [[(_desc(s.header), s.z0, s.z1) for s in g] for g in groups]

# %%
#SECTION:-------------------- select_series: one pick per (region, phase, kernel class, MAR) -------------------------------
    axial = [s for s in k3.values() if is_axial(s.header)]
    [s.folder.name for s in axial]
    [s.folder.name for s in select_series(axial, SEL, KM)]

# %%
    [s.folder.name for s in select_series(list(k5.values()), SEL, KM)]  # lung + soft kernels: both kept

# %%
    [s.folder.name for s in select_series([chest, abdo, b], SEL, KM)]  # two regions -> picks per region

# %%
#SECTION:-------------------- hcc011: phases and pick_by_thickness ---------------------------------------------------------
    hcc = {f.name: read_series(f) for f in sorted((ROOT / "hcc011_liver").iterdir())}
    table(hcc.values())

# %%
    [s.folder.name for s in select_series(list(hcc.values()), SEL, KM)]
    pick_by_thickness(list(hcc.values()), SEL["min_mm"]).folder.name  # thinnest when none is below min_mm; ties -> more files

# %%
#SECTION:-------------------- whole path as DCMCaseToSITK.process runs it ---------------------------------------------------
    [s.folder.name for s in select_series_by_study(list(k3.values()), PROF)]
# %%
#SECTION:-------------------- TCIA-CRLM--------------------------------------------------------------------------------------
    D = DCMDatasetToSITK(
        dataset_name="tciacrlm",
        input_folder="/home/ub/Downloads/dd/CRLM-CT-1009_CT_1",
        starting_ind=None,
    )
# %%
    D.create_cases_summary()
    D.save_cases_summary()
    D.process_all_cases(debug=False, overwrite=True)
# %%
    # D = LITQToSITK(dataset_name='litq', input_folder='/s/datasets_bkp/litq/dicom')
    D = DCMDatasetToSITK(
        dataset_name="react",
        input_folder="/s/insync/react/",
        starting_ind=None,
    )
# %%
    fn = "/s/datasets_bkp/manifest-1680277513580/CT Lymph Nodes/ABD_LYMPH_001/09-14-2014-ABDLYMPH001-abdominallymphnodes-30274/300.000000-Lymph node segmentations-27473/1-1.dcm"
    fn = Path(fn)
    pr = fn.parent
    a = dcm_segmentation(fn

    )
    fnseg = pr/("seg.nii.gz")
    sitk.WriteImage(a,fnseg)

# %%
    case_folder = Path("/media/ub/datasets/litq_short/dicom")
    D = LITQToSITK(
        "litq",
        case_folder,
        tags=["StudyDate", "StudyDescription"],
        rename_sitk=True,
        start_ind=10,
    )

# %%

    mask_pt = ToTensorT()(mask)
    img_pt = ToTensorT()(img)
    # res = mp_cleanup_folders(D.cases_summary_fn)
    ImageMaskViewer([img_pt, mask_pt])
# %%
    debug = False
    results = mp_dataset(
        LITQToSITK,
        "litq",
        case_folder,
        tags=["StudyDate", "SliceThickness"],
        debug=debug,
    )

    summ = pd.read_csv("/s/datasets_bkp/litq/cases_summary.csv")

    parent = Path("/s/datasets_bkp/litq/dicom/")
    cases = list(parent.glob("*"))
# %%
    summ = pd.read_csv(D.cases_summary_fn)
    print(
        "Summary file {} exists. Set append to False if you want a fresh start".format(
            se
        )
    )

    existing = map(Path, list(summ.case_folder))
    new_cases = set(D.cases).difference(set(existing))
    taken_ids = list(summ.sitk_id)
    bb = list(map(int_from_string, taken_ids))
    largest_ind = max(bb)
    ref = list(range(largest_ind))
    gaps = list(set(ref).difference(bb))
    num_new_inds = len(new_cases) - len(gaps)
    starting_ind = largest_ind + 1
    new_inds = gaps + list(range(starting_ind, starting_ind + num_new_inds))
    cases_summary = [
        [case, D.generate_sitk_id(ind)] for case, ind in zip(new_cases, new_inds)
    ]

# %%
    logging.warning("This will get logged to a file")
# %%
    fn1 = "/media/ub/datasets_bkp2/normal/31no/DICOM/000047FB/AA8BFCEB/AA3D8AC2/000068E5/EE0A6B0B"
    fn2 = "/media/ub/datasets_bkp2/normal/31/DICOM/000040F5/AA399166/AA69ACA1/0000D667/EE0A437B"
    #     f = folders[0]
    h1 = dcmread(fn1)
    h2 = dcmread(fn2)

#
# %%
#         min_files=50
#         folder =Path("/s/datasets_bkp/litq/dicom/10/DICOM/")
#         folder = Path("/s/datasets_bkp/litqsmall/dicom/29")
#
# %%
#         fldrs = list(folder.rglob("*"))
#         ser_f =[fldr.parent for fldr in fldrs if fldr.is_file() ]
#         ser_f = set(ser_f)
#         ser_f = ser_f.difference([folder])
# %%
# #         folders =[]
# #         excluded_folders=[]
# #         aa =
# #         for x in ser.rglob("*"):
# #             if (x.is_file() and x.parent not in il.chain(folders,excluded_folders)):
# #                     candidate_fldr = x.parent
#                     nfiles = len(list(candidate_fldr.glob("*")))
#                                 folders.append(candidate_fldr)
#                     else:
#                         excluded_folders.append(candidate_fldr)
#
# %%
