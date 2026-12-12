# %%
"""Convert DICOM case folders into SimpleITK images under a profile (dicom_utils.profiles).
DCMDatasetToSITK tracks cases in a cases_summary.csv; DCMCaseToSITK converts one case: series_selection.select
chooses the series, output_paths names them (profile output block), Series.to_sitk writes them."""
import logging
import os
import re
import string
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from dicom_utils.dcm_tags import translate_tag
from fastcore.basics import Union
from dicom_utils.helpers import delete_unwanted_files_folders
from dicom_utils.profiles import load_profile
from dicom_utils.series import read_series
from dicom_utils.series_selection import select
from pydicom import dcmread

from utilz.helpers import multiprocess_multiarg
from utilz.stringz import int_to_str


def int_from_string(s) -> int:
    """First run of digits in s as an int, e.g. 'litq_00012' -> 12."""
    a = re.search(r"\d+", s)
    b = int(a.group())
    return b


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
        self.input_folder = Path(input_folder)
        self.output_folder = Path(output_folder) if output_folder else self.input_folder / "sitk/images"
        self.cases_summary_fn = self.output_folder.parent / "cases_summary.csv"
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

    def process_all_cases(self, debug=False, overwrite=False, num_processes=4) -> None:
        """One worker process per case; each holds a whole CT in memory (16 ran out of 31 GB RAM, 4 fit)."""
        args = [
            [row.case_folder, row.sitk_id, overwrite]
            for i, row in self.cases_summary.iterrows()
        ]
        results = multiprocess_multiarg(self.process_single_case, args, num_processes, True, debug, io=True)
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
                    "output": "", "output_path": "", "SeriesInstanceUID": "", "SeriesDescription": "", "SliceThickness": "",
                    "source_file_count": ""}


class DCMCaseToSITK:
    def __init__(
        self,
        dataset_name,
        case_folder,
        output_folder,
        case_id=None,
        profile="default",
    ):
        """Convert the series of one case folder that the profile selects; profile is a name, .yaml path or dict.

        case_id is '<dataset_name>_<case>' with no '_' in <case>; default: <case> is the folder name without '_'."""
        case_folder = Path(case_folder)
        output_folder = Path(output_folder)
        if not case_id:
            case = case_folder.name.replace("_", "")
            case_id = f"{dataset_name}_{case}"
        project, _, case = case_id.partition("_")
        if project != dataset_name or not case or "_" in case:
            raise ValueError(f"case_id {case_id!r}: expected '{dataset_name}_<case>' with no '_' in <case>")
        self.dataset_name = dataset_name
        self.case_folder = case_folder
        self.output_folder = output_folder
        self.case_id = case_id
        self.profile = load_profile(profile)
        if not self.output_folder.exists():
            os.makedirs(self.output_folder)

    def output_paths(self, series: list) -> list:
        """Profile output block per series: filename with case_id, project, region and DICOM keywords, + ext.

        Raises when two series would share a name.
        """
        template = self.profile["output"]["filename"]
        ext = self.profile["output"]["ext"]
        fields = {field for _, field, _, _ in string.Formatter().parse(template) if field}
        keywords = fields - {"case_id", "project", "region"}
        paths = []
        for s in series:
            values = {k: translate_tag(k, getattr(s.header, k)) for k in keywords}
            stem = template.format(case_id=self.case_id, project=self.dataset_name, region=s.region, **values)
            paths.append(self.output_folder / (stem + ext))
        for path in set(paths):
            hits = [s for s, p in zip(series, paths) if p == path]
            if len(hits) > 1:
                found = [(s.region, s.header.get("SeriesDescription", ""), int(s.header.SeriesNumber)) for s in hits]
                raise ValueError(
                    f"Output {path.name} would be written by {len(hits)} series (region, SeriesDescription, SeriesNumber): "
                    f"{found}. Multiple region hits: put {{region}} in output.filename, or list fewer regions"
                )
        return paths

    def process(self, overwrite=False) -> dict:
        picks = select(self.case_folder, self.profile)
        paths = self.output_paths(picks)
        all_skipped = all(path.exists() and not overwrite for path in paths)
        self.output_names = paths
        counts = []
        for s, path in zip(picks, paths):
            print("Processing folder {}".format(s.folder))
            counts.append(s.to_sitk(path, overwrite=overwrite))
        result = {
            "status": "skipped" if all_skipped else "converted",
            "reason": "Output already exists" if all_skipped else "",
            "output": ";".join(p.name for p in paths),
            "output_path": ";".join(str(p.resolve()) for p in paths),
            "SeriesInstanceUID": ";".join(str(s.header.SeriesInstanceUID) for s in picks),
            "SeriesDescription": ";".join(s.header.get("SeriesDescription", "") for s in picks),
            "SliceThickness": ";".join(str(s.thickness_mm) for s in picks),
            "source_file_count": ";".join(str(n) for n in counts),
        }
        return result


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
#SECTION:-------------------- series_selection rewrite: case table + rules, real studies, two dates per case --------------
    # Real studies in DEMO: k3_cap (20260320), k5_cap_lcad (20260318), tcia/* (CPTAC, CC BY 4.0, one date each).
    # Two-date cases are built under MULTI as per-file symlinks to series of two different studies.
    from dicom_utils.series import read_case_series
    from dicom_utils.series_selection import apply_rules, case_table, select

    DEMO = Path("/s/agent_rw/tmp/series_selection_demo")
    MULTI = DEMO / "multidate"
    MOUT = DEMO / "out" / "multidate"
    PDEF = load_profile("default")
    P43 = load_profile("dar043")
    COLS = ["date", "zgroup", "region", "number", "description", "candidate", "orientation", "kernel", "phase",
            "contrast", "contrast_in_header", "study_contrast", "region_kept", "contrast_ok"]

    def link_case(dest, study_folders):
        """Case folder dest holding every series folder of study_folders, each as per-file symlinks."""
        for study in study_folders:
            for src in sorted(p for p in study.iterdir() if p.is_dir()):
                sub = dest / f"{study.name}_{src.name}"
                sub.mkdir(parents=True, exist_ok=True)
                for f in src.iterdir():
                    link = sub / f.name
                    if not link.exists():
                        link.symlink_to(f)
        return dest

# %%
    # One real study, dar043: the full table, then what the rules keep (expect CHEST s5 + ABD/PEL s9, not ABDOMEN s2).
    case_folder = DEMO / "tcia" / "CPTAC-UCEC_C3N-00729"
    T = case_table(read_case_series(case_folder, P43["candidates"]["min_files"]), P43)
    T[COLS]

# %%
    apply_rules(T, P43)[COLS]

# %%
    # Two dates, default profile: k3_cap + k5_cap_lcad in one case -> one pick per date.
    case_k = link_case(MULTI / "k3_k5", [DEMO / "k3_cap", DEMO / "k5_cap_lcad"])
    TK = case_table(read_case_series(case_k, PDEF["candidates"]["min_files"]), PDEF)
    TK[COLS]

# %%
    apply_rules(TK, PDEF)[COLS]  # 20260318 CAP 1.5mm s4, 20260320 CAP PV 1.50 Br40 s2

# %%
    C = DCMCaseToSITK("multi", case_k, MOUT / "images", profile="default")
    C.process(overwrite=True)["output"]  # multi_k3k5_20260318_cap15mm + multi_k3k5_20260320_cappv150br40

# %%
    # Two dates, dar043, same regions on both dates: C3N-00194 (20090814) + C3N-01510 (20100401).
    case_t = link_case(MULTI / "c00194_c01510", [DEMO / "tcia" / "CPTAC-CCRCC_C3N-00194", DEMO / "tcia" / "CPTAC-UCEC_C3N-01510"])
    TT = case_table(read_case_series(case_t, P43["candidates"]["min_files"]), P43)
    apply_rules(TT, P43)[COLS]  # chest + abdomenpelvis on each date

# %%
    C = DCMCaseToSITK("multi", case_t, MOUT / "images", profile="dar043")
    C.process(overwrite=True)["output"]  # _20090814_chest, _20090814_abdomenpelvis, _20100401_chest, _20100401_abdomenpelvis

# %%
    # Dataset wrapper over both two-date cases: one cases_summary row each, ';'-joined outputs in date order.
    D = DCMDatasetToSITK("multi", MULTI, MOUT / "dataset" / "images", starting_ind=None, profile="default")
    D.create_cases_summary()
    D.save_cases_summary()
    D.process_all_cases(debug=True, overwrite=True)
    pd.read_csv(D.cases_summary_fn, dtype=str)[["case_folder", "status", "reason", "output"]]

# %%
#SECTION:-------------------- TCIA real CAP studies, dar043: one NIfTI per region? ----------------------------------------
    # Public CPTAC CT studies (CC BY 4.0), one folder per series, from the NBIA API (getSeries / getImage).
    # StudyDescription names contrast in all five. Topograms (<10 files) fall below min_files.
    #   CPTAC-CCRCC_C3N-00194  CHEST B40f | ABD/PEL B40f | CHEST B60f (lung) | SPO cor/sag MPRs
    #   CPTAC-UCEC_C3L-01925   CHEST 5.0 B30s | ABD PELVIS 5.0 B30s | C/AP cor/sag MPRs
    #   CPTAC-UCEC_C3N-00729   ABDOMEN I40f | CHEST I40f | CHEST B70f | ABD/PEL I40f | cor/sag MPRs
    #   CPTAC-UCEC_C3N-01510   CHEST I40f | CHEST B70f | ABD/PEL I40f | cor/sag MPRs
    #   CPTAC-UCEC_C3N-03044   C/A/P (whole range) | 2.5 Chest | 3.75mm Abd/Pelv (also whole range) | MIPs, cor/sag (GE)
    from dicom_utils.regions import from_words, group_segments, region_groups
    from dicom_utils.series import read_case_series

    TCIA = Path("/s/agent_rw/tmp/series_selection_demo/tcia")
    TOUT = Path("/s/agent_rw/tmp/dar043_tcia")
    P43 = load_profile("dar043")

    def series_table(case_folder):
        return pd.DataFrame([dict(folder=s.folder.name, axial=s.is_axial, z0=s.z0, z1=s.z1, nfiles=s.nfiles,
                                  words=from_words(s.header), phase=s.phase, contrast_in_header=s.contrast_in_header, t0=s.t0, t1=s.t1)
                             for s in read_case_series(case_folder, P43["candidates"]["min_files"])])

# %%
    case_folder = TCIA / "CPTAC-CCRCC_C3N-00194"
    series_table(case_folder)
    C = DCMCaseToSITK("dar043", case_folder, TOUT / case_folder.name, profile="dar043")
    C.process(overwrite=True)["output"]  # _chest (CHEST B40f) + _abdomenpelvis (ABD/PEL B40f)

# %%
    case_folder = TCIA / "CPTAC-UCEC_C3L-01925"
    series_table(case_folder)
    C = DCMCaseToSITK("dar043", case_folder, TOUT / case_folder.name, profile="dar043")
    C.process(overwrite=True)["output"]  # _chest + _abdomenpelvis

# %%
    case_folder = TCIA / "CPTAC-UCEC_C3N-00729"
    series_table(case_folder)
    C = DCMCaseToSITK("dar043", case_folder, TOUT / case_folder.name, profile="dar043")
    C.process(overwrite=True)["output"]  # _chest + _abdomenpelvis: ABD/PEL s9 (Isovue tagged) over pre-contrast ABDOMEN s2

# %%
    case_folder = TCIA / "CPTAC-UCEC_C3N-01510"
    series_table(case_folder)
    C = DCMCaseToSITK("dar043", case_folder, TOUT / case_folder.name, profile="dar043")
    C.process(overwrite=True)["output"]  # _chest + _abdomenpelvis

# %%
    case_folder = TCIA / "CPTAC-UCEC_C3N-03044"
    series_table(case_folder)
    C = DCMCaseToSITK("dar043", case_folder, TOUT / case_folder.name, profile="dar043")
    C.process(overwrite=True)["output"]  # one file _chestabdomenpelvis (C/A/P): all axial series share one z-group

# %%
    axial = [s for s in read_case_series(case_folder, 10) if s.is_axial]
    groups = region_groups(axial, P43["selection"]["region_overlap"])
    [[s.folder.name for s in g] for g in groups]
    group_segments(groups)  # union of words over the group: C/A/P, Chest, Abd/Pelv

# %%
    from_words({"SeriesDescription": "ABD/PEL  3.0  B40f"})  # ('abdomen', 'pelvis')
    from_words({"SeriesDescription": "C/A/P"})  # ('chest', 'abdomen', 'pelvis')
    from_words({"SeriesDescription": "Large_Thorax  1.0  I70f  3"})  # ('chest',): "_" read as a space

# %%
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
        profile="dar043",
    )
# %%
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
    from dicom_utils.series import read_case_series
    from dicom_utils.series_selection import apply_rules, case_table, select
    prof = load_profile("default")
    case_series = read_case_series(case_folder, prof["candidates"]["min_files"])
    [s.folder.name for s in case_series]

# %%
    s = case_series[0]
    s.folder.name, s.z0, s.z1, s.nfiles
    s.header.SeriesDescription, s.thickness_mm, s.is_axial
    s.kernel_class(prof["kernel_map"])

# %%
    case_table([s], prof).candidate  # False: dropped before selection

# %%
    s = case_series[2]  # change the index to step to another series
    s.folder.name, s.z0, s.z1, s.nfiles
    s.header.SeriesDescription, s.thickness_mm, s.is_axial
    s.kernel_class(prof["kernel_map"])

# %%
#SECTION:-------------------- setup --------------------------------------------------------------------------------------

    from dataclasses import replace

    from dicom_utils.regions import region_groups, same_region

    PROF = load_profile("default")
    SEL, KM = PROF["selection"], PROF["kernel_map"]

    import pandas as pd

    ROOT = Path("/s/agent_rw/tmp/series_selection_demo")  # symlinks to real series, one subfolder per study

    def table(series):
        return pd.DataFrame([dict(name=s.folder.name, desc=s.header.get("SeriesDescription", ""), z0=s.z0, z1=s.z1,
                                  length=s.z1 - s.z0, nfiles=s.nfiles, axial=s.is_axial, kernel=s.kernel_class(KM),
                                  phase=s.phase, number=s.header.SeriesNumber, mm=s.thickness_mm)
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
    k3["cor_Br60_1.0mm"].is_axial

# %%
    h = k3["ax_Br40_1.5mm"].header
    normal = np.cross(np.array(h.ImageOrientationPatient[:3], float), np.array(h.ImageOrientationPatient[3:6], float))
    abs(normal[2]) / np.linalg.norm(normal)
    k3["ax_Br40_1.5mm"].is_axial

# %%
    h = k3["medrad_injection"].header  # no ImageOrientationPatient -> counted as axial
    "ImageOrientationPatient" in h, k3["medrad_injection"].is_axial, k3["medrad_injection"].z0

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
    [(s.header.SeriesDescription, s.z0, s.z1) for s in series]
    parent = list(range(len(series)))  # each series starts as its own group

# %%
    same_region(series[1], series[0], SEL["region_overlap"])  # lung recon vs abdomen
    same_region(series[2], series[0], SEL["region_overlap"])  # chest vs abdomen
    same_region(series[2], series[1], SEL["region_overlap"])  # chest vs lung recon -> merge: parent[2] = 1
    parent[2] = 1
    parent  # groups: {0}, {1, 2}

# %%
    groups = region_groups([chest, abdo, b], SEL["region_overlap"])
    [[(s.header.SeriesDescription, s.z0, s.z1) for s in g] for g in groups]

# %%
#SECTION:-------------------- select_study: one pick per study (or per region), lowest SeriesNumber ------------------------
    k3_table = case_table(list(k3.values()), PROF)
    [s.folder.name for s in k3_table[k3_table.candidate & (k3_table.orientation == "axial")].series]
    [s.folder.name for s in apply_rules(k3_table, PROF).series]

# %%
    [s.folder.name for s in apply_rules(case_table(list(k5.values()), PROF), PROF).series]  # lung + soft kernels: lowest SeriesNumber (CAP s4)

# %%
    P43 = load_profile("dar043")
    [s.folder.name for s in apply_rules(case_table([chest, abdo, b], P43), P43).series]  # regions listed -> one pick per kept region

# %%
#SECTION:-------------------- hcc011: phases ------------------------------------------------------------------------------
    hcc = {f.name: read_series(f) for f in sorted((ROOT / "hcc011_liver").iterdir())}
    table(hcc.values())

# %%
    [s.folder.name for s in apply_rules(case_table(list(hcc.values()), PROF), PROF).series]  # PRE LIVER s2: 'PRE' reads routine (D5)

# %%
#SECTION:-------------------- whole path as DCMCaseToSITK.process runs it ---------------------------------------------------
    [s.folder.name for s in select(ROOT / "k3_cap", PROF)]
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
