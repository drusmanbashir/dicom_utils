# Known issues and open rulings

| ID | Issue | Evidence | Status |
|---|---|---|---|
| D1 | `LITQToSITK` callers pass arguments no constructor accepts. | `dicom_utils/litq.py:20` passes `rename_sitk=True, start_ind=10`; `DCMDatasetToSITK.__init__` has neither. | Open: delete the class and `litq.py`, or fix. |
| D2 | MAR as a selection split and profile key (`selection.mar`). | `dicom_utils/series_selection.py` `select_series`; `files/profiles/default.yaml` keeps both. | Open ruling: keep or drop. |
| D3 | `per_study: one` (one series per study) is not implemented. | No profile key exists; the tie-break between variants (e.g. body over lung, then thinnest) is unruled. | Open ruling. |
| D4 | Series anatomy (StudyDescription range + z placement) is not implemented. | `helpers.study_segments` covers only the 5 DAR043 StudyDescription values. Segment lengths for placement are unmeasured; the SDE inventory (`/home/ub/code/agent/agent/sde/run/sde_dicom_inventory.py`) lacks ImageOrientationPatient, z_top/z_bottom, z step, AcquisitionTime and StudyInstanceUID columns. | Open: add the columns, measure lengths on single-segment studies, then build. |
| D5 | `contrast_phase` patterns are unvalidated; "PRE" is not matched as unenhanced. | HCC_011 "PRE LIVER" is classed routine (`/s/agent_rw/tmp/series_selection_demo/hcc011_liver`). Validation needs AcquisitionTime order (D4). | Open. |
| D6 | Kernel classes finer than lung/body/localiser. | `files/profiles/kernels.yaml` v1 holds only what `files/dar043_series_descriptions.csv` proves. | Open ruling (smooth/standard/bone/vascular/head) or a vendor source. |
| D7 | `files/dar043_series_descriptions.csv` is built from an OCR copy (1,094 of 1,278 series). | Source `/home/ub/Downloads/dicom_series_inventory_ocr_2026-12-11.csv`. | Open: rebuild from the SDE inventory. |
