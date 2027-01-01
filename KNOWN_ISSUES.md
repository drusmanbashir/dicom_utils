# Known issues and open rulings

| ID | Issue | Evidence | Status |
|---|---|---|---|
| D1 | `LITQToSITK` callers pass arguments no constructor accepts. | `dicom_utils/litq.py:20` passes `rename_sitk=True, start_ind=10`; `DCMDatasetToSITK.__init__` has neither. | Open: delete the class and `litq.py`, or fix. |
| D2 | MAR as a selection split and profile key (`selection.mar`). | — | Closed: dropped; MAR plays no part in selection. |
| D3 | One series per study / region. | `series_selection.apply_rules`: one per study (empty `regions`) or per z-group region, lowest SeriesNumber after kernel and phase filters; clashing output names fail the case. | Closed (provisional tie-break: lowest SeriesNumber, no thickness or kernel preference). |
| D4 | A word-named lowest z-group keeps its word token: Flash "Abdomen 0.75 I30f" in a CAP study reads `abdomen`, not `abdomenpelvis`, so a pelvis-only profile misses it. | `dicom_utils/regions.py` `group_segments`; series_selection.md rule 3. | Accepted for now (pelvis-only rarely used). |
| D5 | `Series.phase` patterns are unvalidated; "PRE" is not matched as unenhanced. | HCC_011 "PRE LIVER" is classed routine (`/s/agent_rw/tmp/series_selection_demo/hcc011_liver`). Validation needs AcquisitionTime order (D4). | Open. |
| D6 | Kernel classes finer than lung/body/localiser. | `files/profiles/kernels.yaml` v1 holds only what `files/dar043_series_descriptions.csv` proves. | Open ruling (smooth/standard/bone/vascular/head) or a vendor source. |
| D7 | `files/dar043_series_descriptions.csv` is built from an OCR copy (1,094 of 1,278 series). | Source `/home/ub/Downloads/dicom_series_inventory_ocr_2026-12-11.csv`. | Open: rebuild from the SDE inventory. |
| D8 | The pick ignores slice thickness: DAR043 000218 (delivery 000021) converted series 3 "Abdo_Pelvis 5.0" (5 mm, 97 slices) although series 4 "Abdo_Pelvis 1.5" (1.5 mm, 401 slices) is the same scan and region. | Commit c3e42a1 (profile-driven rewrite) removed `pick_by_thickness` and `selection.min_mm` (rule of 06b2d5c: thickest below 0.8 mm, else thinnest; ties more files) and made the pick the lowest SeriesNumber; D3 recorded that as a provisional tie-break. HPC `series_table.csv` marks series 4 and 5 "same region; lower series number taken". | Open: restore the thickness rule inside each region group; reconvert the affected DAR043 series. |
