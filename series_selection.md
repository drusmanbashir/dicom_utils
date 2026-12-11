# Series selection (DICOM → NIfTI)

Which CT series of a study become NIfTI files. The code is `dicom_utils/series_selection.py` (the rules) and `dicom_utils/series.py` (reading one series folder, the candidates check `Series.is_candidate`, conversion), called by `DCMCaseToSITK.process`. Every threshold and option below comes from a profile, `dicom_utils/files/profiles/<name>.yaml` (`default` when none is given), loaded and validated by `dicom_utils/profiles.py`; an unknown or missing key fails at load.

## Rule
Per study date, convert one series for each distinct (body region, contrast phase, kernel class, metal-artifact reduction). Profile keys are in brackets.

1. **Candidates:** the series folder holds one SeriesInstanceUID, the modality is in [`candidates.modalities`], the ImageType has none of [`candidates.exclude_image_type`], the folder has at least [`candidates.min_files`] files, and its images carry ImagePositionPatient (series without z, e.g. injector images, are not volumes). A study is skipped when [`selection.contrast`] is `required` or `none` and contrast in StudyDescription (`helpers.contrast_given`) does not match.
2. **Axial only.** The ImageOrientationPatient slice normal has |z| > 0.8, and SeriesDescription has no `cor` or `sag` word. Coronal and sagittal reformats are never converted.
3. **Body region from z coverage.** Two series are the same region when their z ranges (min to max ImagePositionPatient z over all images) overlap by ≥ [`selection.region_overlap`] (0.8) of the shorter one. Regions are the connected groups.
   - A lung reconstruction inside a CAP is the same region as the CAP. A separate thorax scan and a separate abdomen scan are two regions, even though they overlap at the diaphragm.
   - DAR043 result: 99 cases have one region and 9 have two (e.g. Thorax + Abdomen, or two "Body" acquisitions).
   - **Region token.** Each z-group gets one token naming the segments it covers (`head`, `neck`, `chest`, `abdomen`, `pelvis`, merged in that order, e.g. `chestabdomenpelvis`).
     1. SeriesDescription words, when a series of the group has them: `CAP` → `chestabdomenpelvis`; `CA`, `Chest/Abdo` → `chestabdomen`; `Thorax`, `Tho`, `Chest` → `chest`; `Abdo/Pelvis` → `abdomenpelvis`; `Abdomen` → `abdomen`; `Pelvis` → `pelvis`; `Head/Neck` → `headneck`; `Head`, `Brain` → `head`; `Neck` → `neck`. DAR043 has no head or neck series. "Lung" names a kernel, never a region. In DAR043 only Siemens descriptions carry these words (107 of 313 candidate series); they settle every two-region Siemens study.
     2. Otherwise from StudyDescription segments (`RegionRules.from_study`) and z order: one z-group takes all segments; with two or more, the upper (higher z) takes the first segment and the others the remaining ones (the 3 Canon CAP studies with two "Body Body 1.0 CE" series).
     - A z-group with no words and no StudyDescription segment has no region (`noregion` in names) and is kept by every profile.
     - **Kept regions** ([`regions`]): a pick is kept when its token has a segment the profile lists and every listed segment in it passes its contrast rule: `[]` any, `[true]` contrast given, `[false]` none (`helpers.contrast_given`, StudyDescription). `default` lists all three with `[]`. Code: `dicom_utils/regions.py` `RegionRules`.
     - Known gap: a word-named lowest group keeps its word token, so Flash "Abdomen 0.75 I30f" in a CAP study reads `abdomen`, not `abdomenpelvis`.
4. **Contrast phase** (`helpers.contrast_phase`, [`selection.phase`]: `prefer_routine` as below, `routine_only`, or `any`). In each region, routine (portal-venous) series are kept. Arterial (`arterial`, `art`, `angio…`, `cta`) and unenhanced (`non contrast`, `non con`, `unenhanced`, `plain`, `pre contrast`, `nc`) series are dropped when the region has a routine series. A region with no routine series keeps its arterial or unenhanced series (e.g. an unenhanced-only CT chest).
5. **Kernel class** from the ConvolutionKernel code through `files/profiles/kernels.yaml` (per vendor; DAR043 classes `lung`, `body`, `localiser`, with the evidence in the file). A code the map lacks becomes its own class `unknown:<vendor>:<code>`, is kept as a separate variant and is logged as a warning. [`selection.kernels`] is `any` or a list of classes to keep.
6. **Metal-artifact reduction.** [`selection.mar`] lists what is kept: `plain`, `mar` (O-MAR/iMAR), or both; "Non O-MAR" counts as plain.
7. **Thickness, within one (region, phase, kernel, MAR) group.** One series: if any is thinner than [`selection.min_mm`] (0.8 mm), the thickest of those; otherwise the thinnest. Ties go to the series with more files.

## Output names
[`output.filename`] + [`output.ext`]: a template over `case_id`, `project`, `region` (the region token) and DICOM keywords, cleaned by `dcm_tags.translate_tag`; `default` is `{case_id}_{StudyDate}_{SeriesDescription}` + `.nii.gz`, e.g. `test_000009_20250103_cap15mm.nii.gz`. When two selected series would get the same name, each gets `_s<SeriesNumber>`, e.g. `..._bodybody10_s4.nii.gz` and `..._bodybody10_s7.nii.gz`.

`cases_summary.csv` gets one row per case, with `;`-joined `output`, `SeriesInstanceUID`, `SeriesDescription`, `SliceThickness` and `source_file_count` in the same order.

## DAR043 run (2026-11-21, CPU VM, 1 h 55 min)
211 files from 108 cases, 0 failed. Files per case: 1 file 16 cases, 2 files 81, 3 files 11. Images per series: soft 164–1017 (median 516, 122 series), lung 66–672 (median 312, 89 series). 26 GB. Six series raised ITK's "non uniform sampling or missing slices" warning (`run_1816.log`).

## Limits
[`selection.max_studies_per_case`] caps study dates per case, not files; a case with more fails. A case can give several files per study.
