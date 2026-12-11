# Series selection (DICOM → NIfTI)

Which CT series of a study become NIfTI files. Every threshold and option below comes from a profile, `dicom_utils/files/profiles/<name>.yaml` (`default` when none is given), loaded and validated by `dicom_utils/profiles.py`; an unknown or missing key fails at load.

Where each profile block is applied, one place each:
- [`candidates`], [`selection`], [`regions`]: `dicom_utils/series_selection.py` `select` (case folder → picks), steps `is_candidate` and `select_study`.
- [`output`]: `DCMCaseToSITK.output_paths` (`dicom_utils/dcm_to_sitk.py`).

Facts they read, no decisions: `dicom_utils/series.py` `Series` (`is_axial`, `thickness_mm`, `kernel_class`, `phase`, `contrast_given`, z extent; `read_case_series` reads a case's folders) and `dicom_utils/regions.py` (z-groups `region_groups`, segments `group_segments`, file token `token`).

## Rule
Per study date, convert one series: the lowest SeriesNumber among the axial series that pass the kernel and phase filters. When the profile lists [`regions`], the same pick is made once per body region (z-group) instead. Profile keys are in brackets.

1. **Candidates:** the series folder holds one SeriesInstanceUID, the modality is in [`candidates.modalities`], the ImageType has none of [`candidates.exclude_image_type`], the folder has at least [`candidates.min_files`] files, and its images carry ImagePositionPatient (series without z, e.g. injector images, are not volumes). A study is skipped when [`selection.contrast`] is `required` or `none` and contrast in StudyDescription (`Series.contrast_given`) does not match.
2. **Axial only.** The ImageOrientationPatient slice normal has |z| > 0.8, and SeriesDescription has no `cor` or `sag` word. Coronal and sagittal reformats are never converted.
3. **Body region from z coverage** (only when [`regions`] is non-empty; `default` has `regions: {}`). Two series are the same region when their z ranges (min to max ImagePositionPatient z over all images) overlap by ≥ [`selection.region_overlap`] (0.8) of the shorter one. Regions are the connected groups.
   - A lung reconstruction inside a CAP is the same region as the CAP. A separate thorax scan and a separate abdomen scan are two regions, even though they overlap at the diaphragm.
   - DAR043 result: 99 cases have one region and 9 have two (e.g. Thorax + Abdomen, or two "Body" acquisitions).
   - **Region token.** Each z-group gets one token naming the segments it covers (`head`, `neck`, `chest`, `abdomen`, `pelvis`, merged in that order, e.g. `chestabdomenpelvis`).
     1. SeriesDescription words (`_` read as a space), when a series of the group has them: `CAP`, `C/A/P`, `Chest/Abd/Pel` → `chestabdomenpelvis`; `CA`, `C/A`, `Chest/Abdo` → `chestabdomen`; `AP`, `A/P`, `Abdo/Pelvis`, `ABD/PEL`, `Abd Pelvis` → `abdomenpelvis`; `Thorax`, `Tho`, `Chest` → `chest`; `Abdomen` → `abdomen`; `Pelvis` → `pelvis`; `Head/Neck` → `headneck`; `Head`, `Brain` → `head`; `Neck` → `neck`. DAR043 has no head or neck series. "Lung" names a kernel, never a region. In DAR043 only Siemens descriptions carry these words (107 of 313 candidate series); they settle every two-region Siemens study.
     2. Otherwise from StudyDescription segments (`regions.from_study`) and z order: one z-group takes all segments; with two or more, the upper (higher z) takes the first segment and the others the remaining ones (the 3 Canon CAP studies with two "Body Body 1.0 CE" series).
     - A z-group with no words and no StudyDescription segment has no region (`noregion` in names) and is kept by every profile.
     - **Kept regions** ([`regions`]): a z-group is kept when its token has a segment the profile lists; its series are kept when every listed segment's contrast rule holds for the series' own contrast: `[]` any, `[true]` contrast given, `[false]` none. `dar043` lists chest, abdomen and pelvis.
     - **Series contrast:** a Contrast/Bolus tag set on the series (ContrastBolusAgent, ContrastBolusRoute or ContrastBolusStartTime; `Series.contrast_tagged`) means contrast; otherwise contrast named in StudyDescription (`Series.contrast_given`). An unset tag proves nothing: sites leave them empty on contrast series (CPTAC-CCRCC C3N-00194, CPTAC-UCEC C3N-01510 chest), and set different ones (hcc011_liver ContrastBolusRoute, k5_cap_lcad ContrastBolusStartTime). DAR043 agent values: C+ (Philips), CE (Canon), Omnipaque, Iomeron; never "none".
     - **Contrast first:** unless a listed segment's rule is `[false]`, a region (or study, without [`regions`]) with tagged and untagged series keeps only the tagged ones, before the phase rule. Real CPTAC-UCEC C3N-00729 ("CT ABDOMEN W AND W/O AND CHEST/PELVIS W IV CONTRAST"): `ABDOMEN 3.0 I40f 1` (s2, untagged, pre-contrast) lies inside `ABD/PEL 3.0 I40f 1` (s9, Isovue); s9 is picked.
     - **Separate scans:** with [`regions`], a region whose remaining pool (after contrast and phase) spans separate scans fails the case. Separate scans have non-overlapping AcquisitionTime windows over their images (`Series.t0`, `t1`); reconstructions of one scan share a window (k3_cap Br40/Br60, C3N-01510 I40f/B70f). Series without AcquisitionTime are not counted.
     - Known gap: a word-named lowest group keeps its word token, so Flash "Abdomen 0.75 I30f" in a CAP study reads `abdomen`, not `abdomenpelvis`.
4. **Kernel class** from the ConvolutionKernel code through `files/profiles/kernels.yaml` (per vendor; DAR043 classes `lung`, `body`, `localiser`, with the evidence in the file). A code the map lacks becomes its own class `unknown:<vendor>:<code>` and is logged as a warning. [`selection.kernels`] is `any` or a list of classes to keep.
5. **Contrast phase** (`Series.phase`, [`selection.phase`]: `prefer_routine` as below, `routine_only`, or `any`). In each region, routine (portal-venous) series are kept. Arterial (`arterial`, `art`, `angio…`, `cta`) and unenhanced (`non contrast`, `non con`, `unenhanced`, `plain`, `pre contrast`, `nc`) series are dropped when the region has a routine series. A region with no routine series keeps its arterial or unenhanced series (e.g. an unenhanced-only CT chest).
6. **Pick.** The lowest SeriesNumber of what remains, per study or per region. Thickness, kernel class (beyond the filter) and metal-artifact reduction play no part.
   - Real k3_cap: axial `CAP PV 1.50 Br40` (s2, body) and `CAP PV 1.00 Br60 ax` (s7, lung) → s2 only, `<case_id>_<date>_cappv150br40.nii.gz` under `default`.
   - Real hcc011_liver: the 2.5 mm phases s4/s5 (ContrastBolusRoute "Oral & IV") win over untagged `PRE LIVER` (s2, 10 mm) by contrast first; "PRE" is still not read as unenhanced (D5).

## Output names
[`output.filename`] + [`output.ext`]: a template over `case_id`, `project`, `region` (the region token; `noregion` without regions) and DICOM keywords, cleaned by `dcm_tags.translate_tag`. The region appears only where the template has `{region}`. `default` is `{case_id}_{StudyDate}_{SeriesDescription}` + `.nii.gz`, e.g. `test_000009_20250103_cap15mm.nii.gz`; `dar043` is `{case_id}_{StudyDate}_{region}`. When two picks would get the same name (e.g. several region hits and no `{region}` in the template), the case fails with the name, the clashing series and their regions.

`cases_summary.csv` gets one row per case, with `;`-joined `output`, `SeriesInstanceUID`, `SeriesDescription`, `SliceThickness` and `source_file_count` in the same order.

## DAR043 run (2026-11-21, CPU VM, 1 h 55 min; before the one-per-region rule)
211 files from 108 cases, 0 failed. Files per case: 1 file 16 cases, 2 files 81, 3 files 11. Images per series: soft 164–1017 (median 516, 122 series), lung 66–672 (median 312, 89 series). 26 GB. Six series raised ITK's "non uniform sampling or missing slices" warning (`run_1816.log`).

## Limits
[`selection.max_studies_per_case`] caps study dates per case, not files; a case with more fails. A case gives one file per study, or one per kept region when [`regions`] is non-empty.
