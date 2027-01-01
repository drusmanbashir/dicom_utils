"""Series selection per study: one series, or one per body region (z) when regions are listed; kernel class, phase, output names."""

from pathlib import Path

import pandas as pd
import pytest
from pydicom.dataset import Dataset

from dicom_utils.dcm_to_sitk import DCMDatasetToSITK
from dicom_utils.profiles import load_profile
from dicom_utils.series import Series
from test_dar043 import profile, series


CAP = {'chest': {'contrast': []}, 'abdomen': {'contrast': []}, 'pelvis': {'contrast': []}}


def convert(tmp_path, regions, filename='{case_id}_{StudyDate}_{SeriesDescription}'):
    prof = profile(filename)
    prof['regions'] = regions
    d = DCMDatasetToSITK('test', tmp_path/'input', tmp_path/'out'/'images', starting_ind=None, profile=prof)
    d.create_cases_summary()
    d.save_cases_summary()
    d.process_all_cases(debug=True)
    return sorted(p.name for p in (tmp_path/'out'/'images').glob('*.nii.gz'))


def ser(desc='', kernel=None, manufacturer='SIEMENS'):
    h = Dataset()
    h.SeriesDescription = desc
    h.Manufacturer = manufacturer
    if kernel:
        h.ConvolutionKernel = kernel
    s = Series(Path('.'), h, 0.0, 0.0, 0)
    return s


@pytest.mark.parametrize('desc,kernel,vendor,cls', [
    ('CAP 1.5mm', 'I26f\\3', 'SIEMENS', 'body'), ('Thorax 0.75 I70f 3', 'I70f\\3', 'SIEMENS', 'lung'),
    ('Body Body 1.0 CE', 'BODY_SHARP', 'Canon Medical Systems', 'body'), ('Lung Lung 1.0 CE', 'LUNG', 'Canon Medical Systems', 'lung'),
    ('3/2 Lung', 'YB', 'Philips', 'lung'), ('Source', 'B', 'Philips', 'body'), ('_LCAD', 'B70f', 'SIEMENS', 'lung'),
    ('Thorax 1.5 Bl57 3', 'Bl57f\\3', 'SIEMENS', 'lung'), ('Abdomen 3.0 Br38 3', 'Br38f\\3', 'SIEMENS', 'body'),
    ('CAP Br60', 'Br60f\\3', 'SIEMENS', 'unknown:SIEMENS:Br60f'),
])
def test_kernel_class(desc, kernel, vendor, cls):
    assert ser(desc, kernel, vendor).kernel_class(load_profile()['kernel_map']) == cls


def test_phase_from_description():
    assert ser('Arterial 1.5').phase == 'arterial'
    assert ser('Non contrast chest').phase == 'unenhanced'
    assert ser('Non O-MAR Source').phase == ser('CAP 5mm').phase == 'routine'


def thorax_and_abdomen(tmp_path):
    """Live DAR043 case 5: Thorax over z -129..115 and Abdomen over z -485..-30 are separate scans."""
    case = tmp_path/'input'/'000005'
    series(case/'a', desc='Thorax 0.75', thickness='0.75', z0=-129, span=244, number=3)
    series(case/'b', desc='Abdomen 0.75', thickness='0.75', z0=-485, span=455, number=2)


def test_two_body_regions_one_each_when_regions_listed(tmp_path):
    thorax_and_abdomen(tmp_path)
    assert convert(tmp_path, CAP) == ['test_000005_20250101_abdomen075.nii.gz', 'test_000005_20250101_thorax075.nii.gz']


def test_region_token_only_from_template(tmp_path):
    thorax_and_abdomen(tmp_path)
    assert convert(tmp_path, CAP, '{case_id}_{StudyDate}_{region}') == ['test_000005_20250101_abdomen.nii.gz',
                                                                      'test_000005_20250101_chest.nii.gz']


def test_two_body_regions_one_series_without_regions(tmp_path):
    thorax_and_abdomen(tmp_path)
    assert convert(tmp_path, {}) == ['test_000005_20250101_abdomen075.nii.gz']


def test_lowest_series_number_in_one_region(tmp_path):
    """Real k3_cap: 'CAP PV 1.50 Br40' s2 and 'CAP PV 1.00 Br60 ax' s7 cover one region; only s2 is converted."""
    case = tmp_path/'input'/'000009'
    series(case/'a', desc='CAP PV 1.00 Br60 ax', thickness='1', z0=-720, span=594, kernel='Br60f', number=7)
    series(case/'b', desc='CAP PV 1.50 Br40', thickness='1.5', z0=-720, span=594, kernel='Br40f', number=2)
    series(case/'c', desc='Lung 5mm', thickness='5', z0=-400, span=270, kernel='I70f', number=3)
    assert convert(tmp_path, CAP) == ['test_000009_20250101_cappv150br40.nii.gz']


def test_thinnest_reconstruction_of_the_selected_series(tmp_path):
    """DAR043 000226: 'CAP 5mm' s3 is selected; its 1.5 mm reconstruction s4 is converted, never the lung series."""
    case = tmp_path/'input'/'000226'
    series(case/'a', desc='CAP 5mm', thickness='5', z0=-720, span=615, kernel='I30f', number=3)
    series(case/'b', desc='CAP 1.5mm', thickness='1.5', z0=-720, span=615, kernel='I26f', number=4)
    series(case/'c', desc='Lung 5mm', thickness='5', z0=-360, span=255, kernel='I70f', number=5)
    series(case/'d', desc='_LCAD', thickness='1', z0=-360, span=255, kernel='I70f', number=6)
    assert convert(tmp_path, CAP) == ['test_000226_20250101_cap15mm.nii.gz']


def test_thickest_below_min_mm(tmp_path):
    case = tmp_path/'input'/'000003'
    series(case/'a', desc='CAP 1.0', thickness='1', number=2)
    series(case/'b', desc='CAP 0.75', thickness='0.75', number=3)
    series(case/'c', desc='CAP 0.6', thickness='0.6', number=4)
    assert convert(tmp_path, {}) == ['test_000003_20250101_cap075.nii.gz']


def test_arterial_dropped_only_when_routine_exists(tmp_path):
    series(tmp_path/'input'/'000001'/'a', desc='Arterial 1.5', thickness='1.5')
    series(tmp_path/'input'/'000001'/'b', desc='CAP 1.5mm', thickness='1.5')
    series(tmp_path/'input'/'000002'/'a', desc='Arterial 1.5', thickness='1.5')
    assert convert(tmp_path, {}) == ['test_000001_20250101_cap15mm.nii.gz', 'test_000002_20250101_arterial15.nii.gz']


def test_shared_output_name_fails(tmp_path):
    """Live DAR043 cases 18/67/81: 'Body Body 1.0' in two regions -> one name for two picks."""
    case = tmp_path/'input'/'000018'
    series(case/'a', desc='Body Body 1.0', z0=1407, span=390, number=4)
    series(case/'b', desc='Body Body 1.0', z0=1687, span=355, number=7)
    assert convert(tmp_path, CAP) == []
    row = pd.read_csv(tmp_path/'out'/'cases_summary.csv', dtype=str).iloc[0]
    assert row.status == 'failed'
    assert 'test_000018_20250101_bodybody10.nii.gz would be written by 2 series' in row.reason


def test_two_study_dates_one_file_each(tmp_path):
    series(tmp_path/'input'/'000002'/'a', date='20250101')
    series(tmp_path/'input'/'000002'/'b', date='20250201')
    assert convert(tmp_path, {}) == ['test_000002_20250101_axial.nii.gz', 'test_000002_20250201_axial.nii.gz']
