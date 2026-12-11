#!/usr/bin/env python3
import argparse
from pathlib import Path

from dicom_utils.dcm_to_sitk import DCMCaseToSITK


def main(args):
    study_date = args.study_date or None
    converter = DCMCaseToSITK(
        dataset_name=args.dataset_name,
        case_folder=Path(args.case_folder),
        output_folder=Path(args.output_folder),
        case_id=args.case_id,
        profile=args.profile,
        study_date=study_date,
    )
    converter.process(overwrite=args.overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert one DICOM case folder into SimpleITK volumes.")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--case-folder", required=True)
    parser.add_argument("--output-folder", required=True)
    parser.add_argument("--case-id")
    parser.add_argument("--study-date", default="")
    parser.add_argument("--profile", default="default", help="Profile name or .yaml path (series selection, file names).")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_known_args()[0]
    main(args)
