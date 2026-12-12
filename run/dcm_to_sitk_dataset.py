#!/usr/bin/env python3
import argparse
from pathlib import Path

from dicom_utils.dcm_to_sitk import DCMDatasetToSITK


def main(args):
    output_folder = Path(args.output_folder) if args.output_folder else None
    starting_ind = None if args.use_folder_names else args.starting_ind
    converter = DCMDatasetToSITK(
        dataset_name=args.dataset_name,
        input_folder=Path(args.input_folder),
        output_folder=output_folder,
        starting_ind=starting_ind,
        profile=args.profile,
    )
    converter.create_cases_summary()
    converter.save_cases_summary()
    if not args.summary_only:
        converter.process_all_cases(debug=args.debug, overwrite=args.overwrite, num_processes=args.workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a DICOM dataset folder into SimpleITK volumes.")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--input-folder", required=True)
    parser.add_argument("--output-folder")
    parser.add_argument("--starting-ind", type=int, default=0)
    parser.add_argument("--use-folder-names", action="store_true")
    parser.add_argument("--profile", default="default", help="Profile name or .yaml path (series selection, file names).")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=4, help="Worker processes, one case each (default 4).")
    args = parser.parse_known_args()[0]
    main(args)
