"""Conversion profiles: YAML files under dicom_utils/files/profiles; 'default' when none is given."""

from pathlib import Path

import yaml

from dicom_utils.regions import SEGMENTS

PROFILES = Path(__file__).parent / "files" / "profiles"
SCHEMA = {
    "candidates": {"modalities", "exclude_image_type", "min_files"},
    "selection": {"orientation", "region_overlap", "kernels", "contrast", "phase", "min_mm"},
    "regions": None,  # subset of regions.SEGMENTS, each {contrast}
    "output": {"filename", "ext"},
}
CHOICES = {"contrast": {"any", "required", "none"}, "phase": {"prefer_routine", "routine_only", "any"}}
ORIENTATIONS = {"axial", "coronal", "sagittal"}


def load_profile(profile="default") -> dict:
    """Profile name, .yaml path or dict -> validated dict with the kernel map attached as 'kernel_map'."""
    if isinstance(profile, dict):
        prof = {k: v for k, v in profile.items() if k != "kernel_map"}  # a loaded profile reloads cleanly
    else:
        path = Path(profile) if str(profile).endswith(".yaml") else PROFILES / f"{profile}.yaml"
        prof = yaml.safe_load(path.read_text())
    if set(prof) != set(SCHEMA):
        raise ValueError(f"profile blocks {sorted(prof)}, expected {sorted(SCHEMA)}")
    for block, keys in SCHEMA.items():
        if keys is not None and set(prof[block]) != keys:
            raise ValueError(f"profile {block}: keys {sorted(prof[block])}, expected {sorted(keys)}")
    sel = prof["selection"]
    for key, allowed in CHOICES.items():
        if sel[key] not in allowed:
            raise ValueError(f"profile selection.{key}={sel[key]!r}, expected one of {sorted(allowed)}")
    if not sel["orientation"] or not set(sel["orientation"]) <= ORIENTATIONS:
        raise ValueError(f"profile selection.orientation={sel['orientation']!r}, expected a non-empty subset of {sorted(ORIENTATIONS)}")
    kernels = yaml.safe_load((PROFILES / "kernels.yaml").read_text())
    if sel["kernels"] != "any" and not set(sel["kernels"]) <= set(kernels["classes"]):
        raise ValueError(f"profile selection.kernels={sel['kernels']!r}, expected 'any' or a subset of {kernels['classes']}")
    for name, rule in prof["regions"].items():
        if name not in SEGMENTS or set(rule) != {"contrast"} or not set(rule["contrast"]) <= {True, False}:
            raise ValueError(f"profile regions.{name}={rule!r}, expected one of {SEGMENTS} with contrast [], [true] or [false]")
    prof["kernel_map"] = kernels["kernels"]
    return prof
