"""Output-name values from DICOM tags: cleaned for file names, a placeholder when empty."""

import re

PLACEHOLDERS = {"StudyDate": "nodate", "SliceThickness": "", "StudyDescription": "nodesc", "SeriesDescription": "nodesc"}


def translate_tag(tag: str, val) -> str:
    """Value val of DICOM keyword tag as a file-name part; PLACEHOLDERS[tag] when empty."""
    val = str(val)
    if not val:
        return PLACEHOLDERS[tag]
    if tag == "SeriesDescription":
        cleaned = re.sub(r"[^a-z0-9]", "", val.lower()) or "nodesc"
    elif tag == "StudyDescription":
        cleaned = re.sub(r"[/\\. +]", "", val).lower()
    elif tag == "SliceThickness":
        cleaned = "st" + val.replace(".", "")
    else:
        cleaned = val
    return cleaned
