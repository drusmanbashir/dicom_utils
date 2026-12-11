"""Body regions: which segments (head to pelvis) each z-group of a study covers, and which a profile keeps.

Rules and their DAR043 evidence: series_selection.md, rule 3 (Region token).
"""

import re

from dicom_utils.helpers import contrast_given


class RegionRules:
    """Region tokens from SeriesDescription words, else StudyDescription and z order; keep rules from a profile."""

    STUDY = {  # StudyDescription word per segment, head to foot
        "head": re.compile(r"head|brain", re.I),
        "neck": re.compile(r"neck", re.I),
        "chest": re.compile(r"chest|thora", re.I),
        "abdomen": re.compile(r"abd", re.I),
        "pelvis": re.compile(r"pelvi", re.I),
    }
    WORDS = (  # SeriesDescription; first match wins
        (re.compile(r"head[/\s&]+neck", re.I), ("head", "neck")),
        (re.compile(r"\bcap\b", re.I), ("chest", "abdomen", "pelvis")),
        (re.compile(r"\bca\b|chest/abdo", re.I), ("chest", "abdomen")),
        (re.compile(r"abdo[/\s]+pelvis", re.I), ("abdomen", "pelvis")),
        (re.compile(r"\bthorax\b|\btho\b|\bchest\b", re.I), ("chest",)),
        (re.compile(r"\babd", re.I), ("abdomen",)),
        (re.compile(r"\bpelvi", re.I), ("pelvis",)),
        (re.compile(r"\bhead\b|\bbrain\b", re.I), ("head",)),
        (re.compile(r"\bneck\b", re.I), ("neck",)),
    )

    def __init__(self, regions: dict):
        """regions: the profile block, segment -> {contrast: [] (any) | [true] | [false]}."""
        self.regions = regions

    @classmethod
    def from_words(cls, header) -> tuple:
        """Segments named by SeriesDescription; () when it names none."""
        desc = str(header.get("SeriesDescription", ""))
        for pattern, segments in cls.WORDS:
            if pattern.search(desc):
                return segments
        return ()

    @classmethod
    def from_study(cls, header) -> tuple:
        """Segments named by StudyDescription, head to foot."""
        desc = str(header.get("StudyDescription", ""))
        segments = tuple(name for name, pattern in cls.STUDY.items() if pattern.search(desc))
        return segments

    @classmethod
    def group_segments(cls, groups: list) -> list:
        """Segments per z-group (groups ordered lowest z first): union of description words, else study and z order."""
        study = cls.from_study(groups[0][0].header)
        out = []
        for i, group in enumerate(groups):
            named = {seg for s in group for seg in cls.from_words(s.header)}
            if named:
                segments = tuple(s for s in SEGMENTS if s in named)
            elif len(groups) == 1:
                segments = study
            elif i == len(groups) - 1:
                segments = study[:1]
            else:
                segments = study[1:]
            out.append(segments)
        return out

    def keeps(self, series) -> bool:
        """Unknown region: kept. Else the profile lists a segment of series.region and every listed one passes its contrast rule."""
        if not series.region:
            return True
        wanted = [seg for seg in series.region if seg in self.regions]
        given = contrast_given(series.header)
        passes = all(not self.regions[seg]["contrast"] or given in self.regions[seg]["contrast"] for seg in wanted)
        kept = bool(wanted) and passes
        return kept

    @staticmethod
    def token(segments: tuple) -> str:
        """File-name token, e.g. ('chest', 'abdomen') -> 'chestabdomen'; 'noregion' when empty."""
        joined = "".join(segments) or "noregion"
        return joined


SEGMENTS = tuple(RegionRules.STUDY)
