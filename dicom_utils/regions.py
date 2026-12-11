"""Body regions of a study: z-groups of overlapping series and the segments (head to pelvis) each covers.

Facts only; which regions a profile keeps is decided in series_selection. Rules and their DAR043 evidence:
series_selection.md, rule 3 (Region token).
"""

import re
from collections import defaultdict

from dicom_utils.series import Series

STUDY = {  # StudyDescription word per segment, head to foot
    "head": re.compile(r"head|brain", re.I),
    "neck": re.compile(r"neck", re.I),
    "chest": re.compile(r"chest|thora", re.I),
    "abdomen": re.compile(r"abd", re.I),
    "pelvis": re.compile(r"pelvi", re.I),
}
SEGMENTS = tuple(STUDY)
WORDS = (  # SeriesDescription with "_" read as a space; first match wins
    (re.compile(r"head[/\s&]+neck", re.I), ("head", "neck")),
    (re.compile(r"\bcap\b|\bc\s*/\s*a\s*/\s*p\b|chest[/\s&]+abd\w*[/\s&]+pel", re.I), ("chest", "abdomen", "pelvis")),
    (re.compile(r"\bca\b|\bc\s*/\s*a\b|chest[/\s&]+abd", re.I), ("chest", "abdomen")),
    (re.compile(r"\bap\b|\ba\s*/\s*p\b|\babd\w*[/\s&]+pel", re.I), ("abdomen", "pelvis")),
    (re.compile(r"\bthorax\b|\btho\b|\bchest\b", re.I), ("chest",)),
    (re.compile(r"\babd", re.I), ("abdomen",)),
    (re.compile(r"\bpelvi", re.I), ("pelvis",)),
    (re.compile(r"\bhead\b|\bbrain\b", re.I), ("head",)),
    (re.compile(r"\bneck\b", re.I), ("neck",)),
)


def same_region(a: Series, b: Series, region_overlap: float) -> bool:
    """z ranges overlap by at least region_overlap of the shorter one."""
    top = min(a.z1, b.z1)
    bottom = max(a.z0, b.z0)
    overlap = top - bottom
    length_a = a.z1 - a.z0
    length_b = b.z1 - b.z0
    shorter = min(length_a, length_b)
    threshold = region_overlap * shorter
    same = overlap >= threshold
    return same


def region_groups(series: list, region_overlap: float) -> list:
    """Connected components of same_region, ordered by lowest z."""
    series = sorted(series, key=lambda s: s.z0)
    parent = list(range(len(series)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(len(series)):
        for j in range(i):
            if same_region(series[i], series[j], region_overlap):
                root_i = root(i)
                root_j = root(j)
                parent[root_i] = root_j
    groups = defaultdict(list)
    for i, s in enumerate(series):
        groups[root(i)].append(s)
    outs = list(groups.values())
    return outs


def from_words(header) -> tuple:
    """Segments named by SeriesDescription; () when it names none."""
    raw = str(header.get("SeriesDescription", ""))
    desc = raw.replace("_", " ")
    for pattern, segments in WORDS:
        if pattern.search(desc):
            return segments
    return ()


def from_study(header) -> tuple:
    """Segments named by StudyDescription, head to foot."""
    desc = str(header.get("StudyDescription", ""))
    segments = tuple(name for name, pattern in STUDY.items() if pattern.search(desc))
    return segments


def group_segments(groups: list) -> list:
    """Segments per z-group (groups ordered lowest z first): union of description words, else study and z order."""
    study = from_study(groups[0][0].header)
    out = []
    for i, group in enumerate(groups):
        named = {seg for s in group for seg in from_words(s.header)}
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


def token(segments: tuple) -> str:
    """File-name token, e.g. ('chest', 'abdomen') -> 'chestabdomen'; 'noregion' when empty."""
    joined = "".join(segments) or "noregion"
    return joined
