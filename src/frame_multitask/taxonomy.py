"""Label taxonomy and the rules that map each source dataset onto it.

Three targets per frame:
  * lesion   - visible airway lesion yes/no
  * location - one of 13 airway locations (single label)
  * types    - 5 merged lesion types (multi-label)

Targets a source does not annotate are stored as unknown and masked out of the loss.
"""
import re

LOCATIONS = (
    "larynx", "trachea", "main_carina", "right_main_bronchus", "left_main_bronchus",
    "right_upper_lobe", "right_secondary_carina", "bronchus_intermedius",
    "right_middle_lobe", "right_lower_lobe", "left_upper_lobe",
    "left_secondary_carina", "left_lower_lobe",
)
LESION_TYPES = ("tumor_suspicious", "stenosis_compression", "mucosal_inflammation",
                "secretion", "bleeding")
# Types that count as a lesion for the lesion head. Secretion and bleeding are findings, not lesions.
LESION_POSITIVE_TYPES = ("tumor_suspicious", "stenosis_compression", "mucosal_inflammation")

BERD_TYPE_MAP = {
    "neoplasm": "tumor_suspicious", "mass": "tumor_suspicious", "nodules": "tumor_suspicious",
    "necrotic": "tumor_suspicious", "infiltration changes": "tumor_suspicious",
    "rough": "tumor_suspicious",
    "narrow": "stenosis_compression", "external pressure": "stenosis_compression",
    "congested": "mucosal_inflammation", "edematous": "mucosal_inflammation",
    "sputum": "secretion", "blood": "bleeding",
}
BM_LESION_MAP = {
    "tumor": "tumor_suspicious", "mucosal infiltration": "tumor_suspicious",
    "vascular growth": "tumor_suspicious",
    "stenosis": "stenosis_compression",
    # "muscosal" is the spelling used in the BM-BronchoLC label file
    "muscosal erythema": "mucosal_inflammation", "mucosal erythema": "mucosal_inflammation",
    "mucosal edema of carina": "mucosal_inflammation",
    "anthrocosis": None, "anthracosis": None,  # abnormal (lesion = yes), but no merged type
}
BM_LANDMARK_MAP = {
    "vocal cords": "larynx", "trachea": "trachea", "main carina": "main_carina",
    "right main bronchus": "right_main_bronchus", "left main bronchus": "left_main_bronchus",
    "right superior lobar bronchus": "right_upper_lobe", "intermediate bronchus": "bronchus_intermedius",
    "right middle lobar bronchus": "right_middle_lobe", "right inferior lobar bronchus": "right_lower_lobe",
    "left superior lobar bronchus": "left_upper_lobe", "left inferior lobar bronchus": "left_lower_lobe",
}

# Free-text BERD locations that are post-surgical, device-related or not anatomical: left unknown.
_SKIP = re.compile(r"unknown|stent|stump|fistula|tube|stoma|anastomosis|vital signs|procedure|"
                   r"needle|diverticul|tracheobronch|suction|lesion of|clot")


def _side(s):
    left, right = "left" in s, "right" in s
    return "left" if left and not right else "right" if right and not left else None


def normalize_berd_location(text):
    """Map a BERD free-text location to one of LOCATIONS, or None when ambiguous or post-surgical.

    Segmental names (B1-B10) roll up to their lobe; the order of the rules matters.
    """
    s = " ".join(text.casefold().split())
    if not s or _SKIP.search(s):
        return None
    side = _side(s)
    if "subglott" in s:
        return "trachea"
    if re.search(r"glott|larynx|laryng|pharyn|vocal", s):
        return "larynx"
    if re.search(r"second(ary)?( bronchial)? carina|carina of the (left|right)|second bronchus", s):
        return {"left": "left_secondary_carina", "right": "right_secondary_carina"}.get(side)
    if "carina" in s:
        return "main_carina"
    if "intermedi" in s:
        return "bronchus_intermedius"
    if re.search(r"main bronch|principal bronch", s):
        return {"left": "left_main_bronchus", "right": "right_main_bronchus"}.get(side)
    if re.search(r"middle (lobe|lobar|bronch)", s) and side != "left":
        return "right_middle_lobe"
    if re.search(r"lingul", s):
        return "left_upper_lobe"
    if re.search(r"lower lobe|inferior lob|basal|b(6|8|9|10)\b|barti", s):
        return {"left": "left_lower_lobe", "right": "right_lower_lobe"}.get(side)
    if "b1+2" in s:
        return "left_upper_lobe"
    if re.search(r"upper lob|superior lob|upper division|superior division|apical|apico|"
                 r"\bb1\b|\bb2\b|\bb3\b|superior segmental|upper bronch", s):
        return {"left": "left_upper_lobe", "right": "right_upper_lobe"}.get(side)
    if re.search(r"trachea|tracheal", s):
        return "trachea"
    return None


def berd_types(label_text):
    """BERD comma-separated finding tags -> (set of raw tags, set of merged types)."""
    tags = {t.strip().casefold() for t in label_text.split(",") if t.strip()}
    types = {BERD_TYPE_MAP[t] for t in tags if t in BERD_TYPE_MAP}
    return tags, types


def bm_primary_location(areas):
    """BM-BronchoLC landmark polygons -> one location.

    areas: {landmark_name_casefold: total polygon area}. Returns one LOCATIONS entry or None.
    """
    names = {n for n in areas if n in BM_LANDMARK_MAP}
    if not names:
        return None
    if "main carina" in names:
        return "main_carina"
    if {"right superior lobar bronchus", "intermediate bronchus"} <= names:
        return "right_secondary_carina"
    if {"left superior lobar bronchus", "left inferior lobar bronchus"} <= names:
        return "left_secondary_carina"
    if "vocal cords" in names:
        return "larynx"
    return BM_LANDMARK_MAP[max(names, key=lambda n: areas[n])]


def taxonomy_dict(version, image_long_side):
    """The taxonomy.json written next to the manifest."""
    return dict(version=version, locations=list(LOCATIONS), lesion_types=list(LESION_TYPES),
                lesion_positive_types=list(LESION_POSITIVE_TYPES), berd_type_map=BERD_TYPE_MAP,
                bm_lesion_map=BM_LESION_MAP, bm_landmark_map=BM_LANDMARK_MAP,
                image_long_side=image_long_side)
