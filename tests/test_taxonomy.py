from frame_multitask.taxonomy import (LOCATIONS, berd_types, bm_primary_location,
                                      normalize_berd_location)


def test_berd_location_rules():
    cases = {
        "Trachea": "trachea",
        "subglottic area": "trachea",
        "vocal cords": "larynx",
        "Carina": "main_carina",
        "right second carina": "right_secondary_carina",
        "Left main bronchus": "left_main_bronchus",
        "bronchus intermedius": "bronchus_intermedius",
        "right middle lobe": "right_middle_lobe",
        "lingular bronchus": "left_upper_lobe",
        "left lower lobe basal segment": "left_lower_lobe",
        "right B3": "right_upper_lobe",
        "left B1+2": "left_upper_lobe",
        "bronchial stump of right upper lobe": None,   # post-surgical
        "main bronchus": None,                         # side unknown
        "": None,
    }
    for text, expected in cases.items():
        assert normalize_berd_location(text) == expected, text


def test_berd_types():
    tags, types = berd_types("neoplasm, narrow, sputum")
    assert tags == {"neoplasm", "narrow", "sputum"}
    assert types == {"tumor_suspicious", "stenosis_compression", "secretion"}
    assert berd_types("normal")[1] == set()


def test_bm_primary_location():
    assert bm_primary_location({"main carina": 1, "trachea": 9}) == "main_carina"
    assert bm_primary_location({"right superior lobar bronchus": 1, "intermediate bronchus": 1}) \
        == "right_secondary_carina"
    assert bm_primary_location({"left superior lobar bronchus": 1, "left inferior lobar bronchus": 2}) \
        == "left_secondary_carina"
    assert bm_primary_location({"trachea": 5, "left main bronchus": 7}) == "left_main_bronchus"
    assert bm_primary_location({"tumor": 3}) is None
    assert len(LOCATIONS) == 13
