# dric_divine_closure/utils.py

import json
import os

def load_decision_regions(json_filename="decision_regions.json"):
    """
    If you have precomputed region thresholds (e.g. as JSON),
    this function will load that file and return a Python object.
    You could then use it in selectors instead of hardcoding piecewise thresholds.
    """
    pkg_dir = os.path.dirname(__file__)
    data_path = os.path.join(pkg_dir, "data", json_filename)
    with open(data_path, "r", encoding="utf-8") as f:
        regions = json.load(f)
    return regions
