import csv

import numpy as np

from bgom.data.intphys2 import make_pairs, pairwise_accuracy, read_metadata
from bgom.eval.metrics import auroc, calibration_from_hits, credible_region_hits


def test_auroc():
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == 0.0
    assert abs(auroc(np.array([0.5, 0.5]), np.array([0, 1])) - 0.5) < 1e-9


def test_credible_region():
    logpi = np.log(np.array([0.7, 0.2, 0.1]))
    hits = credible_region_hits(logpi, 0, np.array([0.5, 0.8]))
    assert hits.tolist() == [False, True]
    rep = calibration_from_hits(np.array([[True, True], [False, True]]), np.array([0.5, 0.8]))
    assert rep["hit_rate"] == [0.5, 1.0]


def test_intphys2_pairs(tmp_path):
    p = tmp_path / "metadata.csv"
    rows = [("0", f"v{i}", f"Videos/v{i}.mp4", "G", "permanence", "E", t, "", "Easy", "Fixed")
            for i, t in enumerate(["1_Possible", "1_Impossible", "2_Impossible", "2_Possible"])]
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["SceneIndex", "name", "file_name", "game_name", "condition", "env", "type", "occluder",
                    "Difficulty", "Camera"])
        w.writerows(rows)
    vids = read_metadata(str(p))
    assert len(make_pairs(vids, "matched")) == 2 and len(make_pairs(vids, "scene")) == 4
    scores = {"v0": 1.0, "v1": 2.0, "v2": 0.5, "v3": 1.0}
    acc = pairwise_accuracy(scores, make_pairs(vids, "matched"))
    assert acc["all"]["acc"] == 0.5 and acc["cond/permanence"]["n"] == 2
