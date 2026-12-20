"""Test physical trial capture with fixtures only, inside the project temp directory."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import trial_lab as lab


def main():
    arm = {
        "mode": "disabled",
        "measured_joints_degrees": [0, 1, 2, 3, 4],
        "gripper_opening": 0.01,
        "sampled_unix_nano": "123",
        "tool": {"position_mm": [123, 4, 55]},
    }
    with (
        tempfile.TemporaryDirectory(dir=lab.ROOT.parent / ".tools/tmp") as tmp,
        patch.object(lab, "DATA", Path(tmp)),
        patch.object(lab.subprocess, "run") as cli,
    ):
        cli.return_value.stdout = json.dumps(
            {"robot": "so101-5B90101464", "arms": [arm]}
        )
        sample = lab.feedback()
        assert cli.call_args.args[0][1:] == [
            "state",
            "--api-url",
            "http://127.0.0.1:8792",
        ]
        assert sample["mode"] == "disabled" and sample["joints_deg"] == [0, 1, 2, 3, 4]
        cli.return_value.stdout = json.dumps({"robot": "other", "arms": [arm]})
        try:
            lab.feedback()
        except ValueError:
            pass
        else:
            raise AssertionError("Wrong arm accepted")
        data = {
            "side": "right",
            "carve": 0,
            "seconds": 4.2,
            "forward_cm": 0,
            "samples": [sample],
            "events": [1.1],
            "notes": "fixture",
            "dimensions_mm": {"length": 575},
        }
        r = lab.store(data, False)
        assert lab.rows()[0]["sample_count"] == 1 and lab.rows()[0]["left_cm"] is None
        assert json.loads((lab.DATA / (r["id"] + ".json")).read_text()) == r
        try:
            lab.store(dict(data, forward_cm=None), False)
        except ValueError:
            pass
        else:
            raise AssertionError("Missing measurement accepted")
        assert len(lab.rows()) == 1
        for offsets, obstacle in [
            ({"arm_x": 135, "oak_x": 245}, "oak_d_pro_w"),
            ({"arm_x": 40, "river_x": -164}, "Inconsistent mounts"),
        ]:
            try:
                lab.store(dict(data, dimensions_mm=offsets), True)
            except ValueError as e:
                print(e)
                assert obstacle in str(e)
            else:
                raise AssertionError("Unsafe measured geometry accepted")
        assert len(lab.rows()) == 1
    print("Physical trial fixtures passed")


if __name__ == "__main__":
    main()
