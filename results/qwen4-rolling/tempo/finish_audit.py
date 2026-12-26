"""Count finished trajectories and camera rechecks in the private replay archive."""

import argparse
import json
from pathlib import Path

# folder, expected number, require both two-camera observations, new timed trials
SOURCES = [
    ("permitPi", 512, False, 416),
    ("permitMain/locked", 256, True, 0),
    ("pmAdded27", 1280, True, 1280),
    ("amDev/carry", 32, True, 0),
    ("amLive27", 256, True, 256),
    ("rvExtra27", 768, True, 768),
    ("rvFast27", 192, True, 192),
    ("forkLocked27", 1024, False, 0),
    ("forkContact27", 1792, False, 0),
    ("forkStrict27", 1792, False, 0),
    ("amdFork27", 160, False, 0),
    ("amFork27", 1280, False, 0),
]


def audit(root, folder, expected, rgb, new):
    paths = sorted((root / folder).rglob("*.json"))
    assert len(paths) == expected, (folder, len(paths), expected)
    errors = []
    seen = set()
    restored = 0
    counted = 0
    fork = "fork" in folder.lower()
    for path in paths:
        rel = path.relative_to(root)
        assert path.with_suffix(".npz").is_file()
        r = json.loads(path.read_bytes())
        record = json.loads((root / "audit" / rel).read_bytes())
        assert record["verified"]
        assert all(record[k] == r[k] for k in ("goal", "steps", "success"))
        key = r["layout"], r["pair"], r["method" if fork else "kind"]
        assert key not in seen, key
        seen.add(key)
        if fork:
            restored += len(r["restored"])
        elif folder == "permitPi":
            counted += int(r["case"] >= 6)
        elif folder.endswith("27"):
            counted += 1
        if not rgb:
            continue
        if "sample_errors" not in record:
            again = json.loads((root / "rgbAudit27" / rel).read_bytes())
            assert again["verified"] and all(
                again[k] == record[k] for k in ("goal", "success", "steps", "still")
            )
            record = again
        assert len(record["sample_errors"]) == len(r["views"]) == 2
        errors.extend(record["sample_errors"])
    assert counted == new
    return {
        "trials": len(seen),
        "new_timed": counted,
        "fixed_language": len(seen) if fork else 0,
        "two_camera_frames_checked": len(errors),
        "different_frames": sum(x != 0 for x in errors),
        "different_channel_values": sum(errors),
        "restored_motor_queries": restored,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--only", nargs="+", choices=[s[0] for s in SOURCES])
    args = parser.parse_args()
    result = {
        folder: audit(args.root, folder, *details)
        for folder, *details in SOURCES
        if not args.only or folder in args.only
    }
    total = {k: sum(r[k] for r in result.values()) for k in next(iter(result.values()))}
    print(json.dumps({"folders": result, "total": total}, indent=1, sort_keys=True))
