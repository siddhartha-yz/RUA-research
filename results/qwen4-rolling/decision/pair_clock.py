"""Read timing metadata of the public RoboColosseum videos for the fixed 66 pairs.

Use the documented evaluation page's public video selector. Inspect only MP4
headers in memory. Do not persist any media, temporary URLs or credentials.
This measures presentation time, not the wall time of a robot episode.
"""

from pathlib import Path
import argparse
import json
import re
import struct
import time
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

OPPONENTS = ["pi05-yam", "groot-n17-yam", "gpt-6-2-astra-yam"]
VIEWS = ["head_image", "left_image", "right_image"]
PUBLIC = "https://robocolosseum.ai/api/evaluations/{}/videos"


def fetch(url, metadata=False):
    headers = (
        {"Range": "bytes=0-1023", "Accept": "video/mp4"}
        if metadata
        else {"Accept": "application/json"}
    )
    for i in range(3):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=15
            ) as f:
                if metadata:
                    if f.status != 206 or not f.headers.get(
                        "Content-Range", ""
                    ).startswith("bytes 0-1023/"):
                        raise ValueError("Missing MP4 metadata range")
                    return f.read(1024)
                return json.loads(f.read(32768))
        except Exception as e:
            reason = type(e).__name__, getattr(e, "code", None)
            if reason[1] in (401, 403, 404):
                break
            time.sleep(1 + i)
    raise RuntimeError(reason) from None


def clock(data, marker):
    off = data.index(marker)
    ver = data[off + 4]
    if ver == 0:
        scale, duration = struct.unpack_from(">II", data, off + 16)
    elif ver == 1:
        scale, duration = struct.unpack_from(">IQ", data, off + 24)
    else:
        raise ValueError("unrecognized version")
    assert scale > 0 and duration > 0
    return scale, duration


def parse(data):
    assert data[4:8] == b"ftyp" and data.index(b"moov") < data.index(b"mvhd")
    assert data.index(b"vide") < data.index(b"stts")
    movie_scale, movie_duration = clock(data, b"mvhd")
    scale, duration = clock(data, b"mdhd")
    off = data.index(b"stts")
    entries, n, period = struct.unpack_from(">III", data, off + 8)
    # The media header can extend one sample beyond the movie. Require
    # the constant-rate sample table and *movie* to agree to one movie tick.
    assert (
        entries == 1 and n > 0 and period > 0 and duration - n * period in (0, period)
    )
    assert (
        abs(n * period / scale - movie_duration / movie_scale) <= 1 / movie_scale + 1e-6
    )
    value = dict(
        frames=n,
        rate=scale / period,
        seconds=round(n * period / scale, 6),
        movie_s=movie_duration / movie_scale,
    )
    if duration != n * period:
        value["extra_media_tick_frames"] = 1
    return value


def inspect(row, folder, views):
    ident = row["id"]
    assert re.fullmatch("ev_[a-f0-9]{32}", ident)
    file = folder / (ident + ".json")
    info = (
        json.loads(file.read_text())
        if file.exists()
        else {"id": ident, "a": {}, "b": {}}
    )
    assert info["id"] == ident
    urls = None
    for s in ("a", "b"):
        for name in views:
            if name in info[s]:
                continue
            if urls is None:
                urls = fetch(PUBLIC.format(ident))["videos"]
            if name not in (urls.get(s) or {}):
                info[s][name] = None
                continue
            url = urls[s][name]
            u = urllib.parse.urlsplit(url)
            assert (
                u.scheme == "https"
                and u.hostname
                and u.hostname.endswith(".amazonaws.com")
            )
            assert ("/" + ident + "/") in u.path and u.path.endswith(".mp4")
            value = parse(fetch(url, True))
            info[s][name] = value
            temp = file.with_suffix(".part")
            temp.write_text(json.dumps(info, allow_nan=False) + "\n")
            temp.replace(file)
    temp = file.with_suffix(".part")
    temp.write_text(json.dumps(info, allow_nan=False) + "\n")
    temp.replace(file)
    return info


def batch(rows, folder, views):
    folder.mkdir(parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(inspect, r, folder, views): r for r in rows}
        for i, f in enumerate(as_completed(pending), 1):
            try:
                f.result()
            except Exception as e:
                ident = pending[f]["id"][-6:]
                print(
                    "Could not verify",
                    ident,
                    type(e).__name__,
                    str(e)[:55] if isinstance(e, (RuntimeError, ValueError)) else "",
                    flush=True,
                )
                failures.append(ident)
            if i % 10 == 0 or i == len(rows):
                print(i, "of", len(rows), "processed", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} incomplete pairs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--snapshot",
        type=Path,
        default=Path(__file__).parent / "results/external_audit.json",
    )
    p.add_argument("--all-views", action="store_true")
    p.add_argument(
        "--compare",
        type=Path,
        help="Check against the timing JSON, using three views per trial",
    )
    a = p.parse_args()
    rows = [
        q
        for q in json.loads(a.snapshot.read_text())["robocolosseum"]["rows"]
        if q["opponent"] in OPPONENTS
    ]
    batch(rows, a.folder, VIEWS if a.all_views or a.compare else VIEWS[:1])
    if a.compare:
        reference = json.loads(a.compare.read_text())["pairs"]
        assert {r["id"] for r in rows} == {q["id"] for q in reference}
        checked = 0
        for q in reference:
            # This independent check compares the two lengths as a multiset.
            # The assignment index in trial_clock.py determines model sides.
            v = json.loads((a.folder / (q["id"] + ".json")).read_text())
            expected = sorted(q[k]["frames"] for k in ["ora", "peer"] if q[k])
            for camera in VIEWS:
                available = [v[s][camera] for s in ("a", "b") if v[s][camera]]
                assert all(t["rate"] == 30 for t in available)
                assert sorted(t["frames"] for t in available) == expected
                checked += len(available)
        print(checked, "presentation clocks verified")
