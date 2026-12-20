"""Single-client experiment for an isolated TP1 SGLang streaming server.

Only a private, local session can opt into a length boundary. Never install this
hook on a shared, multi-client, speculative, or non-overlap server.
"""

import mmap
import os
import struct
import time
from pathlib import Path

SIZE = 256
STAMP = struct.Struct("<QQQ")
OFFSET = 64


def path():
    d = Path(os.environ["Q4_DECISION_WORK"]).resolve()
    assert d.stat().st_uid == os.getuid() and d.stat().st_mode & 0o077 == 0
    return d / "urgent.bin"


def prepare():
    fd = os.open(path(), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        os.ftruncate(fd, SIZE)
    finally:
        os.close(fd)


def connect():
    fd = os.open(path(), os.O_RDWR | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        assert (
            st.st_uid == os.getuid() and st.st_mode & 0o077 == 0 and st.st_size == SIZE
        )
        return mmap.mmap(fd, SIZE)
    finally:
        os.close(fd)


def bind(page, key):
    assert len(key) == 32 and key.isalnum()
    page[0] = 0
    page[1:33] = key.encode("ascii")
    STAMP.pack_into(page, OFFSET, 0, 0, 0)


def notify(page):
    now = time.monotonic_ns()
    STAMP.pack_into(page, OFFSET, now, 0, 0)
    page[0] = 1
    return now


def ack(page):
    if page[0] != 2:
        return None
    return STAMP.unpack_from(page, OFFSET)


def activate():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    page = connect()

    def before_length(req):
        # The overlap scheduler checks length before launching the next decode
        # while the last token is still in flight. No KV rewind or abort.
        if page[0] != 1:
            return
        session = req.session
        if session is None or not session.streaming:
            return
        if page[1:33] != session.session_id.encode("ascii"):
            return
        if req.inflight_steps != 1:
            return
        produced = len(req.output_ids) + 1
        committed = len(req.origin_input_ids) + produced - 1
        if committed % 4 != 0 or produced >= req.sampling_params.max_new_tokens:
            return
        req.sampling_params.max_new_tokens = produced
        when = STAMP.unpack_from(page, OFFSET)[0]
        STAMP.pack_into(page, OFFSET, when, time.monotonic_ns(), produced)
        page[0] = 2

    HookRegistry.register(
        "sglang.srt.managers.schedule_batch.Req.next_output_finishes_by_length",
        before_length,
        HookType.BEFORE,
    )


if __name__ == "__main__":
    prepare()
