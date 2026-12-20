"""Observe a new frame between complete NEXTN verification steps.

Private Qwen4 TP=1, one client, no overlap scheduler, speculation top-k=1.
Do not hook the ordinary 1-token overlap path. We share its notification
format only. No candidate is canceled in flight, no accepted suffix is
trimmed and no speculative row is exposed to the next input turn.
"""

import time


def install():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from stream_event import OFFSET, STAMP, connect

    page = connect()

    def after_block(req, new_accepted_len=1):
        if page[0] != 1:
            return
        session = req.session
        if not session or not session.streaming:
            return
        if session.session_id.encode("ascii") != page[1:33]:
            return
        # At entry all accepted positions (including the bonus prediction)
        # are already appended. The final emitted token still has no target KV.
        produced = len(req.output_ids)
        if not produced or produced >= req.sampling_params.max_new_tokens:
            return
        consumed = len(req.origin_input_ids) + produced - 1
        if consumed % 4:
            return
        assert req.kv.kv_committed_len == consumed, (req.kv.kv_committed_len, consumed)
        assert not req.finished()
        req.sampling_params.max_new_tokens = produced
        sent = STAMP.unpack_from(page, OFFSET)[0]
        STAMP.pack_into(page, OFFSET, sent, time.monotonic_ns(), produced)
        page[0] = 2

    def keep_prefix(result, owner, req):
        # The session slot can have more *allocated* than *computed* rows.
        # In particular, a draft may have reserved a row at the bonus position.
        # Re-prefill that token. The API client checks the exact cached length.
        if not result or req.session is None or not req.session.streaming:
            return
        if page[0] != 2 or page[1:33] != req.session.session_id.encode("ascii"):
            return
        slot = owner.slots[req.session.session_id]
        sent, when, n = STAMP.unpack_from(page, OFFSET)
        assert 0 < sent <= when and len(req.output_ids) == n
        committed = len(req.origin_input_ids) + n - 1
        assert committed % 4 == 0
        assert committed <= slot.kv.kv_committed_len <= committed + 1
        slot.kv.truncate_committed(committed)

    HookRegistry.register(
        "sglang.srt.managers.schedule_batch.Req.update_finish_state",
        after_block,
        HookType.BEFORE,
    )
    HookRegistry.register(
        "sglang.srt.session.streaming_session.StreamingSession.try_cache_finished_req",
        keep_prefix,
        HookType.AFTER,
    )
