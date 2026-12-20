"""Retain normalized last-layer inputs to the LM head on the accepted NEXTN chain.

Isolated experiment only. TP1, batch 1, no graph sharing between instances.
The stock target hidden output (four residual streams) is needed by the draft
network until draft-extend has finished. Do not change that computation.
"""


def activate_spec():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    store = [None]

    def keep(result, model, *args, **kwargs):
        # This op executes inside the captured verification graph as well.
        # An unchunked prefill only needs its last row. The verification phase
        # may select the first 1..K rows, with no rearrangement when topk=1.
        h = result[0] if isinstance(result, tuple) else result
        assert h.ndim == 2 and h.shape[1] == 2048, h.shape
        batch = kwargs.get("forward_batch") or args[2]
        if batch.forward_mode.is_idle():
            return
        if store[0] is None:
            store[0] = h.new_empty((16, 2048))
        if batch.forward_mode.is_target_verify():
            n = h.shape[0]
            assert 0 < n <= 16
            store[0][:n].copy_(h)
        else:
            store[0][:1].copy_(h[-1:])

    def publish(result, worker, batch, *args, **kwargs):
        if batch.forward_mode.is_idle() or not batch.return_hidden_states:
            return
        assert worker.topk == 1 and len(batch.reqs) == 1
        t = result.logits_output
        assert store[0] is not None
        # No remaining draft computation uses this field. Avoid holding on
        # to a shared CUDA-graph output after the next decode starts.
        n = 1 if batch.forward_mode.is_extend() else worker.speculative_num_draft_tokens
        assert 0 < n <= 16
        t.hidden_states = store[0][:n].clone()

    def emit(*, req, hidden_states, start, accept_len):
        assert req.return_hidden_states == "last" and start == 0
        keep_count = accept_len
        if req.finished_len is not None:
            begin = len(req.output_ids) - accept_len
            keep_count = max(0, min(accept_len, req.finished_len - begin))
        if keep_count:
            assert (
                hidden_states.shape[1] == 2048 and keep_count <= hidden_states.shape[0]
            )
            req.hidden_states[:] = [hidden_states[:keep_count].flatten().cpu().tolist()]

    HookRegistry.register(
        "sglang.srt.models.qwen4_exp.Qwen4ExpVLModel.forward", keep, HookType.AFTER
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_v2.EAGLEWorkerV2.forward_batch_generation",
        publish,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._append_decode_hidden_states",
        emit,
        HookType.REPLACE,
    )
