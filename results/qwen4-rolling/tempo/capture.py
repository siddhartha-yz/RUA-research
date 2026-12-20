"""A private single-client SGLang plugin. Request a bounded final row internally."""


def activate():
    import os

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    ora = os.getenv("TEMPO_ORA") == "1"
    speculative = os.getenv("TEMPO_MTP") == "1"
    if speculative:
        assert not ora and os.getenv("Q4_EVENT") == "0"
        from accepted_states import activate_spec

        activate_spec()
        if os.getenv("TEMPO_SPEC_EVENT") == "1":
            from spec_pause import install

            install()
    if not (ora or speculative):
        from stream_event import activate as events

        events()

    def keep_lm_input(hidden_states, input_ids, forward_batch):
        # The stock Qwen4 wrapper overwrites final-norm logits data with
        # four pre-mix residual streams intended for auxiliary predictors.
        # This instance has no such predictor. Keep the LM input instead.
        return None

    if not (ora or speculative):
        HookRegistry.register(
            "sglang.srt.models.qwen4_exp.Qwen4ExpVLModel._captured_hc_hidden_states",
            keep_lm_input,
            HookType.REPLACE,
        )

    def compact(req):
        # The JSON contract in this release only accepts a boolean flag.
        # Restrict our own diagnostic instance to *less* data than full capture.
        if req.return_hidden_states is True:
            req.return_hidden_states = "last"

    HookRegistry.register(
        "sglang.srt.managers.io_struct.GenerateReqInput.normalize_batch_and_arguments",
        compact,
        HookType.BEFORE,
    )
