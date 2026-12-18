"""Local experiment for a single headless Qwen4 worker in SGLang 1.0.0.

The stock multimodal path uses eager execution. The headless consumer never
uses the prefill hyper-connection side output for MTP. Test the graph body
without changing incoming images, positions, PLE or any other module.
Do not use for other architectures or serve production requests.
"""

from functools import wraps
from importlib.metadata import version

import torch


def install(model):
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        PrefillCudaGraphRunner,
    )

    if version("sglang") != "1.0.0" or model.lm_head is not None:
        raise ValueError("Expected the audited SGLang version and headless model")
    runner = PrefillCudaGraphRunner
    base = runner.can_replay_locally

    @wraps(base)
    def vote(self, **options):
        if (
            self.model_runner.model is model
            and self._qwen_bcg_hc_sidechannel
            and not self._qwen_bcg_mtp_draft
            and not self.enable_cp_bcg_capture
            and options.get("contains_mm_inputs")
            and options["batch_size"] == 1
            and not options["is_target_verify"]
            and not options["return_logprob"]
            and not any(options.get("prefix_lens") or ())
            and (
                not torch.distributed.is_initialized()
                or torch.distributed.get_world_size() == 1
            )
            and not self.model_runner.is_generation
        ):
            # This is a local eligibility vote only. The actual ForwardBatch still
            # contains the image, its positions and all multimodal metadata.
            options["contains_mm_inputs"] = False
        return base(self, **options)

    runner.can_replay_locally = vote
    print("QWEN4_HEADLESS experimental graph eligibility enabled", flush=True)
