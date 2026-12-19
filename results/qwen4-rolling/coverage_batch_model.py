"""Optional recorder for the private headless eager instance in coverage_batch.sh."""

import os
import time
from pathlib import Path

import numpy as np
import torch

from .base import Qwen4ExpForConditionalGeneration as Base


class Qwen4ExpForConditionalGeneration(Base):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config, prefix)
        self.audit = None
        if os.getenv("Q4_AUDIT_LAYERS") == "1":
            from .trace import Monitor

            self.audit = Monitor(self)

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        get_embedding=False,
        pp_proxy_tensors=None,
    ):
        root = Path(os.environ["Q4_BATCH_AUDIT"])
        if self.audit is not None:
            self.audit.start(root, forward_batch)
        out = super().forward(
            input_ids, positions, forward_batch, get_embedding, pp_proxy_tensors
        )
        active = root / "active"
        if active.is_file():
            label = active.read_text().strip()
            assert label.isalnum() and len(label) < 36
            if self.audit is not None:
                self.audit.finish(root, label)
            # Only the pooled outputs and actual batch layout are recorded, never token strings.
            z = out.embeddings.detach().cpu().numpy()
            sizes = forward_batch.extend_seq_lens.cpu().numpy()
            if np.all(sizes >= 75):
                assert z.shape == (len(sizes), 18434) and np.all(z[:, 0] == 1)
                assert np.array_equal(z[:, 1], sizes)
                name = root / (label + "_" + str(time.monotonic_ns()) + ".npz")
                tmp = name.with_suffix(".part.npz")
                np.savez(tmp, values=z, sizes=sizes)
                tmp.rename(name)
        return out


EntryClass = [Qwen4ExpForConditionalGeneration]
