"""Single-request SGLang instrument, only for the isolated Qwen4 observation run.

Capture action features from the *same input* as the native logits processor.
After capture, supply fixed assistant boilerplate in the sampler's language stream.
A returned answer uses the live model caches. It cannot alter the saved features.
No live motion control or real-time timing is performed by this debugging hook.
"""

import json
import os
import re
from pathlib import Path

import numpy as np
import torch
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration as Base

from .features import ActionFeatures

HEADER = (198, 248045, 74455, 198, 248068, 248069)
MODES = {"free": HEADER, "name": HEADER + (6196, 1576, 25)}


class Qwen4ExpForConditionalGeneration(Base):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config, prefix)
        self.capture_dir = Path(os.environ["Q4_JOINT_CAPTURE"])
        if not self.capture_dir.is_dir() or self.capture_dir.stat().st_mode & 0o077:
            raise ValueError("Set a private, existing capture directory")
        self.pending = ()
        self.extract = ActionFeatures()
        self.logits_processor.register_forward_hook(self.inspect_output)
        print("Q4_JOINT_CAPTURE ready", flush=True)

    @torch.no_grad()
    def inspect_output(self, module, args, result):
        ids, hidden, lm, fb = args[:4]
        if fb.forward_mode.is_extend():
            self.pending = ()
            request = self.capture_dir / "current.json"
            if not request.exists() or len(ids) < 75:
                return
            if int(ids[-1]) != 248046:
                return
            spec = json.loads(request.read_text())
            assert set(spec) == {"tag", "mode", "count"}
            assert re.fullmatch("[a-z0-9_]{1,48}", spec["tag"])
            assert len(ids) == spec["count"] and int(ids[-75]) == 248053
            assert len(fb.extend_seq_lens) == 1 and len(hidden) == len(ids)
            assert hidden.shape[-1] == 2048
            output = self.extract(hidden, fb).embeddings
            assert (
                output.shape == (1, 18434)
                and int(output[0, 0]) == 1
                and int(output[0, 1]) == len(ids)
            )
            h = output[0, 2:].reshape(9, 2048)
            assert torch.equal(h[0], hidden[-1].float())
            # Compare the full original vocabulary before supplying even the first newline.
            logits = result.next_token_logits
            assert logits.shape == (1, 248320)
            check = torch.nn.functional.linear(h[0:1].to(lm.weight.dtype), lm.weight)[
                :, :248320
            ].float()
            delta = (check - logits.float()).abs()
            assert torch.isfinite(delta).all()
            record = self.capture_dir / (spec["tag"] + ".npz")
            with record.open("xb") as f:
                np.savez(
                    f,
                    h=h.cpu().numpy(),
                    n=len(ids),
                    top=int(logits.argmax()),
                    alt_top=int(check.argmax()),
                    max_error=float(delta.amax()),
                    mismatched=int((delta != 0).sum()),
                )
            # Only now do we choose the mode. No vocabulary entry below is an object label.
            self.pending = MODES[spec["mode"]]
        elif not fb.forward_mode.is_decode():
            return
        if self.pending:
            assert result.next_token_logits.shape == (1, 248320)
            next_id, self.pending = self.pending[0], self.pending[1:]
            result.next_token_logits.fill_(-float("inf"))
            result.next_token_logits[0, next_id] = 0


EntryClass = [Qwen4ExpForConditionalGeneration]
