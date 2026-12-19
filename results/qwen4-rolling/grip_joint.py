"""SGLang 1.0.0, TP=1, no prefix cache. Single private client and no chunking.

Take the 9 original control rows at the user's delimiter. Measure the
vocabulary scores at a different position, without sending that state back
to the controller. Two modes: one causal prefill, or explicitly decode the
fixed assistant prefix after the original action rows have been saved.
"""

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration as Base

from .features import ActionFeatures


class Qwen4ExpForConditionalGeneration(Base):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config, prefix)
        self.folder = Path(os.environ["Q4_JOINT_CAPTURE"])
        assert self.folder.is_dir() and not self.folder.stat().st_mode & 0o077
        self.extract = ActionFeatures()
        self.active = None
        self.logits_processor.register_forward_hook(self.observe)
        print("Q4_GRIP_CAPTURE ready", flush=True)

    @torch.no_grad()
    def observe(self, module, args, result):
        ids, hidden, lm, fb = args[:4]
        if fb.forward_mode.is_extend():
            self.active = None
            file = self.folder / "current.json"
            if not file.is_file() or len(ids) < 75:
                return
            spec = json.loads(file.read_text())
            assert set(spec) == {"name", "n", "tail", "force", "measure"}
            assert re.fullmatch("[a-z0-9_]{1,70}", spec["name"])
            n = spec["n"]
            assert (
                len(fb.extend_seq_lens) == 1
                and len(ids) == len(hidden) == n + spec["tail"]
            )
            assert n >= 75 and int(ids[n - 1]) == 248046 and int(ids[n - 75]) == 248053
            assert not (spec["tail"] and spec["force"])
            part = SimpleNamespace(
                extend_seq_lens=torch.full_like(fb.extend_seq_lens, n),
                input_ids=ids[:n],
            )
            value = self.extract(hidden[:n], part).embeddings
            assert (
                value.shape == (1, 18434)
                and int(value[0, 0]) == 1
                and int(value[0, 1]) == n
            )
            x = value[0, 2:].reshape(9, 2048)
            assert torch.equal(x[0], hidden[n - 1].float()) and torch.isfinite(x).all()
            # Only store the original 9 rows; any assistant suffix starts strictly later.
            path = self.folder / (spec["name"] + ".npy")
            with path.open("xb") as f:
                np.save(f, x.cpu().numpy(), allow_pickle=False)
            if not spec["measure"] and not spec["force"]:
                return
            self.active = spec
        elif not fb.forward_mode.is_decode():
            return
        spec = self.active
        if spec is None:
            return
        assert result.next_token_logits.shape == (1, 248320)
        if spec["force"]:
            token = spec["force"].pop(0)
            assert 0 <= token < 248320
            result.next_token_logits.fill_(-float("inf"))
            result.next_token_logits[0, token] = 0
            return
        row = hidden[-1:].to(lm.weight.dtype)
        native = result.next_token_logits[0].float()
        alt = torch.nn.functional.linear(row, lm.weight)[0, :248320].float()
        assert torch.isfinite(native).all() and torch.equal(native, alt)
        indices = spec["measure"]
        assert len(indices) == 4 and all(0 <= k < 248320 for k in indices)
        s = native[indices]
        with (self.folder / (spec["name"] + "_word.npz")).open("xb") as f:
            np.savez(
                f,
                query=row[0].float().cpu().numpy(),
                highest=int(native.argmax()),
                scores=s.cpu().numpy(),
                mass=float((s[:2] - torch.logsumexp(native, 0)).exp().sum()),
                ids=indices,
            )
        self.active = None


EntryClass = [Qwen4ExpForConditionalGeneration]
