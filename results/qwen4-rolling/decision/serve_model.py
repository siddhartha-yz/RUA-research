"""Private SGLang Qwen4 instrument for one request at a time, TP 1.

Capture the actual input and attention output of the last full block, and the
real LM-head logits. No ground-truth label, control command, or target enters
this module. There is no decoding override or replacement of LM scores.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration as Base


class Qwen4ExpForConditionalGeneration(Base):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config, prefix)
        self.private_dir = Path(os.environ["Q4_DECISION_WORK"])
        assert self.private_dir.is_dir() and not self.private_dir.stat().st_mode & 0o077
        self.active = None
        self.tuning = None
        self.loaded = None
        self.values = {}
        self.last_block = len(self.model.layers) - 1
        assert self.last_block == 39
        last = self.model.layers[-1]
        last.register_forward_pre_hook(self.start, with_kwargs=True)
        last.o_proj.register_forward_hook(self.observe_attn)
        last.register_forward_hook(self.after)
        self.logits_processor.register_forward_hook(self.end)
        print("Decision readout loaded on block", self.last_block, flush=True)

    def start(self, layer, args, kwargs):
        self.active = None
        self.values.clear()
        fb = kwargs.get("forward_batch")
        spec = self.private_dir / "request.json"
        if fb is None or not fb.forward_mode.is_extend() or not spec.is_file():
            return
        # The client places just one non-chunked request in flight.
        if len(fb.extend_seq_lens) != 1:
            return
        req = json.loads(spec.read_text())
        assert set(req) == {"key", "tail", "positions", "vocab", "detail", "adapter"}
        assert len(req["key"]) == 24 and req["key"].isalnum()
        r = kwargs["hidden_states"]
        n = len(r)
        if n < 32:
            return
        self.active = req
        self.slots = [n + i for i in req["positions"]]
        assert all(0 <= j < n for j in self.slots)
        assert self.slots[-1] == n - 1 and len(set(self.slots)) == len(self.slots)
        self.pos = torch.tensor(self.slots, device=r.device, dtype=torch.long)
        if req["detail"]:
            self.values["resid"] = r.index_select(0, self.pos).clone()
        self.values["length"] = n
        if req["adapter"]:
            tag = req["adapter"]
            assert len(tag) <= 48 and tag.replace("_", "").isalnum()
            if self.loaded != tag:
                from safetensors.torch import load_file

                self.tuning = load_file(
                    str(self.private_dir / (tag + ".safetensors")), device=str(r.device)
                )
                self.loaded = tag

    def observe_attn(self, module, args, output):
        if self.active is None:
            return
        x = args[0].index_select(0, self.pos)
        if self.active["detail"]:
            self.values["attn"] = x.clone()
            self.values["orig_out"] = output[0].index_select(0, self.pos).clone()
        if self.active["adapter"]:
            # W_o' = W_o + B A at the designated decision positions only.
            tune = self.tuning
            delta = F.linear(F.linear(x.float(), tune["A"].float()), tune["B"].float())
            update = output[0].clone()
            update.index_add_(0, self.pos, delta.to(update.dtype))
            return update, output[1]

    def after(self, layer, args, result):
        if self.active is not None and self.active["detail"]:
            self.values["post"] = result.index_select(0, self.pos).clone()

    def end(self, module, args, result):
        if self.active is None:
            return
        req = self.active
        self.active = None
        ids, hidden, lm, fb = args[:4]
        n = self.values["length"]
        assert len(ids) == len(hidden) == n
        check = ids[-len(req["tail"]) :].tolist()
        assert check == req["tail"], (check, req["tail"])
        native = result.next_token_logits[0].float()
        indices = torch.as_tensor(req["vocab"], device=hidden.device)
        assert native.numel() == 248320 and 1 <= len(indices) < 300
        selected = hidden.index_select(0, self.pos)
        weights = lm.weight.index_select(0, indices)
        logits = F.linear(selected.float(), weights.float())
        native_rows = native[indices]
        out = {
            "key": req["key"],
            "length": n,
            "native": native_rows.cpu().numpy(),
            "ids": indices.cpu().numpy(),
            "argmax": int(native.argmax()),
            "mass": float(torch.logsumexp(native_rows, 0) - torch.logsumexp(native, 0)),
            "subset": logits.cpu().numpy(),
        }
        if req["detail"]:
            out["final"] = selected.float().cpu().numpy()
            for k, v in self.values.items():
                if k != "length":
                    assert v.dtype == torch.bfloat16
                    out[k] = v.contiguous().view(torch.uint16).cpu().numpy()
        p = self.private_dir / "response.npz"
        with p.open("xb") as f:
            np.savez(f, **out)
        self.values.clear()


EntryClass = [Qwen4ExpForConditionalGeneration]
