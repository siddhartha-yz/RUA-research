"""SGLang 1.0.0 external Qwen4 model. Only embedding-mode prefill is allowed.

The caller ends its input with one 384 x 192 view pair followed by vision_end
and im_end. We retain the final context position and eight spatial averages.
A two-scalar signature makes truncated, incompatible or cached suffixes fail
on the client, instead of recording misaligned observations.
"""

import os

import torch
from sglang.srt.layers.pooler import EmbeddingPoolerOutput
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration as Base
from torch import nn


class ActionFeatures(nn.Module):
    def forward(self, hidden_states, forward_batch):
        lengths = forward_batch.extend_seq_lens
        ends = lengths.cumsum(0) - 1
        device = hidden_states.device
        # Relative to im_end: start=-74, image=-73..-2, vision_end=-1.
        offsets = torch.arange(-74, 1, device=device)
        pos = ends[:, None] + offsets[None, :]
        valid = lengths >= 75
        # Text-only service warmups have no image. They are never scored.
        pos = torch.maximum(pos, (ends - lengths + 1)[:, None]).long()
        ids = forward_batch.input_ids
        valid = valid & (ids[pos[:, 0]] == 248053)
        valid = valid & (ids[pos[:, 73]] == 248054)
        valid = valid & (ids[pos[:, 74]] == 248046)
        h = hidden_states[pos[:, 1:73]].float()
        b = h.shape[0]
        visual = h.reshape(b, 2, 3, 4, 3, 2048).mean(dim=(2, 4)).reshape(b, -1)
        last = hidden_states[ends.long()].float()
        signature = torch.stack([valid.float(), lengths.float()], -1)
        return EmbeddingPoolerOutput(
            embeddings=torch.cat([signature, last, visual], -1)
        )


class Qwen4ExpForConditionalGeneration(Base):
    """The native multimodal prefill path with the vocabulary projection detached."""

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config, prefix)
        self.lm_head = None
        self.logits_processor = None
        self.pooler = ActionFeatures()
        assert not any("lm_head" in n for n, _ in self.named_parameters())
        if os.getenv("Q4_HEADLESS_GRAPH_TEST") == "1":
            from .graph_experiment import install

            install(self)
        print("HEADLESS_INIT no_lm_head no_logits_processor", flush=True)

    def load_weights(self, weights):
        def inputs():
            for name, weight in weights:
                if name.startswith("lm_head.") or ".lm_head." in name:
                    print("HEADLESS_SKIP", name, tuple(weight.shape), flush=True)
                    continue
                yield name, weight

        return super().load_weights(inputs())

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, None

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        get_embedding=False,
        pp_proxy_tensors=None,
    ):
        if not get_embedding or self.lm_head is not None:
            raise RuntimeError("This model only serves headless embedding requests")
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            get_embedding=True,
            pp_proxy_tensors=pp_proxy_tensors,
        )


EntryClass = [Qwen4ExpForConditionalGeneration]
