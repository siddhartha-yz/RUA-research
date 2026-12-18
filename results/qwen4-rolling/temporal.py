"""Opt-in causal two-frame patching for ONE private, headless SGLang service.

Stacking is only an internal, lossless transport. Split it BEFORE patchification.
Use Qwen's original video patchifier. Keep the one-block image prompt and no video
timestamps to avoid changing the language input or the output layout.
"""

from functools import wraps
from importlib.metadata import version


def install():
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
        Qwen2VLImageProcessor,
    )
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import (
        Qwen3VLVideoProcessor,
    )

    if version("transformers") != "5.26.0" or version("sglang") != "1.0.0":
        raise RuntimeError("Only the tested processor versions are supported")
    ordinary = Qwen2VLImageProcessor.patchify

    @wraps(ordinary)
    def patches(self, images, patch_size, merge_size, temporal_patch_size):
        if tuple(images.shape[1:]) == (3, 192, 384):
            return ordinary(self, images, patch_size, merge_size, temporal_patch_size)
        if tuple(images.shape) != (1, 3, 384, 384) or (
            patch_size,
            merge_size,
            temporal_patch_size,
        ) != (16, 2, 2):
            raise ValueError("Expected a single packed 384x384 pair or a 384x192 image")
        # Shape [1, RGB, 2*H, W] -> [1, T=2, RGB, H, W], earlier exposure first.
        video = images.reshape(1, 3, 2, 192, 384).transpose(1, 2).contiguous()
        z, t, h, w = Qwen3VLVideoProcessor.patchify(
            self,
            video,
            patch_size=patch_size,
            merge_size=merge_size,
            temporal_patch_size=temporal_patch_size,
        )
        assert (t, h, w) == (1, 12, 24) and z.shape == (1, 288, 1536)
        return z, h, w

    Qwen2VLImageProcessor.patchify = patches
    print("QWEN4_HEADLESS two-frame patcher enabled", flush=True)
