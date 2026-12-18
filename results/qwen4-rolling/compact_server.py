"""A dedicated application route for local single-request FP32 action features.

Same SGLang process and authentication. Never install into a shared environment.
Only use with the dedicated headless Qwen4 server.
"""

import os
import sys

import numpy as np
from fastapi import Request, Response
from sglang.launch_server import (
    kill_process_tree,
    load_plugins,
    prepare_server_args,
    run_server,
)
from sglang.srt.managers.io_struct import EmbeddingReqInput


async def compact(obj: EmbeddingReqInput, request: Request):
    from sglang.srt.entrypoints import http_server

    if obj.encoding_format is not None:
        return Response(status_code=400)
    output = await http_server.encode_request(obj, request)
    if isinstance(output, Response):
        return output
    if not isinstance(output, dict):
        return Response(status_code=422)
    z = np.asarray(output["embedding"], dtype="<f4")
    if z.shape != (18434,) or z[0] != 1 or not np.isfinite(z).all():
        return Response(status_code=422)
    perf = output["meta_info"]
    return Response(
        content=z.tobytes(),
        media_type="application/octet-stream",
        headers={
            "X-Feature-Positions": str(int(perf["prompt_tokens"])),
            "X-Feature-Time": str(float(perf.get("e2e_latency", 0.0))),
            "Cache-Control": "no-store",
        },
    )


if __name__ == "__main__":
    load_plugins()
    args = prepare_server_args(sys.argv[1:])
    from sglang.srt.entrypoints import http_server

    if os.getenv("Q4_TWO_FRAME_PATCH") == "1":
        if os.getenv("SGLANG_VLM_CACHE_SIZE_MB") != "0":
            raise ValueError("Disable the vision cache before the causal-pair test")
        from temporal import install

        install()

    http_server.app.add_api_route(
        "/compact-encode", compact, methods=["POST"], response_class=Response
    )
    try:
        run_server(args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
