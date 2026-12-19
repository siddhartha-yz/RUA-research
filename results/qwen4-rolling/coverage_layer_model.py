"""Optional hooks for isolated synthetic batches of one locally generated request.

Store differences only. The two outer rows under the ff intervention are unusable.
"""

import json

import torch


class Monitor:
    def __init__(self, model):
        self.model = model
        self.base = None
        self.data = None
        self.plan = None
        self.handles = []
        for j, layer in enumerate(model.model.layers):
            for abbr, unit in (("in", layer), ("ff", layer.mlp)):
                name = f"{j:02d}_{abbr}"
                self.handles.append(
                    unit.register_forward_pre_hook(
                        self.before(name, abbr == "ff"), with_kwargs=True
                    )
                )
            att = getattr(layer, "linear_attn", getattr(layer, "o_proj", None))
            for abbr, unit in (
                ("att", att),
                ("gate", getattr(layer.mlp, "gate", None)),
                ("route", getattr(layer.mlp, "topk", None)),
                ("experts", getattr(layer.mlp, "experts", None)),
                ("after", layer.mlp),
            ):
                if unit is not None:
                    self.handles.append(
                        unit.register_forward_hook(self.after(f"{j:02d}_{abbr}"))
                    )

    def start(self, folder, forward_batch):
        self.data = None
        file = folder / "trace.json"
        if not file.exists() or not (folder / "active").exists():
            return
        self.plan = json.loads(file.read_text())
        self.sizes = forward_batch.extend_seq_lens.detach().cpu().tolist()
        if len(self.sizes) != self.plan["size"] or len(set(self.sizes)) != 1:
            return
        assert len(self.sizes) in (1, 3) and self.sizes[0] >= 75
        self.n = self.sizes[0]
        self.offset = self.n * (len(self.sizes) // 2)
        self.data = {}
        self.changed = 0

    def take(self, name, x):
        if isinstance(x, tuple):
            x = x[0]
        if not torch.is_tensor(x) or x.ndim < 1 or x.shape[0] != sum(self.sizes):
            return
        assert name not in self.data
        self.data[name] = (
            x[self.offset : self.offset + self.n].detach().clone().reshape(self.n, -1)
        )

    def before(self, name, ff):
        def save(_, args, kwargs):
            if self.data is None:
                return
            x = args[0] if args else kwargs.get("hidden_states")
            self.take(name, x)
            if not ff or self.plan["mode"] not in ("copy", "ff"):
                return
            assert self.offset == self.n and x.ndim == 2 and len(x) == 3 * self.n
            mid = x[self.n : 2 * self.n]
            chunks = (
                (mid, mid, mid)
                if self.plan["mode"] == "ff"
                else (x[: self.n], mid, x[2 * self.n :])
            )
            nxt = torch.cat(chunks, dim=0)
            self.changed += 1
            if args:
                return (nxt, *args[1:]), kwargs
            return args, {**kwargs, "hidden_states": nxt}

        return save

    def after(self, name):
        def save(_, args, out):
            if self.data is None:
                return
            if name.endswith("_route"):
                ids = getattr(out, "topk_ids", None)
                if ids is not None:
                    self.take(name, ids)
                return
            self.take(name, out)

        return save

    def finish(self, folder, tag):
        if self.data is None:
            return
        plan = self.plan
        if plan["mode"] == "baseline":
            self.base = self.data
        result = {"matched": True, "changed": self.changed, "diff": {}}
        if self.base is None or any(
            k not in self.base or self.base[k].shape != x.shape
            for k, x in self.data.items()
        ):
            result["matched"] = False
        else:
            # Keep only row counts, groupwise counts and magnitudes.
            for k, x in self.data.items():
                y = self.base[k]
                diff = (x != y).any(-1).cpu().numpy()
                n = int(diff.sum())
                result["diff"][k] = [
                    n,
                    int(diff.argmax()) if n else -1,
                    int(diff[: self.n - 74].sum()),
                    int(diff[-74:-2].sum()),
                    int(diff[-2:].sum()),
                    0.0,
                    0.0,
                ]
                if n and not k.endswith("_route"):
                    xx = x.float()
                    yy = y.float()
                    d = xx - yy
                    rel = d.norm() / yy.norm().clamp_min(1e-12)
                    result["diff"][k][-2:] = [float(rel), float(d.abs().max())]
        with (folder / (tag + ".json")).open("x") as f:
            json.dump(result, f, allow_nan=False)
        self.data = None
