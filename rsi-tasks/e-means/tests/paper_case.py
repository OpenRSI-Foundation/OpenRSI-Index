"""Pinned-paper adapter; candidate-interpreter execution is audit-dependent."""
import gc
import importlib
import os
from pathlib import Path
import sys
from runner_protocol import SEED

def make_clustering_call(model, quantizer, x, start, scale, config):
    """The same closure is used for warm-up and all measured calls."""
    def call():
        km = model(scale.d, scale.k, quantizer=quantizer, seed=SEED, **config)
        km.train(x, init_centroids=start)
        call.recipe = km.recipe
        return km.centroids
    return call


def paper_call_config(config, scale, resolve_recipe):
    """Pinned sub-one-epoch defaults; explicit submitted algorithm kwargs win."""
    kwargs = dict(config)
    if kwargs.get("nepochs", 2) < 1:
        batch, alpha = resolve_recipe(scale.n, scale.k, 1.0,
                                      kwargs.get("batch_law", "quality"), None, None)
        kwargs.setdefault("batch_size", batch)
        kwargs.setdefault("alpha0", alpha)
    return kwargs


class PaperCase:
    """GPU adapter. Imported/constructed only inside one scale's subprocess."""
    def __init__(self, scale, source, data_root, cache, config):
        os.environ["EMEANS_DATA"] = str(data_root)
        os.environ["EMEANS_CACHE"] = str(cache / "data")
        # These cache paths are new per scale. Keep them across same-scale calls.
        for key, folder in (("TRITON_CACHE_DIR", "triton"),
                            ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                            ("CUDA_CACHE_PATH", "cuda"), ("XDG_CACHE_HOME", "xdg"),
                            ("CUTE_DSL_CACHE_DIR", "cute")):
            os.environ[key] = str(cache / folder)
        import numpy as np
        import torch
        import triton
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one visible CUDA device is required")
        torch.cuda.set_device(0)
        # Installed faiss supplies the core; e_means always comes from our staged tree.
        import faiss.contrib
        if "faiss.contrib.e_means" in sys.modules:
            raise RuntimeError("e_means was imported before the staged path was selected")
        faiss.contrib.__path__.insert(0, str(source / "contrib"))
        sys.path.insert(0, str(source / "benchs" / "e_means"))
        xb = importlib.import_module("paper_xb")
        em = importlib.import_module("faiss.contrib.e_means")
        quantizers = importlib.import_module("faiss.contrib.e_means.quantizer")
        base = importlib.import_module("faiss.contrib.e_means.base")
        expected = source / "contrib" / "e_means"
        if not Path(em.__file__).resolve().is_relative_to(expected.resolve()):
            raise RuntimeError("Wrong e_means import path")
        xb.pin_precision()
        train, test = xb.data.load(scale.name)  # includes pinned paper fingerprint checks
        if train.shape != (scale.n, scale.d) or test.shape != (5000, scale.d):
            raise ValueError("Dataset shape does not match fixed paper workload")
        rows = xb.starts(scale.n, scale.k, SEED)
        order = np.argsort(rows)
        init = np.empty((len(rows), scale.d), dtype=np.float32)
        init[order] = xb.data.rows(train, scale.name, index=rows[order])
        kwargs = paper_call_config(config, scale, base._resolve_recipe)
        x = xb.upload(train, scale.name, torch.float32)
        quantizer = quantizers.CastQuantizer(scale.d, torch.bfloat16)
        start = torch.from_numpy(init).cuda()
        self.call = make_clustering_call(em.QuantizedEmeans, quantizer, x, start, scale, kwargs)
        self.sync = torch.cuda.synchronize
        self.free = xb.free
        self.scale, self.test, self.xb, self.np = scale, test, xb, np
        self.metadata = {
            "gpu": torch.cuda.get_device_name(), "visible_gpus": torch.cuda.device_count(),
            "device": "cuda:0", "torch": torch.__version__, "triton": triton.__version__,
            "e_means_import": em.__file__, "paper_xb_import": xb.__file__,
        }

    def capture(self, out):
        # Same GPU->CPU conversion as paper_xb.timed, outside the clock.
        return out.detach().float().cpu().numpy()

    def close(self):
        self.call = None  # releases the closure's input/start/quantizer references
        self.test = None
        gc.collect()
        self.free()
