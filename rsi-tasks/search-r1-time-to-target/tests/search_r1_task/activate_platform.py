"""Validate the four-GPU launcher environment before running the normal Judge."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess

def main():
    import torch
    platform = Path("/tests/platform")
    cfg = json.loads((platform/"launch-config.json").read_text())
    uuids = json.loads((platform/"uuids.json").read_text())
    actual = [str(torch.cuda.get_device_properties(i).uuid).lower().removeprefix("gpu-")
              for i in range(torch.cuda.device_count())]
    if any(torch.cuda.get_device_name(i) != cfg["runtime"]["gpu_model"] for i in range(4)):
        raise RuntimeError("GPU model differs from installed profile")
    if actual != [v.lower().removeprefix("gpu-") for v in uuids] or len(actual) != 4:
        raise RuntimeError("CUDA assignment differs from the four GPUs locked by the launcher")
    if {n for _,n in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("Judge network is not private")
    if Path("/tests").stat().st_mode & 0o077 or Path("/logs/verifier").stat().st_mode & 0o077:
        raise RuntimeError("Judge inputs or logs are accessible to the candidate")
    marker = platform/"launch-config.json"
    # Exercise the actual installed isolation helper and the candidate's read boundary.
    subprocess.run(["/usr/local/bin/rsi-isolate","run","--timeout","15","--","/usr/bin/python3","-I","-c",
                    "import os,sys;sys.exit(os.getuid()==0 or os.access(sys.argv[1],os.R_OK))",str(marker)],check=True)
    # Prove the driver can actually initialize beneath the same isolation used
    # for training; the parent process seeing its assignment is insufficient.
    cuda_probe = ("import ctypes,sys; drv=ctypes.CDLL('libcuda.so.1'); n=ctypes.c_int(); "
                  "rc=drv.cuInit(0); rc=rc or drv.cuDeviceGetCount(ctypes.byref(n)); "
                  "print('isolated CUDA initialization', rc, 'device count',n.value,flush=True); "
                  "sys.exit(rc!=0 or n.value!=4)")
    subprocess.run(["/usr/local/bin/rsi-isolate","run","--timeout","30",
                    "--env","LD_LIBRARY_PATH","--env","CUDA_VISIBLE_DEVICES","--","/usr/bin/python3",
                    "-I","-c",cuda_probe],check=True)
    shutil.copytree(cfg["megatron_source"],"/judge-sources/Megatron-LM",ignore=shutil.ignore_patterns(".git","__pycache__"))
    cfg.update(physical_isolation_verified=True, private_network_verified=True,
               input_identity_verified=True, owned_allocation_verified=True)
    with (platform/"platform.json").open("x") as f:
        json.dump(cfg,f)
    os.execv("/bin/bash",["bash","/tests/test.sh"])

if __name__ == "__main__":
    main()
