"""Load the trained GraphCast SAEs and their activation data from Hugging Face.

No cluster paths: everything comes from the public HF repos and is cached
locally by huggingface_hub (set HF_HOME to control where).

    from analysis.lib.sae_hf import load_sae_hf, fetch_activation_month, encode_timestep
    m, fmin, frng = load_sae_hf("matry_L8")
    files = fetch_activation_month(8, "1997-01", "acts_tmp")   # ~10 GB download
    code = encode_timestep(m, fmin, frng, files[0])            # (40962, 4096)
"""
import pathlib
import tarfile

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from analysis.lib.sae_features import encode
from train.models.plain_sae import PlainSAE
from train.models.matryoshka_sae import MatryoshkaSAE

MODEL_REPO = "madelynmathai/graphcast_SAE"
ACT_REPOS = {
    8: "madelynmathai/graphcast-sae-activations-layer8",
    15: "madelynmathai/graphcast-sae-activations-layer15",
}


def load_sae_hf(name, device="cpu"):
    """name: plain_L0 / plain_L8 / plain_L15 / matry_L0 / matry_L8 / matry_L15.

    Returns (model, feature_min, feature_range). The last two are None for the
    plain architecture (it normalizes per sample inside encode)."""
    arch = name.split("_")[0]
    ckpt = hf_hub_download(MODEL_REPO, f"{name}/final_model.pt")
    st = torch.load(ckpt, map_location=device)
    if isinstance(st, dict):
        st = st.get("model_state_dict", st)
    if arch == "plain":
        m = PlainSAE(d_in=512, n_latents=4096)
        fmin = frng = None
    else:
        m = MatryoshkaSAE(512, 4096, [256, 512, 1024, 2048, 4096], 32, 300000,
                          topk_mode="per_sample")
        fmin = np.load(hf_hub_download(MODEL_REPO, f"{name}/feature_min.npy")).astype(np.float32)
        fmax = np.load(hf_hub_download(MODEL_REPO, f"{name}/feature_max.npy")).astype(np.float32)
        frng = fmax - fmin
        frng[frng < 1e-8] = 1.0
    m.load_state_dict(st, strict=False)
    m.to(device).eval()
    return m, fmin, frng


def encode_timestep(m, fmin, frng, npy_path, device="cpu"):
    """One activation file -> (40962 nodes, 4096 concepts). Handles the file
    shape and the architecture-specific input scaling."""
    x = np.load(npy_path)
    x = x.reshape(x.shape[0], -1).astype(np.float32)
    if fmin is not None:
        x = 2.0 * (x - fmin) / frng - 1.0
        arch = "matry"
    else:
        arch = "plain"
    with torch.no_grad():
        return encode(m, arch, torch.from_numpy(x).to(device))


def fetch_activation_month(layer, month, dest):
    """Download one month's shard (~10 GB, cached) and unpack it into dest.
    month = 'YYYY-MM'. Returns the sorted list of .npy paths (6-hourly).
    Delete dest afterwards to reclaim space; the tar itself stays in the
    huggingface cache (HF_HOME) until you remove it."""
    tar_path = hf_hub_download(ACT_REPOS[layer], f"shards/{month}.tar",
                               repo_type="dataset")
    dest = pathlib.Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:  # older python without the filter argument
            tf.extractall(dest)
    return sorted(dest.rglob("*.npy"))


def node_latlon():
    """(40962, 2) float32: (latitude, longitude in 0..360) of each mesh node."""
    return np.load(hf_hub_download(MODEL_REPO, "node_latlon.npy"))


def nodes_in_box(lat, lon):
    """Node indices inside a latitude range and one or more longitude ranges.
    lat = (min, max); lon = [(min, max), ...], degrees, longitude in 0..360."""
    ll = node_latlon()
    ok = (ll[:, 0] >= lat[0]) & (ll[:, 0] <= lat[1])
    inlon = np.zeros(ll.shape[0], bool)
    for a, b in lon:
        inlon |= (ll[:, 1] >= a) & (ll[:, 1] <= b)
    return np.where(ok & inlon)[0]
