import json
import os
import sys
import time



# Comparaison décodeur LTX (teacher) vs Turbo-VAED (student distillé)
# Classes: `LTXVideoDecoder3d` / `AutoencoderKLLTXVideo` vs `TurboVAEDDecoder3d` / `AutoencoderKLTurboVAED`

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "train_vae" else os.getcwd()
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffusers_vae.src.diffusers.models.autoencoders import AutoencoderKLLTXVideo
from diffusers_vae.src.diffusers.models.autoencoders.autoencoder_kl_turbo_vaed import AutoencoderKLTurboVAED

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

CONFIG_PATH = os.path.join(REPO_ROOT, "configs", "Turbo-VAED-LTX.json")
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    turbo_cfg = json.load(f)


def psnr(a: torch.Tensor, b: torch.Tensor, data_range: float = 2.0) -> float:
    mse = torch.nn.functional.mse_loss(a.float(), b.float()).item()
    if mse <= 0:
        return float("inf")
    return 10.0 * torch.log10(torch.tensor((data_range**2) / mse)).item()


def decode_once(model, z, is_teacher: bool):
    with torch.no_grad():
        if is_teacher:
            return model.decode(z).sample
        return model.decode(z, return_dict=False)[0]


def bench_decode(model, z, is_teacher: bool, n_warmup: int = 3, n_iter: int = 20):
    model.eval()
    for _ in range(n_warmup):
        _ = decode_once(model, z, is_teacher)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        out = decode_once(model, z, is_teacher)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return out, elapsed / n_iter


print("Chargement VAE LTX (encode + decode teacher)...")
teacher = AutoencoderKLLTXVideo.from_pretrained(
    "Lightricks/LTX-Video", subfolder="vae", torch_dtype=dtype
).to(device)
teacher.eval()

print("Chargement Turbo-VAED (decoder seul, config LTX)...")
student = AutoencoderKLTurboVAED.from_config(turbo_cfg).to(device=device, dtype=dtype)
student.eval()
try:
    from huggingface_hub import hf_hub_download

    ckpt_path = hf_hub_download("hustvl/Turbo-VAED", "Turbo-VAED-LTX.pth")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    student.decoder.load_state_dict(ckpt, strict=False)
    print("Poids student:", ckpt_path)
except Exception as e:
    print("Téléchargement des poids impossible — MSE/PSNR non représentatif:", e)

# Charger output.mp4 (racine du repo ou répertoire courant)
from decord import VideoReader, cpu
from torchvision import transforms
from einops import rearrange

VIDEO_PATH = os.path.join(REPO_ROOT, "output.mp4")
if not os.path.isfile(VIDEO_PATH):
    VIDEO_PATH = os.path.join(os.getcwd(), "output.mp4")
if not os.path.isfile(VIDEO_PATH):
    raise FileNotFoundError(f"Vidéo introuvable : {VIDEO_PATH}")

_reader = VideoReader(VIDEO_PATH, ctx=cpu(0))
_frames = _reader.get_batch(list(range(len(_reader)))).asnumpy()
_video = torch.from_numpy(_frames).float()  # T H W C
_video = rearrange(_video, "t h w c -> t c h w")
# Le VAE LTX impose H,W multiples de spatial_compression_ratio (souvent 32 : patch 4 × 2³).
_s = int(teacher.spatial_compression_ratio)
_, _, _h, _w = _video.shape
if _h % _s != 0 or _w % _s != 0:
    _nh, _nw = (_h // _s) * _s, (_w // _s) * _s
    if _nh < _s or _nw < _s:
        raise ValueError(f"Résolution {_h}x{_w} trop petite pour un multiple de {_s}")
    _tf = transforms.Resize((_nh, _nw))
    _video = torch.stack([_tf(_video[t]) for t in range(_video.shape[0])], dim=0)
    print(f"Resize obligatoire pour le VAE : {_h}x{_w} -> {_nh}x{_nw} (multiple de {_s})")
else:
    print(f"Résolution native {_h}x{_w} (OK pour multiple de {_s}), pas de resize")

x = rearrange(_video, "t c h w -> 1 c t h w")
x = (x / 127.5 - 1.0).to(device=device, dtype=dtype)
print("Vidéo:", VIDEO_PATH, "| tenseur x:", tuple(x.shape))

with torch.no_grad():
    z = teacher.encode(x).latent_dist.mode()
print("Forme latent z:", tuple(z.shape), "(compression spatiale ×32, temporelle ×8)")


import torch
import torch.cuda.nvtx as nvtx

with torch.no_grad():
    y = teacher.decode(z)

def instrument_smart(model):
    # On nettoie avant tout
    for m in model.modules():
        m._forward_hooks.clear()
        m._forward_pre_hooks.clear()

    for name, module in model.named_modules():
        # Filtre de propreté
        if isinstance(module, (torch.nn.ModuleList, torch.nn.Sequential, torch.nn.Identity)):
            continue
        
        # On définit le label
        if name in ['mid_block', 'conv_in', 'conv_out'] or (name.startswith('up_blocks.') and name.count('.') == 1):
            label = f"⭐ {name.upper()}"
        elif 'resnets.' in name and name.endswith(tuple(str(i) for i in range(10))):
            label = f"  ┕ 📦 ResNet_{name.split('.')[-1]}"
        elif isinstance(module, (torch.nn.Conv3d, torch.nn.Conv2d)):
            label = f"      ⚙️ {name.split('.')[-1]}"
        else:
            continue

        # Utilisation de fonctions nommées plutôt que des lambdas pour éviter les fuites de scope
        def _pre_hook(mod, inputs, lbl=label):
            nvtx.range_push(lbl)

        def _post_hook(mod, inputs, output):
            nvtx.range_pop()

        module.register_forward_pre_hook(_pre_hook)
        module.register_forward_hook(_post_hook)

#instrument_smart(teacher.decoder)
teacher.decoder = torch.compile(teacher.decoder)
with torch.no_grad():
    y = teacher.decode(z)

# On peut aussi flaguer l'appel principal du décodeur
#instrument_smart(student.decoder, "FULL_DECODER_INFERENCE")

# On ajoute un marqueur global pour bien isoler la passe de profilage dans Nsight
print("Profilage en cours...")
nvtx.range_push("PROFILING_SESSION")
with torch.no_grad():
    y = teacher.decode(z)
nvtx.range_pop()
print("Terminé !")
