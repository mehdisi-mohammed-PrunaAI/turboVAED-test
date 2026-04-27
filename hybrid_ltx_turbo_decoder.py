"""
Décodeur hybride LTX (préfixe) + Turbo-VAED (suffixe).

Schéma par défaut (indices 0-based) :
  - ``conv_in``, ``mid_block``, ``up_blocks[0]``, ``up_blocks[1]``, ``up_blocks[2]`` : poids LTX
  - ``up_blocks[3]`` et la tête patch Turbo (``norm_up_*``, ``upsampler2d_*``, ``conv_out``) : Turbo-VAED

Prérequis pour que les tenseurs collent à la jonction :
  - Même ``latent_channels``, même ``block_out_channels`` (ordre profond → fin) et mêmes
    ``spatio_temporal_scaling`` / facteurs d'upscale sur la partie commune.
  - Config type ``configs/Turbo-VAED-LTX.json`` est calée sur LTX pour le student.

Sortie : identique au décodeur **Turbo** (pas au décodeur LTX seul : la fin LTX fait un
dé-patch différent). Pour un pipeline qui attend exactement la sortie LTX, il faudrait
soit n'utiliser que des blocs LTX en fin, soit adapter les dimensions.

Copie des poids :
  - ``share_weights=True`` : réutilise les sous-modules des décodeurs sources (un seul parent :
    ne plus utiliser les décodeurs d'origine comme conteneurs complets).
  - ``share_weights=False`` : ``deepcopy`` des morceaux (modèle autonome, plus lourd).
"""

from __future__ import annotations

import copy
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn


class HybridLTXTurboVAEDecoder3d(nn.Module):
    def __init__(
        self,
        ltx_decoder: nn.Module,
        turbo_decoder: nn.Module,
        ltx_up_blocks_end: int = 3,
        turbo_up_start: int = 3,
        share_weights: bool = False,
    ):
        super().__init__()
        if ltx_up_blocks_end != turbo_up_start:
            raise ValueError("ltx_up_blocks_end et turbo_up_start doivent être égaux (indice de coupure).")

        if isinstance(ltx_decoder, HybridLTXTurboVAEDecoder3d):
            raise TypeError(
                "Le 1er argument doit être le décodeur LTX d'origine (avec .up_blocks), pas un hybride. "
                "Tu as probablement déjà exécuté attach_hybrid_decoder : recharge le VAE avec "
                "AutoencoderKLLTXVideo.from_pretrained(...) ou garde une référence au "
                "LTXVideoDecoder3d avant remplacement."
            )
        if not hasattr(ltx_decoder, "up_blocks"):
            raise TypeError(
                f"ltx_decoder doit avoir l'attribut up_blocks (reçu {type(ltx_decoder).__name__})."
            )
        if not hasattr(turbo_decoder, "up_blocks"):
            raise TypeError(
                f"turbo_decoder doit avoir l'attribut up_blocks (reçu {type(turbo_decoder).__name__})."
            )

        if ltx_up_blocks_end > len(ltx_decoder.up_blocks):
            raise ValueError("Pas assez de up_blocks LTX.")
        if turbo_up_start >= len(turbo_decoder.up_blocks):
            raise ValueError("turbo_up_start hors plage pour Turbo.")

        self.patch_size = turbo_decoder.patch_size
        self.patch_size_t = turbo_decoder.patch_size_t
        self.ltx_up_blocks_end = ltx_up_blocks_end

        def take(src):
            return src if share_weights else copy.deepcopy(src)

        self.conv_in = take(ltx_decoder.conv_in)
        self.mid_block = take(ltx_decoder.mid_block)
        self.ltx_up_blocks = nn.ModuleList(
            [take(b) for b in ltx_decoder.up_blocks[:ltx_up_blocks_end]]
        )

        self.turbo_up_blocks = nn.ModuleList(
            [take(b) for b in turbo_decoder.up_blocks[turbo_up_start:]]
        )

        if turbo_decoder.patch_size >= 2:
            self.norm_up_1 = take(turbo_decoder.norm_up_1)
            self.upsampler2d_1 = take(turbo_decoder.upsampler2d_1)
        if turbo_decoder.patch_size >= 4:
            self.norm_up_2 = take(turbo_decoder.norm_up_2)
            self.upsampler2d_2 = take(turbo_decoder.upsampler2d_2)

        self.conv_act = take(turbo_decoder.conv_act)
        self.conv_out = take(turbo_decoder.conv_out)

        tsm = getattr(ltx_decoder, "timestep_scale_multiplier", None)
        self.timestep_scale_multiplier = tsm if share_weights else copy.deepcopy(tsm)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        feature_enabled: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        feature_backup = {}
        hidden_states = self.conv_in(hidden_states)

        if self.timestep_scale_multiplier is not None and temb is not None:
            temb = temb * self.timestep_scale_multiplier

        hidden_states = self.mid_block(hidden_states, temb)
        if feature_enabled:
            feature_backup["mid_block"] = hidden_states

        for i, up in enumerate(self.ltx_up_blocks):
            hidden_states = up(hidden_states, temb)
            if feature_enabled:
                feature_backup[f"ltx_up_{i}"] = hidden_states

        for j, up in enumerate(self.turbo_up_blocks):
            hidden_states = up(hidden_states, temb)
            if feature_enabled:
                feature_backup[f"turbo_up_{self.ltx_up_blocks_end + j}"] = hidden_states

        if self.patch_size >= 2:
            hidden_states = self.norm_up_1(hidden_states.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
            hidden_states = self.conv_act(hidden_states)
            out_t = []
            for t in range(hidden_states.shape[2]):
                out_t.append(self.upsampler2d_1(hidden_states[:, :, t, :, :]))
            hidden_states = torch.stack(out_t, dim=2)

        if self.patch_size >= 4:
            hidden_states = self.norm_up_2(hidden_states.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
            hidden_states = self.conv_act(hidden_states)
            hidden_states = self.upsampler2d_2(hidden_states)

        if self.patch_size == 1:
            raise NotImplementedError("Tête Turbo avec patch_size==1 non branchée dans ce hybride.")

        variance = hidden_states.pow(2).mean(1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + 1e-8)
        hidden_states = self.conv_act(hidden_states)
        hidden_states = self.conv_out(hidden_states)

        if feature_enabled:
            return hidden_states, feature_backup
        return hidden_states

    def decode(
        self,
        z: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        return_dict: bool = False,
        feature_enabled: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        """
        Alias de :meth:`forward` pour le code qui appelle ``decoder.decode(...)``.

        Le décodeur LTX / Turbo n'en définit normalement pas une ; seul
        ``AutoencoderKLLTXVideo.decode`` renvoie un ``DecoderOutput``. Préfère
        ``vae.decode(z)`` si tu veux la même API que Diffusers sur le VAE entier.
        """
        if return_dict:
            raise NotImplementedError(
                "Hybrid decoder.decode(return_dict=True) non supporté ; utilise vae.decode(z)."
            )
        return self.forward(z, temb, feature_enabled=feature_enabled)


def attach_hybrid_decoder(ltx_vae, turbo_vae, share_weights: bool = False) -> HybridLTXTurboVAEDecoder3d:
    """
    Remplace ``ltx_vae.decoder`` par un hybride construit à partir de
    ``ltx_vae.decoder`` et ``turbo_vae.decoder``.

    Attention : avec ``share_weights=True``, les sous-modules extraits ne sont plus
    référencés sous leurs anciens parents ; évite d'utiliser ``turbo_vae.decoder`` ensuite.
    """
    hybrid = HybridLTXTurboVAEDecoder3d(
        ltx_vae.decoder,
        turbo_vae.decoder,
        ltx_up_blocks_end=3,
        turbo_up_start=3,
        share_weights=share_weights,
    )
    ltx_vae.decoder = hybrid
    return hybrid
