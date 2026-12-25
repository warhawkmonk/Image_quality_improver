"""Shared PyTorch model definitions, registry, and inference utilities for the Streamlit app."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
import json
import math
import os
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
REF_CACHE_PATH = os.path.join(PROJECT_ROOT, "model", "refsr_v1", "cache_RGB_hr128_n202.npy")
TEST_JSON_PATH = os.path.join(PROJECT_ROOT, "image_folder", "image_dict_0.json")
RESULTS_5EP_PATH = os.path.join(PROJECT_ROOT, "model", "compare_5ep", "results.json")
RESULTS_8EP_PATH = os.path.join(PROJECT_ROOT, "model", "compare_8ep", "results.json")


def get_device() -> torch.device:
    # Streamlit inference is strictly forced to CPU.
    return torch.device("cpu")


def get_device_label() -> str:
    return "CPU"


# ---------------------------------------------------------------------------
# Model Definitions (matching training notebooks and checkpoints)
# ---------------------------------------------------------------------------
class DenoiseCNN(nn.Module):
    """Residual DnCNN-style grayscale denoiser (1x scale)."""

    def __init__(self, in_channels: int = 1, channels: int = 64, num_layers: int = 7):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(num_layers - 2):
            layers.extend(
                [
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                ]
            )
        layers.append(nn.Conv2d(channels, in_channels, kernel_size=3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - self.net(x)


class SuperResCNN(nn.Module):
    """VDSR-style residual super-resolution CNN (RGB, arbitrary spatial size)."""

    def __init__(self, in_channels: int = 3, channels: int = 64, num_layers: int = 10):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(num_layers - 2):
            layers.extend(
                [
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                ]
            )
        layers.append(nn.Conv2d(channels, in_channels, kernel_size=3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


def straight_through_topk(probs: torch.Tensor, k: int, dim: int = -1) -> torch.Tensor:
    k = min(k, probs.size(dim))
    idx = probs.topk(k, dim=dim).indices
    mask = torch.zeros_like(probs).scatter_(dim, idx, 1.0)
    hard = probs * mask
    hard = hard / hard.sum(dim=dim, keepdim=True).clamp_min(1e-8)
    return hard + (probs - probs.detach())


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class PatchKeyEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, key_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, key_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(key_dim, key_dim, kernel_size=3, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class RefSRNet(nn.Module):
    """Differentiable reference-guided super-resolution network."""

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 16,
        key_dim: int = 64,
        val_ch: int = 16,
        base_ch: int = 64,
        top_m_refs: int = 3,
        top_j_patches: int = 4,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.key_dim = key_dim
        self.val_ch = val_ch
        self.top_m_refs = top_m_refs
        self.top_j_patches = top_j_patches

        self.key_encoder = PatchKeyEncoder(in_channels, key_dim)
        self.img_q_proj = nn.Linear(key_dim * 2, key_dim)
        self.img_k_proj = nn.Linear(key_dim * 2, key_dim)
        self.patch_q_proj = nn.Linear(key_dim, key_dim)
        self.patch_k_proj = nn.Linear(key_dim, key_dim)

        self.ref_val_net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, val_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.input_head = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(base_ch),
        )
        self.gate_net = nn.Sequential(
            nn.Conv2d(base_ch + val_ch + 1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(base_ch + val_ch, base_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(base_ch),
            ResBlock(base_ch),
            ResBlock(base_ch),
            ResBlock(base_ch),
            nn.Conv2d(base_ch, in_channels, kernel_size=3, padding=1),
        )

    def _global_desc(self, fm: torch.Tensor) -> torch.Tensor:
        return torch.cat([fm.mean((-2, -1)), fm.amax((-2, -1))], dim=-1)

    def _pad(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        h, w = x.shape[-2:]
        p = self.patch_size
        ph = (p - h % p) % p
        pw = (p - w % p) % p
        return (F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x), h, w

    def forward(
        self,
        x_up: torch.Tensor,
        refs: torch.Tensor,
        tau: float = 0.3,
        return_debug: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        B, K, C, Hr, Wr = refs.shape
        p = self.patch_size
        x_pad, oh, ow = self._pad(x_up)
        _, _, Hp, Wp = x_pad.shape
        rf, _, _ = self._pad(refs.reshape(B * K, C, Hr, Wr))
        _, _, Hrp, Wrp = rf.shape

        q_map = self.key_encoder(x_pad)
        rk_all = self.key_encoder(rf)
        q_img = F.normalize(self.img_q_proj(self._global_desc(q_map)), dim=-1)
        k_img = F.normalize(self.img_k_proj(self._global_desc(rk_all)).view(B, K, self.key_dim), dim=-1)
        img_probs = F.softmax(
            (torch.einsum("bd,bkd->bk", q_img, k_img) * math.sqrt(self.key_dim)) / max(tau, 1e-4),
            dim=-1,
        )

        M = min(self.top_m_refs, K)
        img_st = straight_through_topk(img_probs, M, -1)
        top_m_idx = img_probs.topk(M, -1).indices
        top_m_w = img_st.gather(1, top_m_idx)

        sel_refs = rf.view(B, K, C, Hrp, Wrp).gather(
            1, top_m_idx.view(B, M, 1, 1, 1).expand(-1, -1, C, Hrp, Wrp)
        )
        rgh, rgw = rk_all.shape[-2:]
        P_ref = rgh * rgw
        sel_k = rk_all.view(B, K, self.key_dim, P_ref).gather(
            1, top_m_idx.view(B, M, 1, 1).expand(-1, -1, self.key_dim, P_ref)
        )

        qp = F.normalize(self.patch_q_proj(q_map.flatten(2).transpose(1, 2)), dim=-1)
        kp = F.normalize(
            self.patch_k_proj(sel_k.permute(0, 1, 3, 2).reshape(B, M * P_ref, self.key_dim)),
            dim=-1,
        )
        sim = torch.bmm(qp, kp.transpose(1, 2))
        bias = (
            torch.log(top_m_w.clamp_min(1e-6))
            .unsqueeze(-1)
            .expand(-1, -1, P_ref)
            .reshape(B, 1, M * P_ref)
        )
        pw = straight_through_topk(
            F.softmax((sim * math.sqrt(self.key_dim) + 0.5 * bias) / max(tau, 1e-4), dim=-1),
            min(self.top_j_patches, M * P_ref),
            -1,
        )

        srf = sel_refs.view(B * M, C, Hrp, Wrp)
        svm = self.ref_val_net(srf - F.avg_pool2d(srf, kernel_size=5, stride=1, padding=2))
        vp = F.unfold(svm, p, stride=p).transpose(1, 2).contiguous().view(B, M * P_ref, self.val_ch * p * p)
        rf_out = F.fold(torch.bmm(pw, vp).transpose(1, 2).contiguous(), (Hp, Wp), p, stride=p)

        qgh, qgw = Hp // p, Wp // p
        sm = F.interpolate(sim.amax(-1).view(B, 1, qgh, qgw), (Hp, Wp), mode="nearest")
        bf = self.input_head(x_pad)
        gate = self.gate_net(torch.cat([bf, rf_out, sm], dim=1))
        sr = (x_pad + self.fuse(torch.cat([bf, gate * rf_out], dim=1)))[..., :oh, :ow]

        if return_debug:
            return sr, {
                "img_probs": img_probs.detach().cpu(),
                "top_m_idx": top_m_idx.detach().cpu(),
                "patch_weights": pw.detach().cpu(),
                "gate": gate[..., :oh, :ow].detach().cpu(),
            }
        return sr


class UNetResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        )
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class DeblurUNet(nn.Module):
    """Multi-scale residual U-Net for heavy blur removal and sharpening (RGB, 1x scale)."""

    def __init__(self, in_channels: int = 3, base_ch: int = 32):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.enc1 = nn.Sequential(UNetResBlock(in_channels, c1), UNetResBlock(c1, c1))
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.enc2 = nn.Sequential(UNetResBlock(c2, c2), UNetResBlock(c2, c2))
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.enc3 = nn.Sequential(UNetResBlock(c3, c3), UNetResBlock(c3, c3))
        self.down3 = nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1)

        self.bottleneck = nn.Sequential(UNetResBlock(c4, c4), UNetResBlock(c4, c4))

        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = nn.Sequential(UNetResBlock(c4 + c3, c3), UNetResBlock(c3, c3))
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = nn.Sequential(UNetResBlock(c3 + c2, c2), UNetResBlock(c2, c2))
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = nn.Sequential(UNetResBlock(c2 + c1, c1), UNetResBlock(c1, c1))
        self.out_conv = nn.Conv2d(c1, in_channels, kernel_size=3, padding=1)

    def _pad8(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        h, w = x.shape[-2:]
        ph = (8 - h % 8) % 8
        pw = (8 - w % 8) % 8
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        return x, h, w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp, oh, ow = self._pad8(x)
        e1 = self.enc1(xp)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bottleneck(self.down3(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return (xp + self.out_conv(d1))[..., :oh, :ow]


def compute_detail_deficit_mask(x_up: torch.Tensor, hole_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Estimate [0, 1] mask of regions needing generative fill (flat/blurry/missing areas)."""
    gray = 0.299 * x_up[:, 0:1] + 0.587 * x_up[:, 1:2] + 0.114 * x_up[:, 2:3]
    smooth = F.avg_pool2d(gray, kernel_size=7, stride=1, padding=3)
    hf_energy = F.avg_pool2d((gray - smooth).abs(), kernel_size=7, stride=1, padding=3)
    scale = hf_energy.flatten(1).quantile(0.85, dim=1).view(-1, 1, 1, 1).clamp_min(1e-3)
    deficit = (1.0 - (hf_energy / scale)).clamp(0.0, 1.0)
    if hole_mask is not None:
        deficit = torch.maximum(deficit, hole_mask)
    return deficit


class GenFillResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        )
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class GenFillKeyEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, key_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, key_dim, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(key_dim, key_dim, 3, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RefGenFillNet(nn.Module):
    """Reference-guided generative fill & detail synthesis U-Net (matching image_ref_genfill_4k.ipynb)."""

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 16,
        key_dim: int = 64,
        val_ch: int = 16,
        base_ch: int = 32,
        top_m_refs: int = 3,
        top_j_patches: int = 4,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.key_dim = key_dim
        self.val_ch = val_ch
        self.top_m_refs = top_m_refs
        self.top_j_patches = top_j_patches

        self.key_encoder = GenFillKeyEncoder(in_channels, key_dim)
        self.img_q_proj = nn.Linear(key_dim * 2, key_dim)
        self.img_k_proj = nn.Linear(key_dim * 2, key_dim)
        self.patch_q_proj = nn.Linear(key_dim, key_dim)
        self.patch_k_proj = nn.Linear(key_dim, key_dim)

        self.ref_val_net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, val_ch, 3, padding=1), nn.GELU(),
        )

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.enc1 = nn.Sequential(GenFillResBlock(in_channels + 1, c1), GenFillResBlock(c1, c1))
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = nn.Sequential(GenFillResBlock(c2, c2), GenFillResBlock(c2, c2))
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.bottleneck = nn.Sequential(GenFillResBlock(c3, c3), GenFillResBlock(c3, c3))

        self.gate_half = nn.Sequential(
            nn.Conv2d(c2 + val_ch + 2, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 1, 3, padding=1), nn.Sigmoid(),
        )
        self.gate_full = nn.Sequential(
            nn.Conv2d(c1 + val_ch + 2, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 1, 3, padding=1), nn.Sigmoid(),
        )
        self.ref_proj_half = nn.Conv2d(val_ch, c2, 1)
        self.ref_proj_full = nn.Conv2d(val_ch, c1, 1)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = nn.Sequential(GenFillResBlock(c3 + c2, c2), GenFillResBlock(c2, c2))
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = nn.Sequential(GenFillResBlock(c2 + c1, c1), GenFillResBlock(c1, c1))
        self.out_conv = nn.Conv2d(c1, in_channels, 3, padding=1)

    def _global_desc(self, fm: torch.Tensor) -> torch.Tensor:
        return torch.cat([fm.mean((-2, -1)), fm.amax((-2, -1))], dim=-1)

    def _pad_mult(self, x: torch.Tensor, mult: int) -> tuple[torch.Tensor, int, int]:
        h, w = x.shape[-2:]
        ph = (mult - h % mult) % mult
        pw = (mult - w % mult) % mult
        return (F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x), h, w

    def _select_ref_texture(self, x_pad: torch.Tensor, refs: torch.Tensor, tau: float):
        B, K, C, Hr, Wr = refs.shape
        p = self.patch_size
        _, _, Hp, Wp = x_pad.shape
        rf, _, _ = self._pad_mult(refs.reshape(B * K, C, Hr, Wr), p)
        _, _, Hrp, Wrp = rf.shape

        q_map = self.key_encoder(x_pad)
        rk_all = self.key_encoder(rf)

        q_img = F.normalize(self.img_q_proj(self._global_desc(q_map)), dim=-1)
        k_img = F.normalize(self.img_k_proj(self._global_desc(rk_all)).view(B, K, self.key_dim), dim=-1)
        img_probs = F.softmax(
            (torch.einsum("bd,bkd->bk", q_img, k_img) * math.sqrt(self.key_dim)) / max(tau, 1e-4),
            dim=-1,
        )

        M = min(self.top_m_refs, K)
        img_st = straight_through_topk(img_probs, M, -1)
        top_m_idx = img_probs.topk(M, -1).indices
        top_m_w = img_st.gather(1, top_m_idx)

        sel_refs = rf.view(B, K, C, Hrp, Wrp).gather(
            1, top_m_idx.view(B, M, 1, 1, 1).expand(-1, -1, C, Hrp, Wrp)
        )
        rgh, rgw = rk_all.shape[-2:]
        P_ref = rgh * rgw
        sel_k = rk_all.view(B, K, self.key_dim, P_ref).gather(
            1, top_m_idx.view(B, M, 1, 1).expand(-1, -1, self.key_dim, P_ref)
        )

        qp = F.normalize(self.patch_q_proj(q_map.flatten(2).transpose(1, 2)), dim=-1)
        kp = F.normalize(
            self.patch_k_proj(sel_k.permute(0, 1, 3, 2).reshape(B, M * P_ref, self.key_dim)),
            dim=-1,
        )
        sim = torch.bmm(qp, kp.transpose(1, 2))
        bias = (
            torch.log(top_m_w.clamp_min(1e-6))
            .unsqueeze(-1)
            .expand(-1, -1, P_ref)
            .reshape(B, 1, M * P_ref)
        )
        pw = straight_through_topk(
            F.softmax((sim * math.sqrt(self.key_dim) + 0.5 * bias) / max(tau, 1e-4), dim=-1),
            min(self.top_j_patches, M * P_ref),
            -1,
        )

        srf = sel_refs.view(B * M, C, Hrp, Wrp)
        srf_hf = srf - F.avg_pool2d(srf, kernel_size=5, stride=1, padding=2)
        svm = self.ref_val_net(srf_hf)

        vp = F.unfold(svm, p, stride=p).transpose(1, 2).contiguous().view(B, M * P_ref, self.val_ch * p * p)
        ref_tex = F.fold(torch.bmm(pw, vp).transpose(1, 2).contiguous(), (Hp, Wp), p, stride=p)

        qgh, qgw = Hp // p, Wp // p
        sim_map = F.interpolate(sim.amax(-1).view(B, 1, qgh, qgw), (Hp, Wp), mode="nearest")
        return ref_tex, sim_map, img_probs, top_m_idx, pw

    def forward(
        self,
        x_in: torch.Tensor,
        refs: torch.Tensor,
        fill_mask: torch.Tensor | None = None,
        tau: float = 0.3,
        fill_strength: float = 1.0,
        return_debug: bool = False,
    ):
        if fill_mask is None:
            fill_mask = compute_detail_deficit_mask(x_in)

        x_pad, oh, ow = self._pad_mult(x_in, self.patch_size)
        m_pad, _, _ = self._pad_mult(fill_mask, self.patch_size)

        ref_tex, sim_map, img_probs, top_m_idx, pw = self._select_ref_texture(x_pad, refs, tau)

        e1 = self.enc1(torch.cat([x_pad, m_pad], dim=1))
        e2 = self.enc2(self.down1(e1))
        b = self.bottleneck(self.down2(e2))

        ref_h = F.interpolate(ref_tex, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        sim_h = F.interpolate(sim_map, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        m_h = F.interpolate(m_pad, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        g_h = self.gate_half(torch.cat([e2, ref_h, sim_h, m_h], dim=1))
        e2_filled = e2 + fill_strength * g_h * self.ref_proj_half(ref_h)

        d2 = self.dec2(torch.cat([self.up2(b), e2_filled], dim=1))

        g_f = self.gate_full(torch.cat([e1, ref_tex, sim_map, m_pad], dim=1))
        e1_filled = e1 + fill_strength * g_f * self.ref_proj_full(ref_tex)

        d1 = self.dec1(torch.cat([self.up1(d2), e1_filled], dim=1))
        out = (x_pad + self.out_conv(d1))[..., :oh, :ow]

        if return_debug:
            return out, {
                "img_probs": img_probs.detach().cpu(),
                "top_m_idx": top_m_idx.detach().cpu(),
                "patch_weights": pw.detach().cpu(),
                "gate": g_f[..., :oh, :ow].detach().cpu(),
                "gate_full": g_f[..., :oh, :ow].detach().cpu(),
                "gate_half": g_h.detach().cpu(),
                "fill_mask": fill_mask.detach().cpu(),
            }
        return out


# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    arch: str  # "deblur", "sr", "refsr", or "denoise"
    rel_path: str
    scale: int
    color_mode: str  # "RGB" or "L"
    best_for: str
    summary: str
    default_tau: float = 0.3

    @property
    def full_path(self) -> str:
        return os.path.join(PROJECT_ROOT, self.rel_path)


ALL_MODEL_SPECS: list[ModelSpec] = [
    ModelSpec(
        id="ref_genfill_8ep",
        label="RefGenFillNet — 8 ep (External-Ref Generative Fill, RGB 2x)",
        arch="ref_genfill",
        rel_path=os.path.join("model", "ref_genfill_v1", "ref_genfill_best.pth"),
        scale=2,
        color_mode="RGB",
        best_for="Blur/noise/missing-detail generative fill using OTHER reference images",
        summary="8 epochs, 1.32M params. 23.31 dB val (MAE 10.13) on blur+noise+masked holes with external refs.",
    ),
    ModelSpec(
        id="deblur_unet",
        label="DeblurUNet — 8 ep (Heavy Blur Restoration, RGB 1x)",
        arch="deblur",
        rel_path=os.path.join("model", "deblur_v1", "deblur_unet.pth"),
        scale=1,
        color_mode="RGB",
        best_for="Heavily blurred / out-of-focus photos (sharp detail recovery)",
        summary="8 epochs, 4.74M params. Multi-scale U-Net (+3.26 dB s=2.5 / +3.11 dB s=4.0 val).",
    ),
    ModelSpec(
        id="refsr_noisy_8ep",
        label="RefSRNet — 8 ep (Noisy 2x + Reference Patches)",
        arch="refsr",
        rel_path=os.path.join("model", "compare_8ep", "refsr_noisy_8ep.pth"),
        scale=2,
        color_mode="RGB",
        best_for="Noisy / degraded small images (highest quality 2x)",
        summary="8 epochs, 566K params. 25.99 dB noisy val (+2.37) / 29.56 dB test (+3.50). Gate 0.24, ent 1.08/1.79.",
    ),
    ModelSpec(
        id="sr_clean_8ep",
        label="SuperResCNN — 8 ep (Clean 2x)",
        arch="sr",
        rel_path=os.path.join("model", "compare_8ep", "sr_clean_8ep.pth"),
        scale=2,
        color_mode="RGB",
        best_for="Clean, sharp small images (fastest & best clean 2x)",
        summary="8 epochs, 299K params. 27.32 dB clean val (+2.24) / 31.74 dB test (+2.84).",
    ),
    ModelSpec(
        id="sr_noisy_8ep",
        label="SuperResCNN — 8 ep (Noisy 2x)",
        arch="sr",
        rel_path=os.path.join("model", "compare_8ep", "sr_noisy_8ep.pth"),
        scale=2,
        color_mode="RGB",
        best_for="Noisy small images without reference lookup (~2x faster)",
        summary="8 epochs, 299K params. 25.80 dB noisy val (+2.18) / 29.32 dB test (+3.25).",
    ),
    ModelSpec(
        id="denoiser_cnn",
        label="DenoiseCNN — 8 ep (Grayscale Impulse Denoiser, 1x)",
        arch="denoise",
        rel_path=os.path.join("model", "cnn_v1", "denoiser_cnn.pth"),
        scale=1,
        color_mode="L",
        best_for="Heavy impulse / salt-and-pepper noise removal (grayscale, same size)",
        summary="8 epochs, 186K params. 35.26 dB impulse-noise val (+5.97, MAE 1.69).",
    ),
    ModelSpec(
        id="refsr_noisy_5ep",
        label="RefSRNet — 5 ep (Noisy 2x, archive)",
        arch="refsr",
        rel_path=os.path.join("model", "compare_5ep", "refsr_noisy_5ep.pth"),
        scale=2,
        color_mode="RGB",
        best_for="Historical 5-epoch comparison",
        summary="5 epochs, 566K params. 25.91 dB noisy val / 29.45 dB noisy test.",
    ),
    ModelSpec(
        id="sr_clean_5ep",
        label="SuperResCNN — 5 ep (Clean 2x, archive)",
        arch="sr",
        rel_path=os.path.join("model", "compare_5ep", "sr_clean_5ep.pth"),
        scale=2,
        color_mode="RGB",
        best_for="Historical 5-epoch comparison",
        summary="5 epochs, 299K params. 27.19 dB clean val / 31.53 dB clean test.",
    ),
    ModelSpec(
        id="sr_noisy_5ep",
        label="SuperResCNN — 5 ep (Noisy 2x, archive)",
        arch="sr",
        rel_path=os.path.join("model", "compare_5ep", "sr_noisy_5ep.pth"),
        scale=2,
        color_mode="RGB",
        best_for="Historical 5-epoch comparison",
        summary="5 epochs, 299K params. 25.72 dB noisy val / 29.05 dB noisy test.",
    ),
]


def get_available_models() -> list[ModelSpec]:
    return [spec for spec in ALL_MODEL_SPECS if os.path.isfile(spec.full_path)]


def load_model(spec: ModelSpec, device: torch.device | None = None) -> tuple[nn.Module, dict[str, Any]]:
    device = device or get_device()
    ckpt = torch.load(spec.full_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    if spec.arch == "sr":
        model: nn.Module = SuperResCNN(
            in_channels=int(ckpt.get("in_channels", 3)) if isinstance(ckpt, dict) else 3,
            channels=int(ckpt.get("channels", 64)) if isinstance(ckpt, dict) else 64,
            num_layers=int(ckpt.get("num_layers", 10)) if isinstance(ckpt, dict) else 10,
        )
    elif spec.arch == "refsr":
        model = RefSRNet(
            in_channels=int(ckpt.get("in_channels", 3)) if isinstance(ckpt, dict) else 3,
            patch_size=int(ckpt.get("patch_size", 16)) if isinstance(ckpt, dict) else 16,
            key_dim=int(ckpt.get("key_dim", 64)) if isinstance(ckpt, dict) else 64,
            val_ch=int(ckpt.get("val_ch", 16)) if isinstance(ckpt, dict) else 16,
            base_ch=int(ckpt.get("base_ch", 64)) if isinstance(ckpt, dict) else 64,
            top_m_refs=int(ckpt.get("top_m_refs", 3)) if isinstance(ckpt, dict) else 3,
            top_j_patches=int(ckpt.get("top_j_patches", 4)) if isinstance(ckpt, dict) else 4,
        )
    elif spec.arch == "denoise":
        model = DenoiseCNN(
            in_channels=int(ckpt.get("in_channels", 1)) if isinstance(ckpt, dict) else 1,
            channels=int(ckpt.get("channels", 64)) if isinstance(ckpt, dict) else 64,
            num_layers=int(ckpt.get("num_layers", 7)) if isinstance(ckpt, dict) else 7,
        )
    elif spec.arch == "deblur":
        model = DeblurUNet(
            in_channels=int(ckpt.get("in_channels", 3)) if isinstance(ckpt, dict) else 3,
            base_ch=int(ckpt.get("base_ch", 32)) if isinstance(ckpt, dict) else 32,
        )
    elif spec.arch == "ref_genfill":
        model = RefGenFillNet(
            in_channels=int(ckpt.get("in_channels", 3)) if isinstance(ckpt, dict) else 3,
            patch_size=int(ckpt.get("patch_size", 16)) if isinstance(ckpt, dict) else 16,
            key_dim=int(ckpt.get("key_dim", 64)) if isinstance(ckpt, dict) else 64,
            val_ch=int(ckpt.get("val_ch", 16)) if isinstance(ckpt, dict) else 16,
            base_ch=int(ckpt.get("base_ch", 32)) if isinstance(ckpt, dict) else 32,
            top_m_refs=int(ckpt.get("top_m_refs", 3)) if isinstance(ckpt, dict) else 3,
            top_j_patches=int(ckpt.get("top_j_patches", 4)) if isinstance(ckpt, dict) else 4,
        )
    else:
        raise ValueError(f"Unsupported architecture: {spec.arch}")

    model.load_state_dict(state)
    model.to(device).eval()

    meta: dict[str, Any] = {
        "params": sum(p.numel() for p in model.parameters()),
        "tau": float(ckpt.get("tau", spec.default_tau)) if isinstance(ckpt, dict) else spec.default_tau,
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "val_psnr": ckpt.get("val_psnr") if isinstance(ckpt, dict) else None,
    }
    return model, meta


# ---------------------------------------------------------------------------
# Sample Images & Reference Pool
# ---------------------------------------------------------------------------
def _make_synthetic_image(size: int, kind: int, seed: int = 0) -> Image.Image:
    """Generate an original procedural RGB test/reference image (no third-party copyrights)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / max(1, size - 1)
    rng = np.random.default_rng(seed + kind * 97)
    c1 = rng.uniform(0.15, 0.9, size=3)
    c2 = rng.uniform(0.15, 0.9, size=3)

    if kind % 4 == 0:
        # Geometric skyline / crisp edges
        img = np.zeros((size, size, 3), dtype=np.float32)
        img[..., 0] = 0.25 + 0.55 * (1.0 - yy)
        img[..., 1] = 0.45 + 0.40 * (1.0 - yy)
        img[..., 2] = 0.78 + 0.18 * (1.0 - yy)
        for bx in range(0, size, max(8, size // 8)):
            bw = int(rng.integers(max(6, size // 12), max(8, size // 5)))
            bh = int(rng.integers(size // 4, int(size * 0.8)))
            shade = float(rng.uniform(0.15, 0.45))
            img[size - bh :, bx : min(size, bx + bw)] = shade
            for wy in range(size - bh + 4, size - 4, 8):
                for wx in range(bx + 3, min(size - 3, bx + bw - 3), 7):
                    if rng.random() > 0.35:
                        img[wy : wy + 4, wx : wx + 3] = [0.95, 0.86, 0.55]
    elif kind % 4 == 1:
        # Multi-frequency sinusoidal texture + diagonal stripes
        freq = float(rng.uniform(5.0, 12.0))
        wave = 0.5 + 0.5 * np.sin(2.0 * math.pi * (freq * xx + 0.5 * freq * yy))
        stripe = 0.5 + 0.5 * np.cos(2.0 * math.pi * (freq * 0.7 * yy - freq * 0.4 * xx))
        mix = 0.55 * wave + 0.45 * stripe
        img = mix[..., None] * c1 + (1.0 - mix[..., None]) * c2
    elif kind % 4 == 2:
        # Radial rings + soft vignette
        cx, cy = float(rng.uniform(0.35, 0.65)), float(rng.uniform(0.35, 0.65))
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        rings = 0.5 + 0.5 * np.cos(2.0 * math.pi * r * float(rng.uniform(6.0, 14.0)))
        grad = np.clip(1.0 - r * 1.1, 0.0, 1.0)
        img = (0.65 * rings + 0.35 * grad)[..., None] * c1 + (1.0 - rings[..., None]) * c2 * 0.8
    else:
        # Soft checkerboard / brick grid with shading
        cell = max(6, size // int(rng.integers(8, 16)))
        gx = (np.arange(size) // cell)[None, :]
        gy = (np.arange(size) // cell)[:, None]
        board = ((gx + gy) % 2).astype(np.float32)
        shade = 0.35 + 0.65 * (1.0 - 0.5 * yy - 0.3 * xx)
        img = (board[..., None] * c1 + (1.0 - board[..., None]) * c2) * shade[..., None]

    u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def load_sample_images(limit: int = 8) -> dict[str, Image.Image]:
    """Load unseen samples from local image_dict_0.json, or generate synthetic test samples."""
    samples: dict[str, Image.Image] = {}
    if os.path.isfile(TEST_JSON_PATH):
        with open(TEST_JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for idx, (key, b64) in enumerate(data.items()):
            if idx >= limit:
                break
            raw = base64.b64decode(b64)
            samples[f"image_dict_0[{key}]"] = Image.open(BytesIO(raw)).convert("RGB")
        if samples:
            return samples

    names = ["synthetic_skyline", "synthetic_waves", "synthetic_rings", "synthetic_grid"]
    for i, name in enumerate(names[: max(1, limit)]):
        samples[name] = _make_synthetic_image(size=256, kind=i, seed=42)
    return samples


def sample_dataset_refs(k: int = 6, seed: int = 42, ref_size: int = 128) -> tuple[torch.Tensor, list[Image.Image]]:
    """Sample K reference crops from the local cache, or generate procedural synthetic references."""
    if os.path.isfile(REF_CACHE_PATH):
        pool = np.load(REF_CACHE_PATH, mmap_mode="r")
        rng = np.random.default_rng(seed)
        idxs = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        arr = np.array(pool[idxs], copy=True)
        pil_refs = [Image.fromarray(arr[i]).convert("RGB").resize((ref_size, ref_size), Image.BICUBIC) for i in range(len(arr))]
    else:
        pil_refs = [_make_synthetic_image(size=ref_size, kind=i, seed=seed) for i in range(k)]

    np_refs = np.stack([np.array(im, dtype=np.float32) / 255.0 for im in pil_refs], axis=0)
    tensor = torch.from_numpy(np_refs).permute(0, 3, 1, 2).unsqueeze(0)  # (1, K, 3, H, W)
    return tensor, pil_refs


def prepare_custom_refs(images: list[Image.Image], ref_size: int = 128) -> tuple[torch.Tensor, list[Image.Image]]:
    pil_refs: list[Image.Image] = []
    for im in images:
        rgb = im.convert("RGB")
        w, h = rgb.size
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        crop = rgb.crop((left, top, left + s, top + s)).resize((ref_size, ref_size), Image.BICUBIC)
        pil_refs.append(crop)
    np_refs = np.stack([np.array(im, dtype=np.float32) / 255.0 for im in pil_refs], axis=0)
    tensor = torch.from_numpy(np_refs).permute(0, 3, 1, 2).unsqueeze(0)
    return tensor, pil_refs


def load_5ep_results() -> dict[str, Any] | None:
    if not os.path.isfile(RESULTS_5EP_PATH):
        return None
    with open(RESULTS_5EP_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_8ep_results() -> dict[str, Any] | None:
    if not os.path.isfile(RESULTS_8EP_PATH):
        return None
    with open(RESULTS_8EP_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Tensor / Metric / Tiling Utilities
# ---------------------------------------------------------------------------
def pil_to_tensor(img: Image.Image, mode: str = "RGB") -> torch.Tensor:
    converted = img.convert(mode)
    arr = np.array(converted, dtype=np.float32) / 255.0
    if mode == "L":
        return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)


def tensor_to_pil(t: torch.Tensor, mode: str = "RGB") -> Image.Image:
    x = t.detach().clamp(0.0, 1.0)[0].cpu().numpy()
    if mode == "L":
        u8 = np.clip(x[0] * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(u8, mode="L")
    u8 = np.clip(np.transpose(x * 255.0, (1, 2, 0)), 0, 255).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def compute_metrics(pred: Image.Image, target: Image.Image) -> tuple[float, float]:
    a = np.array(pred.convert("RGB"), dtype=np.float64)
    b = np.array(target.convert("RGB"), dtype=np.float64)
    diff = a - b
    mae = float(np.abs(diff).mean())
    mse = float((diff ** 2).mean())
    psnr = float("inf") if mse == 0.0 else 20.0 * math.log10(255.0 / math.sqrt(mse))
    return psnr, mae


def apply_gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    k1d = k1d / k1d.sum()
    c = x.shape[1]
    kh = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    y = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    y = F.conv2d(y, kh, groups=c)
    y = F.pad(y, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(y, kv, groups=c)


def degrade_tensor(
    hr: torch.Tensor,
    scale: int = 2,
    blur_sigma: float = 0.0,
    gauss_std: float = 0.0,
    sparse_ratio: float = 0.0,
    sparse_scale: float = 40.0 / 255.0,
    seed: int = 42,
) -> torch.Tensor:
    gen = torch.Generator(device=hr.device).manual_seed(seed)
    x = apply_gaussian_blur(hr, blur_sigma) if blur_sigma > 0 else hr.clone()
    low = (
        F.interpolate(x, scale_factor=1.0 / scale, mode="bicubic", align_corners=False, antialias=True)
        if scale > 1
        else x
    )
    if gauss_std > 0:
        low = low + torch.randn(low.shape, generator=gen, device=low.device, dtype=low.dtype) * gauss_std
    if sparse_ratio > 0:
        mask = torch.rand(low.shape, generator=gen, device=low.device, dtype=low.dtype) < sparse_ratio
        noise = (torch.rand(low.shape, generator=gen, device=low.device, dtype=low.dtype) * 2.0 - 1.0) * sparse_scale
        low = low + mask * noise
    low = low.clamp(0.0, 1.0)
    if scale > 1:
        return F.interpolate(low, size=hr.shape[-2:], mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    return low


def _run_tiled(
    model: nn.Module,
    x_up: torch.Tensor,
    tile: int = 128,
    overlap: int = 16,
    refs: torch.Tensor | None = None,
    tau: float = 0.3,
    fill_mask: torch.Tensor | None = None,
    fill_strength: float = 1.0,
) -> tuple[torch.Tensor, dict[str, Any] | None]:
    _, _, H, W = x_up.shape
    is_genfill = isinstance(model, RefGenFillNet)
    if H <= tile and W <= tile:
        if refs is not None:
            if is_genfill:
                return model(x_up, refs, fill_mask=fill_mask, tau=tau, fill_strength=fill_strength, return_debug=True)
            return model(x_up, refs, tau=tau, return_debug=True)
        return model(x_up), None

    tile_h = min(tile, H)
    tile_w = min(tile, W)
    stride_h = max(1, tile_h - overlap)
    stride_w = max(1, tile_w - overlap)

    wy = torch.hann_window(tile_h, periodic=False, device=x_up.device, dtype=x_up.dtype).clamp_min(1e-3)
    wx = torch.hann_window(tile_w, periodic=False, device=x_up.device, dtype=x_up.dtype).clamp_min(1e-3)
    win = (wy[:, None] * wx[None, :]).view(1, 1, tile_h, tile_w)

    ys = list(range(0, max(1, H - tile_h + 1), stride_h))
    xs = list(range(0, max(1, W - tile_w + 1), stride_w))
    if ys[-1] + tile_h < H:
        ys.append(H - tile_h)
    if xs[-1] + tile_w < W:
        xs.append(W - tile_w)

    out = torch.zeros_like(x_up)
    weight = torch.zeros((1, 1, H, W), device=x_up.device, dtype=x_up.dtype)
    prob_sum: torch.Tensor | None = None
    gate_sum = 0.0
    used_sum = 0.0
    tiles_count = 0

    for y in ys:
        for x in xs:
            patch = x_up[:, :, y : y + tile_h, x : x + tile_w]
            if refs is not None:
                if is_genfill:
                    m_patch = fill_mask[:, :, y : y + tile_h, x : x + tile_w] if fill_mask is not None else None
                    pred, dbg = model(
                        patch, refs, fill_mask=m_patch, tau=tau, fill_strength=fill_strength, return_debug=True
                    )
                else:
                    pred, dbg = model(patch, refs, tau=tau, return_debug=True)
                p = dbg["img_probs"]
                prob_sum = p.clone() if prob_sum is None else (prob_sum + p)
                gate_sum += float(dbg["gate"].mean().item())
                used_sum += float((dbg["patch_weights"].sum(1) > 0).float().sum(-1).mean().item())
            else:
                pred = model(patch)
            out[:, :, y : y + tile_h, x : x + tile_w] += pred * win
            weight[:, :, y : y + tile_h, x : x + tile_w] += win
            tiles_count += 1

    merged = (out / weight.clamp_min(1e-6)).clamp(0.0, 1.0)
    agg_dbg: dict[str, Any] | None = None
    if refs is not None and prob_sum is not None and tiles_count > 0:
        avg_probs = prob_sum / tiles_count
        agg_dbg = {
            "img_probs": avg_probs,
            "avg_gate": gate_sum / tiles_count,
            "avg_used_patches": used_sum / tiles_count,
            "tiles": tiles_count,
        }
    return merged, agg_dbg


def run_enhancement(
    model: nn.Module,
    spec: ModelSpec,
    input_img: Image.Image,
    *,
    simulate: bool = False,
    blur_sigma: float = 0.0,
    gauss_std: float = 0.0,
    sparse_ratio: float = 0.0,
    sparse_scale: float = 40.0 / 255.0,
    use_tiling: bool = True,
    tile_size: int = 128,
    overlap: int = 16,
    refs_tensor: torch.Tensor | None = None,
    tau: float = 0.3,
    fill_strength: float = 1.0,
    genfill_center_hole: bool = False,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run one model on an input image and return PIL images, timing, and diagnostics."""
    device = device or get_device()
    rgb_src = input_img.convert("RGB")
    gt_img: Image.Image | None = None

    if simulate:
        if spec.scale > 1:
            w, h = rgb_src.size
            nw, nh = (w // spec.scale) * spec.scale, (h // spec.scale) * spec.scale
            rgb_src = rgb_src.crop((0, 0, max(spec.scale, nw), max(spec.scale, nh)))
        gt_img = rgb_src
        src_t = pil_to_tensor(rgb_src, mode=spec.color_mode)
        x_in = degrade_tensor(
            src_t,
            scale=spec.scale,
            blur_sigma=blur_sigma,
            gauss_std=gauss_std,
            sparse_ratio=sparse_ratio,
            sparse_scale=sparse_scale,
            seed=seed,
        )
    else:
        src_t = pil_to_tensor(rgb_src, mode=spec.color_mode)
        if spec.scale > 1:
            H, W = src_t.shape[-2:]
            x_in = F.interpolate(
                src_t, size=(H * spec.scale, W * spec.scale), mode="bicubic", align_corners=False
            ).clamp(0.0, 1.0)
        else:
            x_in = src_t.clamp(0.0, 1.0)

    fill_mask_t: torch.Tensor | None = None
    if spec.arch == "ref_genfill":
        hole_t: torch.Tensor | None = None
        if genfill_center_hole:
            _, _, H_in, W_in = x_in.shape
            hole_t = torch.zeros((1, 1, H_in, W_in), dtype=x_in.dtype)
            y0, y1 = int(H_in * 0.35), int(H_in * 0.65)
            x0, x1 = int(W_in * 0.35), int(W_in * 0.65)
            hole_t[:, :, y0:y1, x0:x1] = 1.0
            smooth_bg = apply_gaussian_blur(x_in, sigma=6.0)
            x_in = (x_in * (1.0 - hole_t) + smooth_bg * hole_t).clamp(0.0, 1.0)
        fill_mask_t = compute_detail_deficit_mask(x_in, hole_mask=hole_t)

    baseline_img = tensor_to_pil(x_in, mode=spec.color_mode).convert("RGB")
    x_dev = x_in.to(device)
    needs_refs = spec.arch in ("refsr", "ref_genfill")
    refs_dev = refs_tensor.to(device) if (needs_refs and refs_tensor is not None) else None
    mask_dev = fill_mask_t.to(device) if (spec.arch == "ref_genfill" and fill_mask_t is not None) else None

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        if use_tiling:
            pred_t, dbg = _run_tiled(
                model,
                x_dev,
                tile=tile_size,
                overlap=overlap,
                refs=refs_dev,
                tau=tau,
                fill_mask=mask_dev,
                fill_strength=fill_strength,
            )
        else:
            if refs_dev is not None:
                if spec.arch == "ref_genfill":
                    pred_t, raw_dbg = model(
                        x_dev, refs_dev, fill_mask=mask_dev, tau=tau, fill_strength=fill_strength, return_debug=True
                    )
                else:
                    pred_t, raw_dbg = model(x_dev, refs_dev, tau=tau, return_debug=True)
                dbg = {
                    "img_probs": raw_dbg["img_probs"],
                    "avg_gate": float(raw_dbg["gate"].mean().item()),
                    "avg_used_patches": float((raw_dbg["patch_weights"].sum(1) > 0).float().sum(-1).mean().item()),
                    "tiles": 1,
                }
            else:
                pred_t = model(x_dev)
                dbg = None
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    out_img = tensor_to_pil(pred_t, mode=spec.color_mode).convert("RGB")

    # Compute entropy for RefSR diagnostics
    if dbg is not None and "img_probs" in dbg:
        p = dbg["img_probs"][0].clamp_min(1e-8)
        dbg["entropy"] = float((-(p * p.log()).sum()).item())
        dbg["max_entropy"] = math.log(max(1, len(p)))

    result: dict[str, Any] = {
        "baseline": baseline_img,
        "output": out_img,
        "gt": gt_img,
        "elapsed_ms": elapsed_ms,
        "debug": dbg,
    }
    if gt_img is not None:
        cmp_gt = gt_img.convert(spec.color_mode).convert("RGB")
        base_psnr, base_mae = compute_metrics(baseline_img, cmp_gt)
        out_psnr, out_mae = compute_metrics(out_img, cmp_gt)
        result.update(
            {
                "base_psnr": base_psnr,
                "base_mae": base_mae,
                "out_psnr": out_psnr,
                "out_mae": out_mae,
                "psnr_gain": out_psnr - base_psnr,
            }
        )
    return result
