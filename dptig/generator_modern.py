"""Newer diffusion models for the modern-DM pilot (WORKLOG 2026-12-10): FLUX.1-schnell and SD 3.5 Large Turbo.

Same interface as SDGenerator (latent / seed_image / batch), so runner and GA are unchanged. Differences:
- latents are (1, 16, H/8, W/8) N(0, 1) tensors (flow matching: the initial noise is the search space);
- both models are guidance-distilled 4-step models: ONE setting for seed and mutants (no 3.5 / 1.4 switch);
- no concept adapter exists for these models; prompts are plain text;
- text encoders run on the CPU and each prompt is encoded once (cached): the search only changes latents.
Needs the `dptig-modern` conda env (diffusers 0.32, torch 2.5). sd config keys:
    kind: flux-schnell | sd35-turbo, base_model, size (512), steps (4), quant (flux: nf4 | int8 | none), batch_chunk
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from PIL import Image


class ModernGenerator:
    def __init__(self, sd_cfg: dict, device: torch.device):
        self.cfg, self.device, self.kind = sd_cfg, device, sd_cfg["kind"]
        self.dtype = torch.bfloat16
        self.size = int(sd_cfg.get("size", 512))
        self.steps = int(sd_cfg.get("steps", 4))
        self.chunk = sd_cfg.get("batch_chunk")
        self._emb: Dict[str, Tuple] = {}
        repo = sd_cfg["base_model"]
        if self.kind == "flux-schnell":
            from diffusers import FluxPipeline, FluxTransformer2DModel
            q = sd_cfg.get("quant", "nf4")
            qc = None
            if q in ("nf4", "int8"):
                from diffusers import BitsAndBytesConfig
                qc = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=self.dtype)
                      if q == "nf4" else BitsAndBytesConfig(load_in_8bit=True))
            tr = FluxTransformer2DModel.from_pretrained(repo, subfolder="transformer", quantization_config=qc,
                                                        torch_dtype=self.dtype)
            pipe = FluxPipeline.from_pretrained(repo, transformer=tr, torch_dtype=self.dtype)
            if qc is None:
                pipe.transformer.to(device)
            self._pack = FluxPipeline._pack_latents
        elif self.kind == "sd35-turbo":
            from diffusers import StableDiffusion3Pipeline
            pipe = StableDiffusion3Pipeline.from_pretrained(repo, torch_dtype=self.dtype)
            pipe.transformer.to(device)
            # the bf16 transformer (16 GB) leaves too little room to decode 25 latents at once (OOM, 2026-12-13):
            # decode one image at a time (same images, slightly slower)
            pipe.vae.enable_slicing()
        else:
            raise ValueError(f"unknown sd.kind {self.kind!r}")
        pipe.vae.to(device)          # text encoders stay on the CPU
        # diffusers derives the execution device from the first module of an unordered set of component names, which
        # can be a text encoder on the CPU: pin it to the GPU (dynamic subclass; a property cannot be set per instance)
        cls = type(pipe)
        pipe.__class__ = type(cls.__name__ + "OnDevice", (cls,), {"_execution_device": property(lambda _s: device)})
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe

    # ---- search space -------------------------------------------------------------------------------------------
    def latent(self, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)          # CPU generator: device-independent, as in SDGenerator
        return torch.randn((1, 16, self.size // 8, self.size // 8), generator=g).to(self.device, self.dtype)

    # ---- prompts ------------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def _embed(self, prompt: str):
        """Encode once per prompt. The text encoders live on the CPU and are moved to the GPU only for encoding
        (T5-XXL in bf16 on the CPU runs single-threaded: ~1 h per prompt). SD 3.5's bf16 transformer (16 GB) does
        not fit next to T5 (9.5 GB), so it is moved out meanwhile; FLUX's nf4 transformer (7 GB) stays."""
        if prompt not in self._emb:
            p = self.pipe
            tes = [m for m in (p.text_encoder, p.text_encoder_2, getattr(p, "text_encoder_3", None)) if m is not None]
            if self.kind == "sd35-turbo":
                p.transformer.to("cpu")
            torch.cuda.empty_cache()      # the cache left by a 25-image batch (~6 GB) must go before T5 moves in
            for m in tes:
                m.to(self.device)
            if self.kind == "flux-schnell":
                pe, pooled, _ = p.encode_prompt(prompt=prompt, prompt_2=None, device=self.device,
                                                num_images_per_prompt=1, max_sequence_length=256)
            else:
                pe, _, pooled, _ = p.encode_prompt(prompt=prompt, prompt_2=None, prompt_3=None,
                                                   device=self.device, num_images_per_prompt=1,
                                                   do_classifier_free_guidance=False, max_sequence_length=256)
            self._emb[prompt] = (pe.to(self.device, self.dtype).clone(), pooled.to(self.device, self.dtype).clone())
            for m in tes:
                m.to("cpu")
            if self.kind == "sd35-turbo":
                p.transformer.to(self.device)
            torch.cuda.empty_cache()
        return self._emb[prompt]

    # ---- generation ---------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def _call(self, prompt: str, latents: torch.Tensor) -> List[Image.Image]:
        pe, pooled = self._embed(prompt)
        n = latents.shape[0]
        kw = dict(prompt_embeds=pe.expand(n, -1, -1), pooled_prompt_embeds=pooled.expand(n, -1),
                  num_inference_steps=self.steps, guidance_scale=0.0, height=self.size, width=self.size)
        z = latents.to(self.device, self.dtype)
        if self.kind == "flux-schnell":
            z = self._pack(z, n, z.shape[1], z.shape[2], z.shape[3])
            return self.pipe(latents=z, max_sequence_length=256, **kw).images
        return self.pipe(latents=z, **kw).images

    def seed_image(self, prompt: str, latent: torch.Tensor) -> Image.Image:
        return self._call(prompt, latent)[0]

    def batch(self, prompt: str, latents: torch.Tensor) -> List[Image.Image]:
        step = self.chunk or latents.shape[0]
        out: List[Image.Image] = []
        for i in range(0, latents.shape[0], step):
            out += self._call(prompt, latents[i:i + step])
        return out
