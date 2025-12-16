import os
import sys
# Add guided-diffusion to path so we can import the package
sys.path.append(os.path.join(os.path.dirname(__file__), "guided-diffusion"))

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
from guided_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
)

class DireComputer:
    def __init__(self, model_path, device, use_fp16=False):
        self.device = device
        self.model_path = model_path
        self.use_fp16 = use_fp16
        
        # Load Diffusion Model
        print(f"Loading diffusion model from {model_path}...")
        self.model, self.diffusion = self._create_model()
        self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.to(self.device)
        
        if self.use_fp16:
            self.model.convert_to_fp16()
            
        self.model.eval()
        print("Diffusion model loaded.")

    def _create_model(self):
        # Default arguments matching compute_dire.sh
        defaults = model_and_diffusion_defaults()
        args = defaults.copy()
        args.update({
            "attention_resolutions": "32,16,8",
            "class_cond": False,
            "diffusion_steps": 1000,
            "dropout": 0.1,
            "image_size": 256,
            "learn_sigma": True,
            "noise_schedule": "linear",
            "num_channels": 256,
            "num_head_channels": 64,
            "num_res_blocks": 2,
            "resblock_updown": True,
            "use_fp16": self.use_fp16,
            "use_scale_shift_norm": True,
            "timestep_respacing": "ddim20", # Important for speed
        })
        
        # use_ddim is not an arg for factory, it's used for sampling later
        # We don't add it to args here to avoid TypeError
        
        return create_model_and_diffusion(**args)

    def _reshape_image(self, imgs: torch.Tensor, image_size: int) -> torch.Tensor:
        if len(imgs.shape) == 3:
            imgs = imgs.unsqueeze(0)
        
        # Center Crop if needed (assuming input is already somewhat preprocessed or PIL)
        # But here we assume input tensor handling.
        
        if imgs.shape[2] != imgs.shape[3]:
             crop_func = transforms.CenterCrop(image_size)
             imgs = crop_func(imgs)
             
        if imgs.shape[2] != image_size:
            imgs = F.interpolate(imgs, size=(image_size, image_size), mode="bicubic")
            
        return imgs

    def compute_dire(self, img_tensor, debug=False):
        """
        img_tensor: (C, H, W) float tensor in range [0, 1]
        Returns: DIRE image tensor (C, H, W) in range [0, 1]
        """
        # Prepare input
        # Guided diffusion expects [-1, 1] range
        imgs = img_tensor.unsqueeze(0).to(self.device) # (1, C, H, W)
        imgs = self._reshape_image(imgs, 256)
        imgs = imgs * 2.0 - 1.0 # [0, 1] -> [-1, 1]
        
        batch_size = 1
        model_kwargs = {}
        
        # Reverse (Inversion)
        reverse_fn = self.diffusion.ddim_reverse_sample_loop
        latent = reverse_fn(
            self.model,
            (batch_size, 3, 256, 256),
            noise=imgs,
            clip_denoised=True,
            model_kwargs=model_kwargs,
            real_step=0, # Assuming default
            progress=False
        )
        
        # Sample (Reconstruction)
        sample_fn = self.diffusion.ddim_sample_loop # Always use ddim per compute_dire.sh
        recons = sample_fn(
            self.model,
            (batch_size, 3, 256, 256),
            noise=latent,
            clip_denoised=True,
            model_kwargs=model_kwargs,
            real_step=0,
            progress=False
        )
        
        # Verify Device and Stats
        print(f"[DEBUG] Diffusion Model Device: {next(self.model.parameters()).device}")
        print(f"[DEBUG] Input Image Tensor Device: {imgs.device}")
        print(f"[DEBUG] Recons Tensor Device: {recons.device}")
        print(f"[DEBUG] Recons Stats: min={recons.min().item():.4f}, max={recons.max().item():.4f}, mean={recons.mean().item():.4f}")
        
        # Compute Error
        # abs(x - x_hat)
        dire = torch.abs(imgs - recons)
        
        # Normalize DIRE for output [0, 1]
        # Since imgs/recons are [-1, 1], max diff is 2. 
        # So dire / 2.0 puts it in [0, 1]
        
        dire = dire / 2.0
        
        if debug:
            # Normalize recons from [-1, 1] to [0, 1] for visualization
            recons_out = (recons + 1.0) / 2.0
            return dire.squeeze(0).clamp(0, 1), recons_out.squeeze(0).clamp(0, 1)
            
        return dire.squeeze(0).clamp(0, 1)

