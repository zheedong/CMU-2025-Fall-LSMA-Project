import torch
from torch import nn
from einops import rearrange
from transformers import CLIPVisionModel, CLIPImageProcessor


def get_vision_encoder(name="vggt", device=None, dtype=None):
    if name == "vggt":
        from model.vggt.models.vggt import VGGT
        
        device = "cuda" if torch.cuda.is_available() else "cpu" if device is None else device
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16 if dtype is None else dtype

        model = VGGT.from_pretrained("facebook/VGGT-1B").to(device)
        return model

    elif name == "clip":
        # Load HF CLIP vision encoder only
        device = "cuda" if torch.cuda.is_available() else "cpu" if device is None else device
        dtype = torch.float32 if dtype is None else dtype

        vision_encoder = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14")
        processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")

        vision_encoder.to(device=device, dtype=dtype)
        return (vision_encoder, processor)

    else:
        raise ValueError(f"Unknown vision encoder: {name}")


class VisionEncoderWrapper(nn.Module):
    def __init__(self, vision_encoder_name="vggt", device=None, dtype=None):
        super().__init__()
        self.vision_encoder_name = vision_encoder_name

        enc = get_vision_encoder(vision_encoder_name, device, dtype)

        if vision_encoder_name == "clip":
            self.vision_encoder, self.processor = enc  # tuple unpack
        else:
            self.vision_encoder = enc
            self.processor = None  # not used

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or torch.float32

    def forward(self, x: torch.Tensor, return_features: bool = True):
        """
        x: [B, S, 3, H, W] or [B, 3, H, W]
        return: [B, S, seq_len, D]
        """
        # Normalize shape to [B, S, 3, H, W]
        if x.dim() == 4:
            x = rearrange(x, "b c h w -> b 1 c h w")  
        assert x.dim() == 5, "Input must have shape [B, S, 3, H, W]"

        if self.vision_encoder_name == "vggt":
            return self.vision_encoder(x, return_features=return_features)

        elif self.vision_encoder_name == "clip":
            b, s, c, h, w = x.shape

            # Flatten batch for CLIP processor: [B*S, 3, H, W]
            x_flat = rearrange(x, "b s c h w -> (b s) c h w")

            processed = self.processor(images=x_flat, return_tensors="pt")
            pixel_values = processed["pixel_values"].to(self.device, dtype=self.dtype)

            out = self.vision_encoder(pixel_values=pixel_values)
            feats = out.last_hidden_state  # [B*S, seq_len, D]

            # restore [B, S, seq_len, D]
            feats = rearrange(feats, "(b s) l d -> b s l d", b=b, s=s)

            return feats

        else:
            raise ValueError(f"Unknown vision encoder: {self.vision_encoder_name}")