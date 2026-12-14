"""DINOv2 state reader: a pretrained vision-only encoder fine-tuned with the same recipe as the VLM readers (LoRA rank 16
on the attention of every layer, a two-layer regression head, same data / loss / augmentation / steps), to separate what
the VLM brings from what any large pretrained image encoder brings.
Input: uint8 frames (B, H, W, 3) of any size (single CarRacing frames, or the games' frames side by side), resized on
the GPU to `size` (W, H; multiples of the 14-pixel patch), ImageNet-normalised. Output of the encoder: [CLS token, mean
of the patch tokens] of the last layer -> head (Linear 2*hidden -> 256, SiLU, Linear -> n_out).
"""
import os

import numpy as np

DINO = "facebook/dinov2-base"
# every layer's self-attention (transformers >= 5: attention.{q,k,v,o}_proj; older: attention.attention.{query,key,value}
# and attention.output.dense)
LORA_RE = r".*layer\.\d+\.attention\.((attention\.)?(query|key|value)|output\.dense|[qkvo]_proj)$"


class DINOReader:
    def __init__(self, dev, n_out, size=(224, 224), repo=DINO, lora_r=16, train=True, random_init=None):
        import torch
        import torch.nn as nn
        from transformers import Dinov2Config, Dinov2Model
        self.torch, self.dev, self.repo = torch, dev, repo
        self.size = (int(size[0]) // 14 * 14, int(size[1]) // 14 * 14)
        # control for pretraining (DINO_RANDOM_INIT=1): the same DINOv2-base architecture with random weights, all of them
        # trained (LoRA on frozen random weights would leave nothing useful to adapt); everything else unchanged
        self.random_init = (os.environ.get("DINO_RANDOM_INIT") == "1") if random_init is None else random_init
        # its pretrained counterpart (DINO_FULL_FT=1): the pretrained weights, all of them trained the same way (no LoRA),
        # so that only the initialisation differs from the random-init control
        self.full_ft = os.environ.get("DINO_FULL_FT") == "1" and not self.random_init
        if os.environ.get("DINO_FULL_FT") == "1" and self.random_init:
            raise ValueError("DINO_FULL_FT=1 and DINO_RANDOM_INIT=1 exclude each other")
        # frozen control (DINO_FROZEN=1): the pretrained encoder unchanged (no LoRA, no update), only the head trained, as
        # with frozen pretrained features; everything else as the LoRA reader (same lr, epochs, batch, data)
        self.frozen = os.environ.get("DINO_FROZEN") == "1"
        if self.frozen and (self.random_init or self.full_ft or os.environ.get("DINO_FULL_FT") == "1"):
            raise ValueError("DINO_FROZEN=1 excludes DINO_RANDOM_INIT=1 and DINO_FULL_FT=1")
        if self.random_init and train:
            torch.manual_seed(int(os.environ.get("DINO_INIT_SEED", "0")))
            base = Dinov2Model(Dinov2Config.from_pretrained(repo)).to(dev)
        else:
            base = Dinov2Model.from_pretrained(repo).to(dev)
        if (self.random_init or self.full_ft) and train:
            self.model = base                                  # full training, every parameter requires grad
        elif self.frozen and train:
            self.model = base.requires_grad_(False).eval()     # frozen encoder: no trainable parameter
        elif train:
            from peft import LoraConfig, get_peft_model
            self.model = get_peft_model(base, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                                                         target_modules=LORA_RE))
        else:
            self.model = base
        hid = base.config.hidden_size
        self.head = nn.Sequential(nn.Linear(2 * hid, 256), nn.SiLU(), nn.Linear(256, n_out)).to(dev).float()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        self.dt = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32

    def forward(self, frames):
        T = self.torch
        x = T.as_tensor(np.asarray(frames), device=self.dev).permute(0, 3, 1, 2).float() / 255.0
        x = T.nn.functional.interpolate(x, size=(self.size[1], self.size[0]), mode="bicubic", align_corners=False)
        x = ((x.clamp(0, 1) - self.mean) / self.std)
        with T.autocast("cuda", dtype=self.dt, enabled=self.dev != "cpu" and str(self.dev) != "cpu"), \
                T.set_grad_enabled(T.is_grad_enabled() and not self.frozen):     # frozen encoder: no graph through it
            h = self.model(pixel_values=x).last_hidden_state                  # (B, 1 + patches, hidden)
        h = h.float()
        return self.head(T.cat([h[:, 0], h[:, 1:].mean(1)], 1))

    def params(self, lr, lr_head):
        enc = [p for p in self.model.parameters() if p.requires_grad]          # empty for the frozen control
        return ([{"params": enc, "lr": lr}] if enc else []) + [{"params": self.head.parameters(), "lr": lr_head}]

    def train_mode(self, on):
        self.model.train(on and not self.frozen); self.head.train(on)

    def save(self, d):
        if self.frozen:                                       # the encoder is the unchanged pretrained one: a marker only
            open(os.path.join(d, "frozen_encoder.txt"), "w").write(self.repo + "\n")
        else:
            self.model.save_pretrained(os.path.join(d, "full" if (self.random_init or self.full_ft) else "adapter"))
        self.torch.save(self.head.state_dict(), os.path.join(d, "head.pt"))

    def load(self, d):
        if os.path.isdir(os.path.join(d, "full")):            # random init or full fine-tuning: the whole trained encoder
            from transformers import Dinov2Model
            self.model = Dinov2Model.from_pretrained(os.path.join(d, "full")).to(self.dev).eval()
        elif os.path.exists(os.path.join(d, "frozen_encoder.txt")):   # frozen control: the pretrained encoder as loaded
            self.model = self.model.eval()
        else:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, os.path.join(d, "adapter")).to(self.dev).eval()
        self.head.load_state_dict(self.torch.load(os.path.join(d, "head.pt"), map_location=self.dev)); self.head.eval()
