
# ─────────────────────────────────────────────────────────────────────────────
# Image captioning using BLIP (local, lightweight — no API key needed)
# Table → markdown string conversion
# ─────────────────────────────────────────────────────────────────────────────

import os
from typing import Optional

import torch
import pandas as pd
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

from config import CAPTION_MODEL


class ImageCaptioner:
    """
    Generates natural-language captions for images using BLIP.
    Runs locally — no HF API key required.

    Usage:
        captioner = ImageCaptioner()
        caption   = captioner.caption("chart.png")
    """

    def __init__(self):
        print(f"  🖼️   Loading BLIP captioner ({CAPTION_MODEL}) — local...")
        self.device    = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = BlipProcessor.from_pretrained(CAPTION_MODEL)
        self.model     = BlipForConditionalGeneration.from_pretrained(
            CAPTION_MODEL,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self.model.eval()
        print(f"  ✅   BLIP ready on {self.device}")

    def caption(self, image_path: str) -> str:
        """Generate a caption for a single image."""
        if not os.path.exists(image_path):
            return f"[Image not found: {os.path.basename(image_path)}]"
        try:
            image  = Image.open(image_path).convert("RGB")
            inputs = self.processor(image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=100,
                    num_beams=4,
                    early_stopping=True,
                )
            return self.processor.decode(output[0], skip_special_tokens=True).strip()
        except Exception as e:
            return f"[Caption error: {e}]"

    def caption_batch(self, image_paths: list[str]) -> list[str]:
        """Caption a list of images with progress output."""
        captions = []
        for i, path in enumerate(image_paths, 1):
            captions.append(self.caption(path))
            if i % 5 == 0:
                print(f"      Captioned {i}/{len(image_paths)}")
        return captions


def table_to_markdown(rows: list[list[str]]) -> Optional[str]:
    """
    Convert list-of-row-lists → markdown table string.
    First row is treated as the header.
    """
    if not rows:
        return None
    if len(rows) == 1:
        return " | ".join(rows[0])
    try:
        headers = rows[0]
        data    = rows[1:]
        ncols   = len(headers)
        data    = [r[:ncols] + [""] * max(0, ncols - len(r)) for r in data]
        df      = pd.DataFrame(data, columns=headers)
        return df.to_markdown(index=False)
    except Exception:
        return "\n".join([" | ".join(r) for r in rows])
