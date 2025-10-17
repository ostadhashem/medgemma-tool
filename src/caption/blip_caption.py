from typing import List
from pathlib import Path
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

def caption_folder(folder: str, blip_repo: str, device: str = "cuda") -> List[str]:
    folder_p = Path(folder)
    if not folder_p.exists():
        return []

    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp", "*.tif", "*.tiff"):
        images += list(folder_p.rglob(ext))
    images = sorted(images)
    if not images:
        return []

    processor = BlipProcessor.from_pretrained(blip_repo)
    model = BlipForConditionalGeneration.from_pretrained(blip_repo).to(device if torch.cuda.is_available() and device=="cuda" else "cpu")
    model.eval()

    caps: List[str] = []
    for p in images:
        try:
            raw = Image.open(p).convert("RGB")
            inputs = processor(raw, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=48)
            text = processor.decode(out[0], skip_special_tokens=True)
            caps.append(text)
        except Exception as e:
            caps.append(f"[caption_error:{p.name}] {e}")
    return caps
