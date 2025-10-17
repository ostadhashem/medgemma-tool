import os, json, argparse, pathlib, sys
from typing import List
from dataclasses import dataclass
import yaml

from .prompting import build_prompt
from ..caption.blip_caption import caption_folder
from ..utils.medgemma import load_medgemma, generate_medgemma

@dataclass
class Config:
    medgemma_repo: str
    blip_repo: str
    load_4bit: bool
    device: str
    k_captions: int
    out_dir: str
    last_run: str

def load_cfg(path="config/default.yaml") -> Config:
    with open(path, "r") as f:
        y = yaml.safe_load(f)
    return Config(
        medgemma_repo=y["models"]["medgemma_repo"],
        blip_repo=y["models"]["blip_repo"],
        load_4bit=bool(y["runtime"]["load_4bit"]),
        device=y["runtime"]["device"],
        k_captions=int(y["runtime"]["k_captions"]),
        out_dir=y["io"]["out_dir"],
        last_run=y["io"]["last_run"],
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--question", required=True)
    ap.add_argument("--image-folder", default=None, help="Folder of images to caption (optional if --captions-file provided)")
    ap.add_argument("--captions-file", default=None, help="JSON file with a list of caption strings (skip BLIP)")
    ap.add_argument("--out", required=True, help="Output JSON file")
    ap.add_argument("--k", type=int, default=None, help="use top-K captions (overrides config)")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    if args.k is not None:
        cfg.k_captions = args.k

    # Collect captions
    captions: List[str] = []
    if args.captions_file:
        captions = json.loads(pathlib.Path(args.captions_file).read_text())
    elif args.image_folder:
        captions = caption_folder(folder=args.image_folder, blip_repo=cfg.blip_repo, device=cfg.device)
    else:
        print("Either --image-folder or --captions-file must be provided.", file=sys.stderr)
        sys.exit(2)

    if not captions:
        print("No captions found. Provide images or a captions JSON.", file=sys.stderr)
        sys.exit(3)

    # Top-K truncation
    captions = captions[: max(1, cfg.k_captions)]

    # Build prompt and run MedGemma
    prompt = build_prompt(question=args.question, captions=captions)
    tokenizer, model = load_medgemma(cfg.medgemma_repo, device=cfg.device, load_4bit=cfg.load_4bit or bool(int(os.environ.get("LOAD_4BIT", "0"))))
    answer = generate_medgemma(model, tokenizer, prompt, device=cfg.device)

    # Write outputs
    pathlib.Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    out_path = pathlib.Path(args.out)
    payload = {"question": args.question, "captions": captions, "answer": answer.strip(), "model": cfg.medgemma_repo, "k_used": cfg.k_captions}
    out_path.write_text(json.dumps(payload, indent=2))

    # last_run summary
    last = {"records_seen": len(captions), "repo": cfg.medgemma_repo, "device": cfg.device, "load_4bit": cfg.load_4bit}
    pathlib.Path(cfg.last_run).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(cfg.last_run).write_text(json.dumps(last, indent=2))

    print(f"[OK] wrote {out_path} and {cfg.last_run}")
    smoke_jsonl = pathlib.Path("artifacts/answer/smoke.jsonl")
    with open(smoke_jsonl, "w") as f:
        f.write(json.dumps(payload) + "\n")

if __name__ == "__main__":
    main()
