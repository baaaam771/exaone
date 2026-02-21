import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model_id_or_path",
        type=str,
        required=True,
        help="EXAONE-4.0-1.2B 로컬 경로 또는 HuggingFace model id",
    )
    ap.add_argument("--out_dir", type=str, required=True, help="저장 폴더")
    ap.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "bf16", "fp16"],
        help="로딩 dtype",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    torch_dtype = "auto"
    if args.dtype == "bf16":
        torch_dtype = torch.bfloat16
    elif args.dtype == "fp16":
        torch_dtype = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id_or_path,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_id_or_path, use_fast=True)

    recipe = QuantizationModifier(
        targets="Linear",
        scheme="FP8_DYNAMIC",
        ignore=["lm_head"],
    )
    oneshot(model=model, recipe=recipe)

    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)

    print(f"[OK] Saved FP8(W8A8) model to: {args.out_dir}")


if __name__ == "__main__":
    main()
