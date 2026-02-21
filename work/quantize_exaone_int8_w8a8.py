import argparse
import json
import os
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier


def load_calib_jsonl(path: str, tokenizer, max_len: int, limit: int) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            obj = json.loads(line)
            text = obj["text"]
            toks = tokenizer(
                text,
                padding=False,
                truncation=True,
                max_length=max_len,
                add_special_tokens=True,
            )
            rows.append(toks)
    return rows


def fallback_prompts() -> List[str]:
    return [
        "다음 문장을 한 문단으로 요약해줘: 딥러닝 모델 경량화는 ...",
        "다음 질문에 단계적으로 답해줘: FP8과 INT8 양자화의 차이는?",
        "다음 한국어 문장을 더 자연스럽게 다듬어줘: 나는 오늘 달리기를 했다.",
        "다음 코드의 시간복잡도를 설명해줘: for i in range(n): for j in range(n): ...",
    ]


def build_fallback_dataset(tokenizer, max_len: int, num_samples: int) -> List[Dict]:
    prompts = fallback_prompts()
    rows: List[Dict] = []
    for i in range(num_samples):
        text = prompts[i % len(prompts)]
        toks = tokenizer(
            text,
            padding=False,
            truncation=True,
            max_length=max_len,
            add_special_tokens=True,
        )
        rows.append(toks)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id_or_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--calib_jsonl", type=str, default="", help="로컬 캘리브레이션 jsonl(권장)")
    ap.add_argument("--num_calib", type=int, default=512)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16"])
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

    if args.calib_jsonl and os.path.isfile(args.calib_jsonl):
        dataset = load_calib_jsonl(args.calib_jsonl, tokenizer, args.max_len, args.num_calib)
        print(f"[INFO] Loaded calibration set from {args.calib_jsonl}: {len(dataset)} samples")
    else:
        dataset = build_fallback_dataset(tokenizer, args.max_len, args.num_calib)
        print(f"[WARN] calib_jsonl not provided. Using fallback prompts: {len(dataset)} samples")

    recipe = [
        SmoothQuantModifier(smoothing_strength=0.8),
        GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"]),
    ]

    oneshot(
        model=model,
        dataset=dataset,
        recipe=recipe,
        max_seq_length=args.max_len,
        num_calibration_samples=len(dataset),
    )

    model.save_pretrained(args.out_dir, save_compressed=True)
    tokenizer.save_pretrained(args.out_dir)

    print(f"[OK] Saved INT8(W8A8) model to: {args.out_dir}")


if __name__ == "__main__":
    main()
