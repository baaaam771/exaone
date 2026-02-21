# EXAONE 경량화 스크립트

공유해주신 대화 내용을 기반으로 EXAONE용 오프라인 양자화/제출 패킹 스크립트를 추가했습니다.

## 파일
- `quantize_exaone_fp8.py`: FP8(W8A8) 동적 양자화
- `quantize_exaone_int8_w8a8.py`: INT8(W8A8) 양자화(SmoothQuant + GPTQ)
- `pack_submit.py`: `submit.zip`에 `model/` 구조로 패킹

## 빠른 사용 예시
```bash
pip install llmcompressor transformers safetensors accelerate

python quantize_exaone_fp8.py \
  --model_id_or_path ./base_model \
  --out_dir ./EXAONE-4.0-1.2B-FP8-Dynamic \
  --dtype bf16

python quantize_exaone_int8_w8a8.py \
  --model_id_or_path ./base_model \
  --out_dir ./EXAONE-4.0-1.2B-W8A8-Dynamic \
  --calib_jsonl ./calib.jsonl \
  --num_calib 512 \
  --max_len 2048 \
  --dtype bf16

python pack_submit.py \
  --quant_model_dir ./EXAONE-4.0-1.2B-FP8-Dynamic \
  --out_zip submit.zip
```
