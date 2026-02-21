import argparse
import os
import shutil
import zipfile


def zipdir(src_dir: str, zip_path: str) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(src_dir):
            for filename in files:
                full = os.path.join(root, filename)
                rel = os.path.relpath(full, src_dir)
                zf.write(full, rel)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant_model_dir", type=str, required=True, help="양자화 모델 폴더")
    ap.add_argument("--out_zip", type=str, default="submit.zip")
    args = ap.parse_args()

    staging = "submit_staging"
    if os.path.isdir(staging):
        shutil.rmtree(staging)
    os.makedirs(os.path.join(staging, "model"), exist_ok=True)

    shutil.copytree(args.quant_model_dir, os.path.join(staging, "model"), dirs_exist_ok=True)

    if os.path.isfile(args.out_zip):
        os.remove(args.out_zip)
    zipdir(staging, args.out_zip)

    shutil.rmtree(staging)
    print(f"[OK] Created {args.out_zip} with model/ = {args.quant_model_dir}")


if __name__ == "__main__":
    main()
