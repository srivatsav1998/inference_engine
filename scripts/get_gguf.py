"""Places GPT-2 124M as an F32 GGUF file at bin/gpt2-f32.gguf.

    python scripts/get_gguf.py                  # expects llama.cpp next to this repo
    python scripts/get_gguf.py --llama-cpp DIR  # or set LLAMA_CPP_DIR
    python scripts/get_gguf.py --force          # overwrite an existing file

The conversion itself is llama.cpp's convert_hf_to_gguf.py, so the file matches what other
tools produce. The Hugging Face download is cached, and the llama.cpp checkout is not modified.

Workaround: the published model stores each layer's causal mask as a tensor
(h.N.attn.bias), which llama.cpp's GPT-2 converter currently fails to skip. They are removed
from a temporary copy before converting. (These are not the c_attn / c_proj biases.)
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_ID = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # pinned so the output is reproducible
WEIGHTS = "model.safetensors"
OTHER_FILES = ["config.json", "generation_config.json", "vocab.json", "merges.txt",
               "tokenizer.json", "tokenizer_config.json"]
MASK_SUFFIXES = (".attn.bias", ".attn.masked_bias")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llama-cpp",
                        default=os.environ.get("LLAMA_CPP_DIR", os.path.join(REPO_ROOT, "..", "llama.cpp")),
                        help="llama.cpp checkout (default: $LLAMA_CPP_DIR, else ../llama.cpp)")
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "bin", "gpt2-f32.gguf"), help="output path")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = parser.parse_args()

    out = os.path.abspath(args.out)
    if os.path.exists(out) and not args.force:
        print(f"{out} already exists (use --force to regenerate).")
        return

    converter = os.path.abspath(os.path.join(args.llama_cpp, "convert_hf_to_gguf.py"))
    if not os.path.isfile(converter):
        sys.exit(f"Error: {converter} not found; pass --llama-cpp or set LLAMA_CPP_DIR.")

    print(f"Fetching {MODEL_ID} (cached after the first run)...")
    snapshot = snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=OTHER_FILES + [WEIGHTS], token=False)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = os.path.join(tmp, "gpt2")
        os.makedirs(model_dir)
        for name in OTHER_FILES:
            shutil.copyfile(os.path.join(snapshot, name), os.path.join(model_dir, name))
        tensors = load_file(os.path.join(snapshot, WEIGHTS))
        kept = {k: v for k, v in tensors.items() if not k.endswith(MASK_SUFFIXES)}
        save_file(kept, os.path.join(model_dir, WEIGHTS), metadata={"format": "pt"})
        print(f"Removed {len(tensors) - len(kept)} causal-mask tensors; converting {len(kept)}...", flush=True)

        # Convert next to the destination, then rename, so a failed run leaves no partial file.
        partial = out + ".partial"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
        try:
            subprocess.run([sys.executable, converter, model_dir, "--outtype", "f32",
                            "--model-name", "gpt2", "--outfile", partial], env=env, check=True)
            os.replace(partial, out)
        finally:
            if os.path.exists(partial):
                os.remove(partial)

    print(f"Wrote {out} ({os.path.getsize(out) / (1024 ** 2):.0f} MB)")


if __name__ == "__main__":
    main()
