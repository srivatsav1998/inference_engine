import argparse
import json
import os
import struct
import numpy as np

# ---------------------------------------------------------------------------
# GGUF constants (F32 writer)
# ---------------------------------------------------------------------------
GGUF_MAGIC = 0x46554747  # "GGUF" LE
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# ggml_type enum
GGML_TYPE_F32 = 0

# Metadata value types
META_UINT32 = 4
META_F32 = 6
META_STRING = 8
META_BOOL = 7
META_UINT64 = 10
META_INT64 = 11
META_F64 = 12


def _write_u64(buf, v):
    buf += struct.pack("<Q", v)
    return buf


def _write_u32(buf, v):
    buf += struct.pack("<I", v)
    return buf


def _write_f32(buf, v):
    buf += struct.pack("<f", v)
    return buf


def _write_str(buf, s):
    encoded = s.encode("utf-8")
    buf = _write_u64(buf, len(encoded))
    buf += encoded
    return buf


def _gguf_align(x, align=GGUF_ALIGNMENT):
    return (x + align - 1) & ~(align - 1)


def build_gpt2_schema():
    """Generates the tensor layout and byte offsets for GPT-2 124M."""
    schema = {}
    current_byte_offset = 0

    def add_tensor(name, shape):
        nonlocal current_byte_offset
        num_elements = int(np.prod(shape))
        byte_size = num_elements * 4  # float32 = 4 bytes
        schema[name] = {
            "byte_offset": current_byte_offset,
            "shape": list(shape)
        }
        current_byte_offset += byte_size

    # Token and positional embeddings
    add_tensor("wte.weight", [50257, 768])
    add_tensor("wpe.weight", [1024, 768])

    # 12 Transformer Blocks
    for i in range(12):
        prefix = f"h.{i}."
        add_tensor(f"{prefix}ln_1.weight", [768])
        add_tensor(f"{prefix}ln_1.bias", [768])
        add_tensor(f"{prefix}attn.c_attn.weight", [768, 2304])
        add_tensor(f"{prefix}attn.c_attn.bias", [2304])
        add_tensor(f"{prefix}attn.c_proj.weight", [768, 768])
        add_tensor(f"{prefix}attn.c_proj.bias", [768])
        add_tensor(f"{prefix}ln_2.weight", [768])
        add_tensor(f"{prefix}ln_2.bias", [768])
        add_tensor(f"{prefix}mlp.c_fc.weight", [768, 3072])
        add_tensor(f"{prefix}mlp.c_fc.bias", [3072])
        add_tensor(f"{prefix}mlp.c_proj.weight", [3072, 768])
        add_tensor(f"{prefix}mlp.c_proj.bias", [768])

    # Final LayerNorm
    add_tensor("ln_f.weight", [768])
    add_tensor("ln_f.bias", [768])

    return schema, current_byte_offset


def generate_synthetic_weights(out_dir, seed=42, varied_affine=False):
    """
    Generates deterministic, non-zero synthetic weights for the GPT-2 124M architecture.
    Runs in < 1 second with ZERO network requests.

    By default biases are 0 and LayerNorm weights 1, which cannot reveal a dropped or mixed-up
    bias / LayerNorm tensor. varied_affine=True gives each of them distinct random values.

    Writes gpt2-f32.gguf (read by the engine) and the same values as model_weights.bin +
    model_offsets.json (read by scripts/record_goldens.py).
    """
    os.makedirs(out_dir, exist_ok=True)
    schema, total_bytes = build_gpt2_schema()
    total_elements = total_bytes // 4

    print(f"Generating deterministic synthetic weights ({total_bytes / (1024*1024):.2f} MB)...")
    rng = np.random.default_rng(seed)
    buffer = np.zeros(total_elements, dtype=np.float32)

    # Initialize weights with standard transformer scale
    for name, meta in schema.items():
        start = meta["byte_offset"] // 4
        count = int(np.prod(meta["shape"]))

        if "ln" in name and "weight" in name:
            # LayerNorm weights initialized to 1.0
            buffer[start : start + count] = rng.normal(1.0, 0.2, count) if varied_affine else 1.0
        elif "bias" in name:
            # Biases initialized to 0.0
            buffer[start : start + count] = rng.normal(0.0, 0.05, count) if varied_affine else 0.0
        else:
            # Linear & embedding projections initialized with small standard normal
            buffer[start : start + count] = rng.normal(0.0, 0.02, count).astype(np.float32)

    bin_path = os.path.join(out_dir, "model_weights.bin")
    json_path = os.path.join(out_dir, "model_offsets.json")

    print(f"Writing binary weights to: {bin_path}")
    buffer.tofile(bin_path)

    print(f"Writing schema JSON to: {json_path}")
    with open(json_path, "w") as f:
        json.dump(schema, f, indent=4)

    # ------------------------------------------------------------------
    # Write GGUF v3 file (F32 only)
    # ------------------------------------------------------------------
    gguf_path = os.path.join(out_dir, "gpt2-f32.gguf")  # the name engineAPI loads
    write_gguf_(gguf_path, schema, buffer)
    print(f"Writing GGUF v3 weights to: {gguf_path}")

    print("Synthetic model generation complete!")


# ---------------------------------------------------------------------------
# GGUF v3 writer (F32 only)
# ---------------------------------------------------------------------------

# GGUF tensor name mapping: old name → GGUF name (llama.cpp convention)
_GGUF_NAMES = {
    "wte.weight": "token_embd.weight",
    "wpe.weight": "position_embd.weight",
    "ln_f.weight": "output_norm.weight",
    "ln_f.bias": "output_norm.bias",
}

# Layer tensor suffix mapping: old suffix → GGUF suffix
_LAYER_SUFFIX_MAP = {
    "ln_1.weight": "attn_norm.weight",
    "ln_1.bias": "attn_norm.bias",
    "attn.c_attn.weight": "attn_qkv.weight",
    "attn.c_attn.bias": "attn_qkv.bias",
    "attn.c_proj.weight": "attn_output.weight",
    "attn.c_proj.bias": "attn_output.bias",
    "ln_2.weight": "ffn_norm.weight",
    "ln_2.bias": "ffn_norm.bias",
    "mlp.c_fc.weight": "ffn_up.weight",
    "mlp.c_fc.bias": "ffn_up.bias",
    "mlp.c_proj.weight": "ffn_down.weight",
    "mlp.c_proj.bias": "ffn_down.bias",
}


def _old_to_gguf(name):
    """Convert old synthetic weight name to GGUF name."""
    if name in _GGUF_NAMES:
        return _GGUF_NAMES[name]
    # Layer tensors: h.{i}.ln_1.weight → blk.{i}.norm.weight
    if name.startswith("h."):
        parts = name[2:].split(".")
        if len(parts) >= 2 and parts[0].isdigit():
            idx = parts[0]
            suffix = ".".join(parts[1:])
            gguf_suffix = _LAYER_SUFFIX_MAP.get(suffix, suffix)
            return f"blk.{idx}.{gguf_suffix}"
    return name


def write_gguf_(path, schema, buffer):
    """Write a GGUF v3 F32 file from the schema + flat buffer."""
    tensors = list(schema.items())
    num_tensors = len(tensors)

    # --- Build header + metadata ---
    buf = b""
    buf += struct.pack("<I", GGUF_MAGIC)
    buf += struct.pack("<I", GGUF_VERSION)
    buf = _write_u64(buf, num_tensors)
    buf = _write_u64(buf, 3)  # kv_count

    # KV pairs
    buf = _write_str(buf, "general.architecture")
    buf = _write_u32(buf, META_STRING)
    buf = _write_str(buf, "gpt2")

    buf = _write_str(buf, "gpt2.block_count")
    buf = _write_u32(buf, META_UINT32)
    buf = _write_u32(buf, 12)

    buf = _write_str(buf, "gpt2.embedding_length")
    buf = _write_u32(buf, META_UINT32)
    buf = _write_u32(buf, 768)

    metadata_end = len(buf)

    # --- Build tensor infos (sequential, no alignment) ---
    tensor_infos = b""
    tensor_data = b""
    for name, meta in tensors:
        shape = meta["shape"]
        start = meta["byte_offset"] // 4
        array = buffer[start:start + int(np.prod(shape))].reshape(shape)

        # Same layout as llama.cpp: linear (Conv1D) weights are stored transposed, [out, in],
        # and dims are listed fastest-varying first.
        if len(shape) == 2 and name.startswith("h."):
            array = array.T
        dims = array.shape[::-1]
        n_dims = len(dims)
        gguf_name = _old_to_gguf(name)

        # Tensor info: name + n_dims + dims + type + offset
        tensor_infos = _write_str(tensor_infos, gguf_name)
        tensor_infos = _write_u32(tensor_infos, n_dims)
        for d in dims:
            tensor_infos = _write_u64(tensor_infos, d)
        tensor_infos = _write_u32(tensor_infos, GGML_TYPE_F32)

        # Data offset: relative to tensor data region start
        data_offset = len(tensor_data)
        tensor_infos = _write_u64(tensor_infos, data_offset)

        # Tensor data
        tensor_data += array.tobytes(order="C")

    tensor_infos_end = metadata_end + len(tensor_infos)

    # --- Align tensor data region ---
    tensor_data_region = _gguf_align(tensor_infos_end)
    padding = tensor_data_region - tensor_infos_end
    if padding > 0:
        tensor_infos += b"\x00" * padding

    # --- Assemble final file ---
    buf += tensor_infos + tensor_data

    with open(path, "wb") as f:
        f.write(buf)


def main():
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic GPT-2 weights for fast CI testing.")
    parser.add_argument("--out-dir", type=str, required=True, help="Directory to output synthetic model weights and offsets")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for deterministic weights")
    parser.add_argument("--varied-affine", action="store_true", help="Random biases and LayerNorm weights")
    args = parser.parse_args()

    generate_synthetic_weights(args.out_dir, seed=args.seed, varied_affine=args.varied_affine)

if __name__ == "__main__":
    main()
