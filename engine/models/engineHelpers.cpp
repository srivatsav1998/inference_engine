#include "engineHelpers.hpp"
#include "modelWeightsLoader.hpp"

#include <cstring>
#include <stdexcept>

// ---------------------------------------------------------------------------
// GGUF constants
// ---------------------------------------------------------------------------

static constexpr uint32_t GGUF_MAGIC = 0x46554747; // "GGUF" in little-endian
static constexpr uint32_t GGUF_VERSION = 3;
static constexpr size_t GGUF_ALIGNMENT = 32;

static constexpr uint32_t GGML_TYPE_F32 = 0;

// ---------------------------------------------------------------------------
// Little-endian helpers (x86 / Apple Silicon are both LE → memcpy is safe)
// ---------------------------------------------------------------------------

static uint64_t read_u64_le(const uint8_t *p)
{
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static uint32_t read_u32_le(const uint8_t *p)
{
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// ---------------------------------------------------------------------------
// GGUFReader implementation
// ---------------------------------------------------------------------------

GGUFReader::GGUFReader(const ModelWeightsLoader &loader)
    : data_(static_cast<const uint8_t *>(*loader))
{
    // Validate magic number

    size_t off = 0;

    uint32_t magic = read_u32_(off);
    if (magic != GGUF_MAGIC)
    {
        throw std::runtime_error("Invalid GGUF magic: expected 0x46554747, got 0x" +
                                 std::to_string(magic));
    }

    // Validate version
    uint32_t version = read_u32_(off);
    if (version != GGUF_VERSION)
    {
        throw std::runtime_error("Unsupported GGUF version: " + std::to_string(version));
    }

    // Read tensor count from header (offset 8)
    tensor_count_ = read_u64_(off);

    // Parse structure sequentially
    parse_metadata_();
    parse_tensor_infos_();
    tensor_data_region_ = compute_tensor_data_region_();
}

uint64_t GGUFReader::read_u64_(size_t& off) const
{
    auto val = read_u64_le(data_ + off);
    off += 8;
    return val;
}

uint32_t GGUFReader::read_u32_(size_t& off) const
{
    auto val = read_u32_le(data_ + off);
    off += 4;
    return val;
}

std::string GGUFReader::read_string_(size_t &off) const
{
    uint64_t len = read_u64_(off);
    std::string s(reinterpret_cast<const char *>(data_ + off), static_cast<size_t>(len));
    off += len;
    return s;
}

void GGUFReader::skip_value_(uint32_t vtype, size_t &off) const
{
    switch (vtype)
    {
        case 0: // uint8
        case 1: // int8
        case 7: // bool
            off += 1;
            break;
        case 2: // uint16
        case 3: // int16
            off += 2;
            break;
        case 4: // uint32
        case 5: // int32
        case 6: // float32
            off += 4;
            break;
        case 8: // string
        {
            uint64_t slen = read_u64_(off);
            off += slen;
            break;
        }
        case 9: // array: element type, count, elements
        {
            uint32_t elemType = read_u32_(off);
            uint64_t count = read_u64_(off);
            for (uint64_t i = 0; i < count; ++i)
                skip_value_(elemType, off);
            break;
        }
        case 10: // uint64
        case 11: // int64
        case 12: // float64
            off += 8;
            break;
        default:
            // The size is unknown, so nothing after this point could be located.
            throw std::runtime_error("Unknown GGUF value type: " + std::to_string(vtype));
    }
}

void GGUFReader::parse_metadata_()
{
    // header: magic (4), version (4), tensor_count (8), kv_count (8)
    size_t off = 16;

    // metadata KV count
    uint64_t kv_count = read_u64_(off);

    for (uint64_t i = 0; i < kv_count; ++i)
    {
        std::string key = read_string_(off);

        uint32_t vtype = read_u32_(off);

        if (key == "gpt2.block_count" && vtype == 4){
            num_layers_ = read_u32_(off);
        } else {
            skip_value_(vtype, off);
        }
    }

    metadata_end_ = off;
}

void GGUFReader::parse_tensor_infos_()
{
    size_t off = metadata_end_;

    // tensor_count was already read from header, but the table also stores it
    // (we ignore the table copy and use tensor_count_ from the header).

    tensors_.reserve(static_cast<size_t>(tensor_count_));

    for (uint64_t i = 0; i < tensor_count_; ++i)
    {
        TensorInfo info;

        // Name (GGUF string)
        info.name = read_string_(off);

        // Number of dimensions (1–4)
        info.n_dims = read_u32_(off);

        // Dimensions
        info.dims.resize(info.n_dims);
        for (uint32_t d = 0; d < info.n_dims; ++d)
        {
            info.dims[d] = read_u64_(off);
        }

        // Type (ggml_type enum)
        info.type = read_u32_(off);

        // Data offset (relative to tensor data region start)
        info.offset = read_u64_(off);

        tensors_.push_back(std::move(info));
    }

    tensor_infos_end_ = off;
}

size_t GGUFReader::compute_tensor_data_region_()
{
    // Align up to GGUF_ALIGNMENT (default 32)
    return (tensor_infos_end_ + GGUF_ALIGNMENT - 1) & ~(GGUF_ALIGNMENT - 1);
}

GPT2Model GGUFReader::loadGPT2()
{
    GPT2Model model;

    if (num_layers_ == 0){
        throw std::runtime_error("GGUF metadata is missing gpt2.block_count");
    }
    
    model.layers.resize(num_layers_);

    // Map each GGUF tensor to the corresponding GPT2Model field
    size_t mapped = 0;
    for (const auto &tensor : tensors_)
    {
        mapped += map_tensor_(tensor, model);
    }

    // 4 global tensors + 12 per layer; a missing one would leave an uninitialized TensorView
    const size_t expected = 4 + 12 * num_layers_;
    if (mapped != expected)
        throw std::runtime_error("GGUF model is incomplete: mapped " + std::to_string(mapped) +
                                 " of " + std::to_string(expected) + " tensors");

    return model;
}

bool GGUFReader::map_tensor_(const TensorInfo &info, GPT2Model &model)
{
    // Only handle F32 tensors for now (F16 and quantized types come later)
    if (info.type != GGML_TYPE_F32)
        return false;

    // Pointer to the start of this tensor's data in the mmap'd region
    const float *raw = reinterpret_cast<const float *>(
        data_ + tensor_data_region_ + info.offset);

    // GGUF lists dims fastest-varying first, the reverse of the engine's [rows, cols].
    float *data = const_cast<float *>(raw);
    const auto &dims = info.dims;

    // 1D tensors (biases, LayerNorm weights) -> [1, N]
    auto make_vector = [data, &dims]() -> TensorView
    {
        const size_t n = dims.at(0);
        return TensorView(data, {1, n}, {n, 1}, 0);
    };

    // Embedding tables: stored [rows, cols] row-major -> contiguous view
    auto make_table = [data, &dims]() -> TensorView
    {
        const size_t cols = dims.at(0), rows = dims.at(1);
        return TensorView(data, {rows, cols}, {cols, 1}, 0);
    };

    // Linear weights: llama.cpp stores [out, in], the engine multiplies by [in, out].
    // A zero-copy transposed view: column stride is `in`, row stride is 1.
    auto make_linear = [data, &dims]() -> TensorView
    {
        const size_t in = dims.at(0), out = dims.at(1);
        return TensorView(data, {in, out}, {1, in}, 0);
    };

    // =========================================================================
    // GGUF tensor name → GPT2Model field mapping
    // =========================================================================
    //
    // GGUF naming convention (llama.cpp GPT-2 converter):
    //   token_embd.weight          → token embedding weight
    //   position_embd.weight       → positional embedding weight
    //   blk.{N}.attn_norm.weight   → attention layer norm (ln_1)
    //   blk.{N}.attn_norm.bias     → attention layer norm bias
    //   blk.{N}.attn_qkv.weight    → QKV projection weight
    //   blk.{N}.attn_qkv.bias      → QKV projection bias
    //   blk.{N}.attn_output.weight → attention output projection weight
    //   blk.{N}.attn_output.bias   → attention output projection bias
    //   blk.{N}.ffn_norm.weight    → feedforward layer norm (ln_2)
    //   blk.{N}.ffn_norm.bias      → feedforward layer norm bias
    //   blk.{N}.ffn_up.weight      → FFN up-projection (c_fc) weight
    //   blk.{N}.ffn_up.bias        → FFN up-projection bias
    //   blk.{N}.ffn_down.weight    → FFN down-projection (c_proj) weight
    //   blk.{N}.ffn_down.bias      → FFN down-projection bias
    //   output_norm.weight         → final layer norm weight
    //   output_norm.bias           → final layer norm bias

    // --- Global (non-layer) tensors ---

    if (info.name == "token_embd.weight")
    {
        model.wte_weight = make_table();
        return true;
    }

    if (info.name == "position_embd.weight")
    {
        model.wpe_weight = make_table();
        return true;
    }

    if (info.name == "output_norm.weight")
    {
        model.ln_f_weight = make_vector();
        return true;
    }

    if (info.name == "output_norm.bias")
    {
        model.ln_f_bias = make_vector();
        return true;
    }

    // --- Layer tensors: blk.{N}.* ---

    if (info.name.size() >= 4 && info.name.compare(0, 4, "blk.") == 0)
    {
        // Extract layer index from "blk.{N}."
        size_t p1 = info.name.find('.', 4);
        if (p1 == std::string::npos)
            return false;

        int layer_idx;
        try
        {
            layer_idx = std::stoi(info.name.substr(4, p1 - 4));
        }
        catch (...)
        {
            return false;
        }

        if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= model.layers.size())
            return false;

        auto &layer = model.layers[static_cast<size_t>(layer_idx)];
        std::string prefix = "blk." + std::to_string(layer_idx) + ".";

        // Attention layer norm (ln_1)
        if (info.name == prefix + "attn_norm.weight")
        {
            layer.ln_1_weight = make_vector();
            return true;
        }
        if (info.name == prefix + "attn_norm.bias")
        {
            layer.ln_1_bias = make_vector();
            return true;
        }

        // QKV projection
        if (info.name == prefix + "attn_qkv.weight")
        {
            layer.attn_c_attn_weight = make_linear();
            return true;
        }
        if (info.name == prefix + "attn_qkv.bias")
        {
            layer.attn_c_attn_bias = make_vector();
            return true;
        }

        // Attention output projection
        if (info.name == prefix + "attn_output.weight")
        {
            layer.attn_c_proj_weight = make_linear();
            return true;
        }
        if (info.name == prefix + "attn_output.bias")
        {
            layer.attn_c_proj_bias = make_vector();
            return true;
        }

        // Feedforward layer norm (ln_2)
        if (info.name == prefix + "ffn_norm.weight")
        {
            layer.ln_2_weight = make_vector();
            return true;
        }
        if (info.name == prefix + "ffn_norm.bias")
        {
            layer.ln_2_bias = make_vector();
            return true;
        }

        // FFN up-projection (c_fc)
        if (info.name == prefix + "ffn_up.weight")
        {
            layer.mlp_c_fc_weight = make_linear();
            return true;
        }
        if (info.name == prefix + "ffn_up.bias")
        {
            layer.mlp_c_fc_bias = make_vector();
            return true;
        }

        // FFN down-projection (c_proj)
        if (info.name == prefix + "ffn_down.weight")
        {
            layer.mlp_c_proj_weight = make_linear();
            return true;
        }
        if (info.name == prefix + "ffn_down.bias")
        {
            layer.mlp_c_proj_bias = make_vector();
            return true;
        }
    }

    // Unrecognized tensor — skip silently (e.g. causal attention masks)
    return false;
}

// ---------------------------------------------------------------------------
// buildModel — public entry point
// ---------------------------------------------------------------------------

GPT2Model buildModel(const ModelWeightsLoader &loader)
{
    GGUFReader reader(loader);
    return reader.loadGPT2();
}
