#pragma once

#include "GPT2Model.hpp"

class ModelWeightsLoader;

class GGUFReader
{
public:
    GGUFReader(const ModelWeightsLoader &loader);

    GPT2Model loadGPT2();

private:
    const uint8_t *data_ = nullptr;

    // GGUF parsing state
    uint64_t tensor_count_ = 0;
    size_t num_layers_ = 0;       // gpt2.block_count
    size_t metadata_end_ = 0;     // file offset just after metadata
    size_t tensor_infos_end_ = 0; // file offset just after tensor infos
    size_t tensor_data_region_ = 0; // aligned file offset of tensor data start

    struct TensorInfo
    {
        std::string name;
        uint32_t n_dims = 0;
        std::vector<uint64_t> dims;
        uint32_t type = 0;       // ggml_type: 0=F32, 1=F16, 2=Q4_0, ...
        uint64_t offset = 0;     // relative to tensor data region start
    };

    std::vector<TensorInfo> tensors_;

    // Little-endian read helpers
    uint64_t read_u64_(size_t& off) const;
    uint32_t read_u32_(size_t& off) const;

    // Read a GGUF string (uint64 len + bytes, no null terminator). Advances *off.
    std::string read_string_(size_t &off) const;

    // Advances off past one metadata value of the given type.
    void skip_value_(uint32_t vtype, size_t &off) const;

    // Parse metadata key-value pairs, which follow the 24-byte header.
    void parse_metadata_();

    // Parse tensor info table, starting at metadata_end_.
    void parse_tensor_infos_();

    // Compute aligned tensor data region start from tensor_infos_end_.
    size_t compute_tensor_data_region_();

    // Convert a GGUF tensor into a TensorView, populating the matching GPT2Model field.
    // Returns true if the tensor name was recognized.
    bool map_tensor_(const TensorInfo &info, GPT2Model &model);
};

GPT2Model buildModel(const ModelWeightsLoader &loader);
