
#include "GGUFHelpers.hpp"
#include <cstring>

uint64_t read_u64_le(const uint8_t *p)
{
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint32_t read_u32_le(const uint8_t *p)
{
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}