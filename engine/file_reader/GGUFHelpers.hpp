#pragma once

#include <cstdint>

// ---------------------------------------------------------------------------
// Little-endian helpers (x86 / Apple Silicon are both LE → memcpy is safe)
// ---------------------------------------------------------------------------

uint64_t read_u64_le(const uint8_t *p);

uint32_t read_u32_le(const uint8_t *p);