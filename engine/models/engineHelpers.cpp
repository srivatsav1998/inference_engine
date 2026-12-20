#include "engineHelpers.hpp"
#include "GGUFReader.hpp"

// ---------------------------------------------------------------------------
// buildModel — public entry point
// ---------------------------------------------------------------------------

GPT2Model buildModel(const ModelWeightsLoader &loader)
{
    GGUFReader reader(loader);
    return reader.loadGPT2();
}
