#pragma once

#include "GPT2Model.hpp"

class ModelWeightsLoader;

GPT2Model buildModel(const ModelWeightsLoader &loader);
