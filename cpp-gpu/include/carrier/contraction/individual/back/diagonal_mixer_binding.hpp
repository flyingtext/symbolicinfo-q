#pragma once
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
namespace carrier { std::shared_ptr<DiagonalMixerKernel> bind_diagonal_mixer(const CircuitSliceProgram&,std::size_t,bool); }
