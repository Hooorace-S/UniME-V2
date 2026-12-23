/*
 * Copyright (c) 2024 by SageAttention team.
 * Modified by UniME-V2 to validate packed CUDA buffers and FP8 attention inputs.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once
#include <torch/extension.h>
#include <cstdint>

#define CHECK_CUDA(x) \
  TORCH_CHECK(x.is_cuda(), "Tensor " #x " must be on CUDA")
#define CHECK_DTYPE(x, true_dtype)     \
  TORCH_CHECK(x.dtype() == true_dtype, \
              "Tensor " #x " must have dtype (" #true_dtype ")")
#define CHECK_DIMS(x, true_dim)    \
  TORCH_CHECK(x.dim() == true_dim && x.numel() > 0, \
              "Tensor " #x " must be nonempty with dimension number (" #true_dim ")")
#define CHECK_NUMEL(x, minimum)     \
  TORCH_CHECK(x.numel() >= minimum, \
              "Tensor " #x " must have at last " #minimum " elements")
#define CHECK_SHAPE(x, ...)                                   \
  TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), \
              "Tensor " #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_CONTIGUOUS(x) \
  TORCH_CHECK(x.is_contiguous(), "Tensor " #x " must be contiguous")
#define CHECK_LASTDIM_CONTIGUOUS(x) \
  TORCH_CHECK(x.stride(-1) == 1,    \
              "Tensor " #x " must be contiguous at the last dimension")

// Each vector load/store must be aligned even for a sliced tensor with a contiguous last axis.
inline void check_packed_rows(const torch::Tensor& tensor, int bytes, const char* name) {
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) % bytes == 0,
              name, " needs a ", bytes, "-byte aligned address");
  for (int dim = 0; dim < tensor.dim() - 1; ++dim) {
    TORCH_CHECK(tensor.size(dim) == 1 || (tensor.stride(dim) * tensor.element_size()) % bytes == 0,
                name, " needs ", bytes, "-byte aligned rows");
  }
}

// The attention kernel reads full FP8 tiles without a tail predicate.
inline void check_fp8_value(const torch::Tensor& value, int layout, int batch, int heads,
                            int head_dim, int length, int tile_size) {
  TORCH_CHECK(layout == 0 || layout == 1, "Expected tensor layout 0 (NHD) or 1 (HND)");
  CHECK_DTYPE(value, at::ScalarType::Float8_e4m3fn);
  TORCH_CHECK(value.size(0) == batch && value.size(layout == 0 ? 2 : 1) == heads &&
              value.size(layout == 0 ? 1 : 2) == head_dim,
              "Expected FP8 values with key batch size, head count and width");
  const int64_t padded = (static_cast<int64_t>(length) + tile_size - 1) / tile_size * tile_size;
  TORCH_CHECK(value.size(3) >= padded, "FP8 values must be padded to at least ", padded, " tokens");
  check_packed_rows(value, 16, "value");
}
