// SPDX-License-Identifier: MIT

#include "moe_c_wfp4a8.h"

#include "moe_wfp4a8_opt.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <optional>
#include <torch/all.h>

template <typename scalar_t>
static inline void dispatch_wfp4a8_kernel_map(
    const std::unordered_map<int, KernelFunc_wfp4a8<scalar_t>>& kernel_map,
    int64_t mode,
    const GemmParams_wfp4a8<scalar_t>& params,
    const char* timecost_path) {
  auto it = kernel_map.find(mode);
  if (it == kernel_map.end()) {
    TORCH_CHECK(false, "unsupported wfp4a8 kernel mode: ", mode);
  }

  float milliseconds = 0;
  cudaEvent_t start, stop;
  const char* find_best = std::getenv("WHICH_TO_TEST");
  if (find_best) {
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
  }

  it->second(params);

  if (find_best) {
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    std::ofstream ofs(timecost_path, std::ios::app);
    if (ofs.is_open()) {
      ofs << milliseconds << std::endl;
      ofs.close();
    }
  }
}

template <typename scalar_t, typename torch_scalar_t>
static GemmParams_wfp4a8<scalar_t> make_wfp4a8_params(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    float* b_scale_f32,
    const uint8_t* b_scale_u8,
    int64_t stride_bse,
    int64_t stride_bsn,
    int64_t stride_bsk,
    std::optional<torch::Tensor> topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t top_k,
    int64_t delta,
    bool force_token_a_scale = false) {
  const int size_m = input.size(0);
  const int size_k = input.size(1);
  const int size_n = b_qweight.size(2) * b_qweight.size(1) / size_k * 2;
  const int stride_asm = a_scale.stride(0);
  const int stride_ask = force_token_a_scale ? 0 : a_scale.stride(1);
  const uint32_t real_topk = delta;
  const float* topk_weights_ptr =
      topk_weights.has_value() ? topk_weights.value().data_ptr<float>() : nullptr;
  torch::Tensor output_alias = output.alias();

  GemmParams_wfp4a8<scalar_t> params(
      reinterpret_cast<const char*>(input.data_ptr()),
      reinterpret_cast<const char*>(b_qweight.data_ptr<uint8_t>()),
      reinterpret_cast<scalar_t*>(output_alias.data_ptr<torch_scalar_t>()),
      reinterpret_cast<float*>(a_scale.data_ptr()),
      b_scale_f32,
      b_scale_u8,
      topk_weights_ptr,
      sorted_token_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      0,
      num_tokens_post_pad.data_ptr<int32_t>(),
      size_m,
      size_n,
      size_k,
      stride_asm,
      stride_ask,
      stride_bse,
      stride_bsn,
      stride_bsk,
      sorted_token_ids.size(0),
      top_k,
      real_topk,
      true);
  return params;
}

template <typename scalar_t, typename torch_scalar_t>
static torch::Tensor moe_c_moe_gemm_marlin_wfp4a8_channelwise_impl(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    std::optional<torch::Tensor> topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t top_k,
    int64_t mode,
    int64_t delta,
    int64_t selected_m) {
  auto params = make_wfp4a8_params<scalar_t, torch_scalar_t>(
      input,
      b_qweight,
      output,
      a_scale,
      reinterpret_cast<float*>(b_scale.data_ptr()),
      nullptr,
      b_scale.stride(0),
      b_scale.stride(1),
      b_scale.stride(2),
      topk_weights,
      sorted_token_ids,
      expert_ids,
      num_tokens_post_pad,
      top_k,
      delta);

  const bool first_stage = !topk_weights.has_value();
  if (first_stage) {
    const bool prefill = selected_m >= 1024;
    const auto& kernel_map = prefill
        ? kernel_maps_gemm1_prefill_wfp4a8_channelwise<scalar_t>
        : kernel_maps_gemm1_decode_wfp4a8_channelwise<scalar_t>;
    dispatch_wfp4a8_kernel_map(kernel_map, mode, params, "./wfp4a8_kernel_1_timecost");
  } else {
    const bool prefill = selected_m >= 1024;
    const auto& kernel_map = prefill
        ? kernel_maps_gemm2_prefill_wfp4a8_channelwise<scalar_t>
        : kernel_maps_gemm2_decode_wfp4a8_channelwise<scalar_t>;
    dispatch_wfp4a8_kernel_map(kernel_map, mode, params, "./wfp4a8_kernel_2_timecost");
  }

  return output;
}

template <typename scalar_t, typename torch_scalar_t>
static torch::Tensor moe_c_moe_gemm_marlin_wfp4a8_groupwise_impl(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    std::optional<torch::Tensor> topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t top_k,
    int64_t mode,
    int64_t delta,
    int64_t selected_m) {
  auto params = make_wfp4a8_params<scalar_t, torch_scalar_t>(
      input,
      b_qweight,
      output,
      a_scale,
      nullptr,
      b_scale.data_ptr<uint8_t>(),
      b_scale.stride(0),
      b_scale.stride(1),
      b_scale.stride(2),
      topk_weights,
      sorted_token_ids,
      expert_ids,
      num_tokens_post_pad,
      top_k,
      delta,
      true);

  const bool first_stage = !topk_weights.has_value();
  if (first_stage) {
    const bool prefill = selected_m >= 1024;
    const auto& kernel_map = prefill
        ? kernel_maps_gemm1_prefill_wfp4a8_groupwise<scalar_t>
        : kernel_maps_gemm1_decode_wfp4a8_groupwise<scalar_t>;
    dispatch_wfp4a8_kernel_map(kernel_map, mode, params, "./wfp4a8_kernel_1_timecost");
  } else {
    const bool prefill = selected_m >= 1024;
    const auto& kernel_map = prefill
        ? kernel_maps_gemm2_prefill_wfp4a8_groupwise<scalar_t>
        : kernel_maps_gemm2_decode_wfp4a8_groupwise<scalar_t>;
    dispatch_wfp4a8_kernel_map(kernel_map, mode, params, "./wfp4a8_kernel_2_timecost");
  }

  return output;
}

template <typename scalar_t, typename torch_scalar_t>
static torch::Tensor moe_c_moe_gemm_marlin_wfp4a8_groupwise_qgroup_impl(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    std::optional<torch::Tensor> topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t top_k,
    int64_t mode,
    int64_t delta,
    int64_t selected_m) {
  auto params = make_wfp4a8_params<scalar_t, torch_scalar_t>(
      input,
      b_qweight,
      output,
      a_scale,
      nullptr,
      b_scale.data_ptr<uint8_t>(),
      b_scale.stride(0),
      b_scale.stride(1),
      b_scale.stride(2),
      topk_weights,
      sorted_token_ids,
      expert_ids,
      num_tokens_post_pad,
      top_k,
      delta,
      false);

  const bool first_stage = !topk_weights.has_value();
  if (first_stage) {
    const bool prefill = selected_m >= 1024;
    const auto& kernel_map = prefill
        ? kernel_maps_gemm1_prefill_wfp4a8_groupwise_qgroup<scalar_t>
        : kernel_maps_gemm1_decode_wfp4a8_groupwise_qgroup<scalar_t>;
    dispatch_wfp4a8_kernel_map(kernel_map, mode, params, "./wfp4a8_kernel_1_timecost");
  } else {
    const bool prefill = selected_m >= 1024;
    const auto& kernel_map = prefill
        ? kernel_maps_gemm2_prefill_wfp4a8_groupwise_qgroup<scalar_t>
        : kernel_maps_gemm2_decode_wfp4a8_groupwise_qgroup<scalar_t>;
    dispatch_wfp4a8_kernel_map(kernel_map, mode, params, "./wfp4a8_kernel_2_timecost");
  }

  return output;
}

static void check_wfp4a8_common(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale) {
  (void)output;
  TORCH_CHECK(input.element_size() == 1,
              "wfp4a8 requires byte-sized fp8 activation input");
  TORCH_CHECK(b_qweight.scalar_type() == at::ScalarType::Byte,
              "wfp4a8 requires uint8 packed fp4 weights");
  TORCH_CHECK(a_scale.scalar_type() == at::ScalarType::Float,
              "wfp4a8 requires fp32 activation scales");
  TORCH_CHECK(b_qweight.dim() == 3,
              "wfp4a8 qweight must have shape [E, N, K/2]");
  TORCH_CHECK(b_scale.dim() == 3,
              "wfp4a8 weight scale must have shape [E, N, scale_k]");
  TORCH_CHECK(input.size(1) % 2 == 0,
              "wfp4a8 only supports even logical K");
  TORCH_CHECK(b_qweight.size(2) * 2 == input.size(1),
              "wfp4a8 qweight packed K mismatch");
}

static torch::Tensor moe_c_moe_gemm_marlin_wfp4a8_channelwise_checked(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    std::optional<torch::Tensor> topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t top_k,
    int64_t mode,
    int64_t delta,
    int64_t size_m) {
  (void)size_m;
  check_wfp4a8_common(input, b_qweight, output, a_scale, b_scale);
  TORCH_CHECK(b_scale.scalar_type() == at::ScalarType::Float,
              "wfp4a8 channelwise requires fp32 weight scales");
  TORCH_CHECK(b_scale.size(2) == 1,
              "wfp4a8 channelwise scale must have shape [E, N, 1]");

  if (output.scalar_type() == at::ScalarType::BFloat16) {
    return moe_c_moe_gemm_marlin_wfp4a8_channelwise_impl<__hip_bfloat16, at::BFloat16>(
        input, b_qweight, output, a_scale, b_scale, topk_weights,
        sorted_token_ids, expert_ids, num_tokens_post_pad, top_k, mode, delta, size_m);
  }
  if (output.scalar_type() == at::ScalarType::Half) {
    return moe_c_moe_gemm_marlin_wfp4a8_channelwise_impl<half, at::Half>(
        input, b_qweight, output, a_scale, b_scale, topk_weights,
        sorted_token_ids, expert_ids, num_tokens_post_pad, top_k, mode, delta, size_m);
  }

  TORCH_CHECK(false, "wfp4a8 only supports fp16/bf16 output");
}

static torch::Tensor moe_c_moe_gemm_marlin_wfp4a8_groupwise_checked(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    std::optional<torch::Tensor> topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t top_k,
    int64_t mode,
    int64_t delta,
    int64_t size_m) {
  (void)size_m;
  check_wfp4a8_common(input, b_qweight, output, a_scale, b_scale);
  TORCH_CHECK(b_scale.scalar_type() == at::ScalarType::Byte,
              "wfp4a8 groupwise requires uint8 e8m0 weight scales");
  TORCH_CHECK(b_scale.size(2) * 32 == input.size(1),
              "wfp4a8 groupwise scale K mismatch");
  TORCH_CHECK(a_scale.size(-1) == 1,
              "wfp4a8 groupwise per-token activation scale must have last dim 1");

  if (output.scalar_type() == at::ScalarType::BFloat16) {
    return moe_c_moe_gemm_marlin_wfp4a8_groupwise_impl<__hip_bfloat16, at::BFloat16>(
        input, b_qweight, output, a_scale, b_scale, topk_weights,
        sorted_token_ids, expert_ids, num_tokens_post_pad, top_k, mode, delta, size_m);
  }
  if (output.scalar_type() == at::ScalarType::Half) {
    return moe_c_moe_gemm_marlin_wfp4a8_groupwise_impl<half, at::Half>(
        input, b_qweight, output, a_scale, b_scale, topk_weights,
        sorted_token_ids, expert_ids, num_tokens_post_pad, top_k, mode, delta, size_m);
  }

  TORCH_CHECK(false, "wfp4a8 only supports fp16/bf16 output");
}

static torch::Tensor moe_c_moe_gemm_marlin_wfp4a8_groupwise_qgroup_checked(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    std::optional<torch::Tensor> topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t top_k,
    int64_t mode,
    int64_t delta,
    int64_t size_m) {
  (void)size_m;
  check_wfp4a8_common(input, b_qweight, output, a_scale, b_scale);
  TORCH_CHECK(b_scale.scalar_type() == at::ScalarType::Byte,
              "wfp4a8 groupwise qgroup requires uint8 e8m0 weight scales");
  TORCH_CHECK(b_scale.size(2) * 32 == input.size(1),
              "wfp4a8 groupwise qgroup scale K mismatch");
  TORCH_CHECK(a_scale.size(-1) * 32 == input.size(1),
              "wfp4a8 groupwise qgroup activation scale K mismatch");

  if (output.scalar_type() == at::ScalarType::BFloat16) {
    return moe_c_moe_gemm_marlin_wfp4a8_groupwise_qgroup_impl<__hip_bfloat16, at::BFloat16>(
        input, b_qweight, output, a_scale, b_scale, topk_weights,
        sorted_token_ids, expert_ids, num_tokens_post_pad, top_k, mode, delta, size_m);
  }
  if (output.scalar_type() == at::ScalarType::Half) {
    return moe_c_moe_gemm_marlin_wfp4a8_groupwise_qgroup_impl<half, at::Half>(
        input, b_qweight, output, a_scale, b_scale, topk_weights,
        sorted_token_ids, expert_ids, num_tokens_post_pad, top_k, mode, delta, size_m);
  }

  TORCH_CHECK(false, "wfp4a8 only supports fp16/bf16 output");
}

#if !defined(MOE_C_BUILD_WFP4A8_GROUPWISE_ONLY)
namespace wfp4a8_fused {

__device__ __forceinline__ uint8_t fp32_to_fp8_e4m3fn(float x) {
  x = fminf(448.0f, fmaxf(-448.0f, x));
  uint32_t bits = __float_as_uint(x);
  uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
  uint32_t abs_bits = bits & 0x7FFFFFFFu;
  uint32_t exp_f32 = (abs_bits >> 23) & 0xFFu;
  if (exp_f32 <= 120u) {
    float scaled = fabsf(x) * 512.0f;
    uint32_t m = static_cast<uint32_t>(__float2int_rn(scaled));
    if (m >= 8u) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | m);
  }
  uint32_t rounded = abs_bits + 0x0007FFFFu + ((abs_bits >> 20) & 1u);
  uint32_t exp_fp8 = ((rounded >> 23) & 0xFFu) - 120u;
  uint32_t mant_fp8 = (rounded >> 20) & 0x7u;
  uint32_t payload = (exp_fp8 << 3) | mant_fp8;
  if (payload > 0x7Eu) payload = 0x7Eu;
  return static_cast<uint8_t>(sign | payload);
}

template <typename scalar_t>
__device__ __forceinline__ float to_f32(scalar_t v) {
  if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {
    return __bfloat162float(v);
  } else {
    return __half2float(v);
  }
}

template <typename scalar_t>
__global__ void fp8_per_token_quant1_kernel(
    const scalar_t* __restrict__ input,
    uint8_t* __restrict__ q_out,
    float* __restrict__ scales,
    int cols) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  constexpr int kBlock = 256;
  __shared__ float smem[kBlock];

  const scalar_t* in_row = input + static_cast<size_t>(row) * cols;
  uint8_t* out_row = q_out + static_cast<size_t>(row) * cols;

  float max_abs = 1.0e-10f;
  for (int c = tid; c < cols; c += kBlock) {
    max_abs = fmaxf(max_abs, fabsf(to_f32(in_row[c])));
  }
  smem[tid] = max_abs;
  __syncthreads();
  for (int s = kBlock / 2; s > 0; s >>= 1) {
    if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
    __syncthreads();
  }
  const float scale = smem[0] / 448.0f;
  const float inv_scale = 1.0f / scale;
  if (tid == 0) scales[row] = scale;

  for (int c = tid; c < cols; c += kBlock) {
    out_row[c] = fp32_to_fp8_e4m3fn(to_f32(in_row[c]) * inv_scale);
  }
}

template <typename scalar_t>
__global__ void situ_glu_fp8_quant2_kernel(
    const scalar_t* __restrict__ inter1,
    uint8_t* __restrict__ q_inter2,
    float* __restrict__ a2_scale,
    int half_n,
    float beta1,
    float beta2) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  constexpr int kBlock = 256;
  __shared__ float smem[kBlock];

  const scalar_t* in_row = inter1 + static_cast<size_t>(row) * (2 * half_n);
  uint8_t* out_row = q_inter2 + static_cast<size_t>(row) * half_n;
  const float inv_beta1 = 1.0f / beta1;
  const float inv_beta2 = 1.0f / beta2;

  if (half_n <= kBlock) {
    float act_val = 0.0f;
    float local_max = 1.0e-10f;
    if (tid < half_n) {
      const float g = to_f32(in_row[tid]);
      const float u = to_f32(in_row[tid + half_n]);
      const float sig_g = 1.0f / (1.0f + expf(-g));
      act_val = (beta1 * tanhf(g * inv_beta1) * sig_g) * (beta2 * tanhf(u * inv_beta2));
      local_max = fabsf(act_val);
    }
    smem[tid] = local_max;
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
      if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
      __syncthreads();
    }
    const float scale = smem[0] / 448.0f;
    const float inv_scale = 1.0f / scale;
    if (tid == 0) a2_scale[row] = scale;
    if (tid < half_n) {
      out_row[tid] = fp32_to_fp8_e4m3fn(act_val * inv_scale);
    }
  } else {
    float local_max = 1.0e-10f;
    for (int c = tid; c < half_n; c += kBlock) {
      const float g = to_f32(in_row[c]);
      const float u = to_f32(in_row[c + half_n]);
      const float sig_g = 1.0f / (1.0f + expf(-g));
      const float act_val =
          (beta1 * tanhf(g * inv_beta1) * sig_g) * (beta2 * tanhf(u * inv_beta2));
      local_max = fmaxf(local_max, fabsf(act_val));
    }
    smem[tid] = local_max;
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
      if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
      __syncthreads();
    }
    const float scale = smem[0] / 448.0f;
    const float inv_scale = 1.0f / scale;
    if (tid == 0) a2_scale[row] = scale;
    for (int c = tid; c < half_n; c += kBlock) {
      const float g = to_f32(in_row[c]);
      const float u = to_f32(in_row[c + half_n]);
      const float sig_g = 1.0f / (1.0f + expf(-g));
      const float act_val =
          (beta1 * tanhf(g * inv_beta1) * sig_g) * (beta2 * tanhf(u * inv_beta2));
      out_row[c] = fp32_to_fp8_e4m3fn(act_val * inv_scale);
    }
  }
}

}  // namespace wfp4a8_fused

template <typename scalar_t, typename torch_scalar_t>
static torch::Tensor moe_c_wfp4a8_channelwise_decode_fused_impl(
    torch::Tensor hidden_states,
    torch::Tensor w1,
    torch::Tensor w2,
    torch::Tensor w1_scale,
    torch::Tensor w2_scale,
    torch::Tensor topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    torch::Tensor inter1,
    torch::Tensor q_a1,
    torch::Tensor a1_scale,
    torch::Tensor q_inter2,
    torch::Tensor a2_scale,
    torch::Tensor out_cache3,
    int64_t top_k,
    int64_t mode1,
    int64_t mode2,
    double beta1,
    double beta2) {
  const hipStream_t stream = at::cuda::getCurrentHIPStream();
  const int size_m = static_cast<int>(hidden_states.size(0));
  const int size_k = static_cast<int>(hidden_states.size(1));
  const int n1 = static_cast<int>(inter1.size(-1));
  const int half_n = n1 / 2;
  const int total_rows = size_m * static_cast<int>(top_k);

  wfp4a8_fused::fp8_per_token_quant1_kernel<scalar_t>
      <<<dim3(size_m), dim3(256), 0, stream>>>(
          reinterpret_cast<const scalar_t*>(hidden_states.data_ptr<torch_scalar_t>()),
          reinterpret_cast<uint8_t*>(q_a1.data_ptr()),
          a1_scale.data_ptr<float>(),
          size_k);

  {
    auto params1 = make_wfp4a8_params<scalar_t, torch_scalar_t>(
        q_a1, w1, inter1, a1_scale,
        reinterpret_cast<float*>(w1_scale.data_ptr()), nullptr,
        w1_scale.stride(0), w1_scale.stride(1), w1_scale.stride(2),
        std::nullopt, sorted_token_ids, expert_ids, num_tokens_post_pad,
        top_k, top_k);
    dispatch_wfp4a8_kernel_map(
        kernel_maps_gemm1_decode_wfp4a8_channelwise<scalar_t>,
        mode1, params1, "./wfp4a8_kernel_1_timecost");
  }

  wfp4a8_fused::situ_glu_fp8_quant2_kernel<scalar_t>
      <<<dim3(total_rows), dim3(256), 0, stream>>>(
          reinterpret_cast<const scalar_t*>(inter1.data_ptr<torch_scalar_t>()),
          reinterpret_cast<uint8_t*>(q_inter2.data_ptr()),
          a2_scale.data_ptr<float>(),
          half_n,
          static_cast<float>(beta1),
          static_cast<float>(beta2));

  {
    auto params2 = make_wfp4a8_params<scalar_t, torch_scalar_t>(
        q_inter2, w2, out_cache3, a2_scale,
        reinterpret_cast<float*>(w2_scale.data_ptr()), nullptr,
        w2_scale.stride(0), w2_scale.stride(1), w2_scale.stride(2),
        topk_weights, sorted_token_ids, expert_ids, num_tokens_post_pad,
        1, top_k);
    dispatch_wfp4a8_kernel_map(
        kernel_maps_gemm2_decode_wfp4a8_channelwise<scalar_t>,
        mode2, params2, "./wfp4a8_kernel_2_timecost");
  }

  return out_cache3;
}

torch::Tensor moe_c_moe_gemm_marlin_wfp4a8_channelwise(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    std::optional<torch::Tensor> topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t top_k,
    int64_t mode,
    int64_t delta,
    int64_t size_m) {
  return moe_c_moe_gemm_marlin_wfp4a8_channelwise_checked(
      input, b_qweight, output, a_scale, b_scale, topk_weights,
      sorted_token_ids, expert_ids, num_tokens_post_pad, top_k, mode, delta, size_m);
}

torch::Tensor moe_c_wfp4a8_channelwise_decode_fused(
    torch::Tensor hidden_states,
    torch::Tensor w1,
    torch::Tensor w2,
    torch::Tensor w1_scale,
    torch::Tensor w2_scale,
    torch::Tensor topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    torch::Tensor inter1,
    torch::Tensor q_a1,
    torch::Tensor a1_scale,
    torch::Tensor q_inter2,
    torch::Tensor a2_scale,
    torch::Tensor out_cache3,
    int64_t top_k,
    int64_t mode1,
    int64_t mode2,
    double beta1,
    double beta2) {
  check_wfp4a8_common(q_a1, w1, inter1, a1_scale, w1_scale);
  check_wfp4a8_common(q_inter2, w2, out_cache3, a2_scale, w2_scale);
  TORCH_CHECK(w1_scale.scalar_type() == at::ScalarType::Float && w1_scale.size(2) == 1,
              "wfp4a8 channelwise decode fused requires fp32 [E, N1, 1] w1_scale");
  TORCH_CHECK(w2_scale.scalar_type() == at::ScalarType::Float && w2_scale.size(2) == 1,
              "wfp4a8 channelwise decode fused requires fp32 [E, N2, 1] w2_scale");
  TORCH_CHECK(inter1.size(-1) % 2 == 0,
              "wfp4a8 channelwise decode fused requires even inter1 last dim");

  if (hidden_states.scalar_type() == at::ScalarType::BFloat16) {
    return moe_c_wfp4a8_channelwise_decode_fused_impl<__hip_bfloat16, at::BFloat16>(
        hidden_states, w1, w2, w1_scale, w2_scale, topk_weights,
        sorted_token_ids, expert_ids, num_tokens_post_pad,
        inter1, q_a1, a1_scale, q_inter2, a2_scale, out_cache3,
        top_k, mode1, mode2, beta1, beta2);
  }
  if (hidden_states.scalar_type() == at::ScalarType::Half) {
    return moe_c_wfp4a8_channelwise_decode_fused_impl<half, at::Half>(
        hidden_states, w1, w2, w1_scale, w2_scale, topk_weights,
        sorted_token_ids, expert_ids, num_tokens_post_pad,
        inter1, q_a1, a1_scale, q_inter2, a2_scale, out_cache3,
        top_k, mode1, mode2, beta1, beta2);
  }
  TORCH_CHECK(false, "wfp4a8 channelwise decode fused only supports bf16/fp16");
}
#endif

#if !defined(MOE_C_BUILD_WFP4A8_CHANNELWISE_ONLY)
torch::Tensor moe_c_moe_gemm_marlin_wfp4a8_groupwise(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    std::optional<torch::Tensor> topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t top_k,
    int64_t mode,
    int64_t delta,
    int64_t size_m) {
  return moe_c_moe_gemm_marlin_wfp4a8_groupwise_checked(
      input, b_qweight, output, a_scale, b_scale, topk_weights,
      sorted_token_ids, expert_ids, num_tokens_post_pad, top_k, mode, delta, size_m);
}

torch::Tensor moe_c_moe_gemm_marlin_wfp4a8_groupwise_qgroup(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    std::optional<torch::Tensor> topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t top_k,
    int64_t mode,
    int64_t delta,
    int64_t size_m) {
  return moe_c_moe_gemm_marlin_wfp4a8_groupwise_qgroup_checked(
      input, b_qweight, output, a_scale, b_scale, topk_weights,
      sorted_token_ids, expert_ids, num_tokens_post_pad, top_k, mode, delta, size_m);
}
#endif
