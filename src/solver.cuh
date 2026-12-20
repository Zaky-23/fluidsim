#ifndef SOLVER_CUH_
#define SOLVER_CUH_

#include <algorithm>

#include <cuda/algorithm>
#include <cuda_runtime.h>

#include "float2.inl"
#include "device_grid.cuh"

#define I(x, y) ((static_cast<std::size_t>(y) * width) + (x))

namespace kernel {
template <typename T>
__global__ void JacobiSolver(T* out, const T* x1, const T* x0, float a, float c_recip, std::size_t width, std::size_t height) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const unsigned y = blockIdx.y * blockDim.y + threadIdx.y + 1;

  if (x > width - 2 || y > height - 2) {
    return;
  }

  out[I(x, y)] = (x0[I(x, y)] + a * (x1[I(x + 1, y)] + x1[I(x - 1, y)] + x1[I(x, y + 1)] + x1[I(x, y - 1)])) * c_recip;
}
__global__ static void SetBoundaryScalarTopAndBottom(float* s, unsigned width, unsigned height) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x + 1;
  if (x > width - 2) {
    return;
  }
  s[I(x, 0)] = s[I(x, 1)];
  s[I(x, height - 1)] = s[I(x, height - 2)];
}

__global__ static void SetBoundaryScalarLeftAndRight(float* s, unsigned width, unsigned height) {
  const unsigned y = blockIdx.x * blockDim.x + threadIdx.x + 1;
  if (y > height - 2) {
    return;
  }
  s[I(0, y)] = s[I(1, y)];
  s[I(width - 1, y)] = s[I(width - 2, y)];
}

__global__ static void SetBoundaryScalarCorners(float* s, unsigned width, unsigned height) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }

  s[I(0, 0)] = 0.5f * (s[I(1, 0)] + s[I(0, 1)]);
  s[I(0, height - 1)] = 0.5f * (s[I(1, height - 1)] + s[I(0, height - 2)]);
  s[I(width - 1, 0)] = 0.5f * (s[I(width - 2, 0)] + s[I(width - 1, 1)]);
  s[I(width - 1, height - 1)] = 0.5f * (s[I(width - 2, height - 1)] + s[I(width - 1, height - 2)]);
}

__global__ static void SetBoundaryVectorTopAndBottom(float2* v, unsigned width, unsigned height) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x + 1;
  if (x > width - 2) {
    return;
  }
  float2 vtop = v[I(x, 1)];
  vtop.y = -vtop.y;

  float2 vbot = v[I(x, height - 2)];
  vbot.y = -vbot.y;

  v[I(x, 0)] = vtop;
  v[I(x, height - 1)] = vbot;
}

__global__ static void SetBoundaryVectorLeftAndRight(float2* v, unsigned width, unsigned height) {
  const unsigned y = blockIdx.x * blockDim.x + threadIdx.x + 1;
  if (y > height - 2) {
    return;
  }
  float2 vleft = v[I(1, y)];
  vleft.x = -vleft.x;

  float2 vright = v[I(width - 2, y)];
  vright.x = -vright.x;

  v[I(0, y)] = vleft;
  v[I(width - 1, y)] = vright;
}

__global__ static void SetBoundaryVectorCorners(float2* v, unsigned width, unsigned height) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  v[I(0, 0)] = 0.5f * (v[I(1, 0)] + v[I(0, 1)]);
  v[I(0, height - 1)] = 0.5f * (v[I(1, height - 1)] + v[I(0, height - 2)]);
  v[I(width - 1, 0)] = 0.5f * (v[I(width - 2, 0)] + v[I(width - 1, 1)]);
  v[I(width - 1, height - 1)] = 0.5f * (v[I(width - 2, height - 1)] + v[I(width - 1, height - 2)]);
}

template <typename T>
__global__ void Advect(T* x1, const T* x0, const float2* velocity, float dtx, float dty, unsigned width, unsigned height) {
  namespace cuda = cuda::std;

  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const unsigned y = blockIdx.y * blockDim.y + threadIdx.y + 1;

  if (x > width - 2 || y > height - 2) {
    return;
  }

  float px = static_cast<float>(x) - dtx * velocity[I(x, y)].x;
  float py = static_cast<float>(y) - dty * velocity[I(x, y)].y;

  px = cuda::clamp(px, 0.5f, static_cast<float>(width) - 1.5f);
  py = cuda::clamp(py, 0.5f, static_cast<float>(height) - 1.5f);

  auto i0 = static_cast<std::size_t>(std::floor(px));
  auto j0 = static_cast<std::size_t>(std::floor(py));

  float a1 = px - static_cast<float>(i0);
  float a0 = 1.0f - a1;
  float b1 = py - static_cast<float>(j0);
  float b0 = 1.0f - b1;

  x1[I(x, y)] = a0 * (b0 * x0[I(i0, j0)] + b1 * x0[I(i0, j0 + 1)]) + a1 * (b0 * x0[I(i0 + 1, j0)] + b1 * x0[I(i0 + 1, j0 + 1)]);
}

__global__ void static ComputeDivergence(float* divergence, const float2* velocity, float scale, unsigned width, unsigned height) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const unsigned y = blockIdx.y * blockDim.y + threadIdx.y + 1;

  if (x > width - 2 || y > height - 2) {
    return;
  }
  divergence[I(x, y)] = -scale * ((velocity[I(x + 1, y)].x - velocity[I(x - 1, y)].x) + (velocity[I(x, y + 1)].y - velocity[I(x, y - 1)].y));
}

__global__ void static ComputeVelocity(float2* velocity, const float* pressure, float grad_scale, unsigned width, unsigned height) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const unsigned y = blockIdx.y * blockDim.y + threadIdx.y + 1;

  if (x > width - 2 || y > height - 2) {
    return;
  }

  velocity[I(x, y)].x -= grad_scale * (pressure[I(x + 1, y)] - pressure[I(x - 1, y)]);
  velocity[I(x, y)].y -= grad_scale * (pressure[I(x, y + 1)] - pressure[I(x, y - 1)]);
}

template <typename T>
__global__ void Add2D(T* a, const T* b, unsigned width, unsigned height) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= width || y >= height) {
    return;
  }

  a[I(x, y)] = a[I(x, y)] + b[I(x, y)];
}
}  // namespace kernel

inline void SetBoundaryVector(device::VectorField& v) {
  constexpr dim3 kBlockDim(128);
  const dim3 kGridDim((v.Width() - 2 + kBlockDim.x - 1) / kBlockDim.x, (v.Height() - 2 + kBlockDim.x - 1) / kBlockDim.x);
  kernel::SetBoundaryVectorTopAndBottom<<<kGridDim.x, kBlockDim>>>(v.Data(), v.Width(), v.Height());
  kernel::SetBoundaryVectorLeftAndRight<<<kGridDim.y, kBlockDim>>>(v.Data(), v.Width(), v.Height());
  kernel::SetBoundaryVectorCorners<<<1, 1>>>(v.Data(), v.Width(), v.Height());
}

inline void SetBoundaryScalar(device::ScalarField& s) {
  constexpr dim3 kBlockDim(128);
  const dim3 kGridDim((s.Width() - 2 + kBlockDim.x - 1) / kBlockDim.x, (s.Height() - 2 + kBlockDim.x - 1) / kBlockDim.x);
  kernel::SetBoundaryScalarTopAndBottom<<<kGridDim.x, kBlockDim>>>(s.Data(), s.Width(), s.Height());
  kernel::SetBoundaryScalarLeftAndRight<<<kGridDim.y, kBlockDim>>>(s.Data(), s.Width(), s.Height());
  kernel::SetBoundaryScalarCorners<<<1, 1>>>(s.Data(), s.Width(), s.Height());
}

template <unsigned Iterations>
void LinearSolveScalar(device::ScalarField& s1, const device::ScalarField& s0, device::ScalarField& tmp, float a, float c) {
  const float kCRecip = 1.0f / c;
  constexpr dim3 kBlockDim(32, 32);
  const dim3 kGridDim((s1.Width() - 2 + kBlockDim.x - 1) / kBlockDim.x, (s1.Height() - 2 + kBlockDim.y - 1) / kBlockDim.y);

  #pragma unroll
  for (unsigned i = 0; i < Iterations; ++i) {
    kernel::JacobiSolver<<<kGridDim, kBlockDim>>>(tmp.Data(), s1.Data(), s0.Data(), a, kCRecip, s1.Width(), s1.Height());
    SetBoundaryScalar(tmp);
    kernel::JacobiSolver<<<kGridDim, kBlockDim>>>(s1.Data(), tmp.Data(), s0.Data(), a, kCRecip, s1.Width(), s1.Height());
    SetBoundaryScalar(s1);
  }
}

template <unsigned Iterations>
void LinearSolveVector(device::VectorField& u1, const device::VectorField& u0, device::VectorField& tmp, float a, float c) {
  const float kCRecip = 1.0f / c;

  constexpr dim3 kBlockDim(32, 32);
  const dim3 kGridDim((u1.Width() - 2 + kBlockDim.x - 1) / kBlockDim.x, (u1.Height() - 2 + kBlockDim.y - 1) / kBlockDim.y);

  #pragma unroll
  for (unsigned i = 0; i < Iterations; ++i) {
    kernel::JacobiSolver<float2><<<kGridDim, kBlockDim>>>(tmp.Data(), u1.Data(), u0.Data(), a, kCRecip, u1.Width(), u1.Height());
    SetBoundaryVector(tmp);
    kernel::JacobiSolver<float2><<<kGridDim, kBlockDim>>>(u1.Data(), tmp.Data(), u0.Data(), a, kCRecip, u1.Width(), u1.Height());
    SetBoundaryVector(u1);
  }
}

inline void AdvectVector(device::VectorField& u1, const device::VectorField& u0, const device::VectorField& velocity, float dt) {
  float kDtx = dt * static_cast<float>(u1.Width());
  float kDty = dt * static_cast<float>(u1.Height());

  constexpr dim3 kBlockDim(32, 32);
  const dim3 kGridDim((u1.Width() - 2 + kBlockDim.x - 1) / kBlockDim.x, (u1.Height() - 2 + kBlockDim.y - 1) / kBlockDim.y);
  kernel::Advect<<<kGridDim, kBlockDim>>>(u1.Data(), u0.Data(), velocity.Data(), kDtx, kDty, u1.Width(), u1.Height());
  SetBoundaryVector(u1);
}

template <unsigned Iterations>
void DiffuseScalar(device::ScalarField& s1, const device::ScalarField& s0, device::ScalarField& scratch, float diff, float dt) {
  const float kScale = static_cast<float>(std::min<unsigned>(s1.Width() - 2, s1.Height() - 2));
  const float kTerm = dt * diff * kScale * kScale;
  LinearSolveScalar<Iterations>(s1, s0, scratch, kTerm, 1.0f + 4.0f * kTerm);
}

template <unsigned Iterations>
void DiffuseVector(device::VectorField& u1, const device::VectorField& u0, device::VectorField& scratch, float viscosity, float dt) {
  const float kScale = static_cast<float>(std::min<unsigned>(u1.Width() - 2, u1.Height() - 2));
  const float kTerm = dt * viscosity * kScale * kScale;
  LinearSolveVector<Iterations>(u1, u0, scratch, kTerm, 4.0f * kTerm + 1.0f);
}

inline void AdvectScalar(device::ScalarField& s1, const device::ScalarField& s0, const device::VectorField& velocity, float dt) {
  const float kDtx = dt * static_cast<float>(s1.Width());
  const float kDty = dt * static_cast<float>(s1.Height());

  constexpr dim3 kBlockDim(32, 32);
  const dim3 kGridDim((s1.Width() - 2 + kBlockDim.x - 1) / kBlockDim.x, (s1.Height() - 2 + kBlockDim.y - 1) / kBlockDim.y);
  kernel::Advect<<<kGridDim, kBlockDim>>>(s1.Data(), s0.Data(), velocity.Data(), kDtx, kDty, s1.Width(), s1.Height());
  SetBoundaryScalar(s1);
}

template <unsigned Iterations>
void Project(device::VectorField& velocity, device::VectorField& scratch, device::ScalarField& pressure, device::ScalarField& divergence, device::ScalarField& scratch_scalar) {
  const float kScale = 0.5f / static_cast<float>(std::min<unsigned>(velocity.Width() - 2, velocity.Height() - 2));
  const float kGradScale = 0.5f * static_cast<float>(std::min<unsigned>(velocity.Width() - 2, velocity.Height() - 2));

  constexpr dim3 kBlockDim(32, 32);
  const dim3 kGridDim((velocity.Width() - 2 + kBlockDim.x - 1) / kBlockDim.x, (velocity.Height() - 2 + kBlockDim.y - 1) / kBlockDim.y);

  kernel::ComputeDivergence<<<kGridDim, kBlockDim>>>(divergence.Data(), velocity.Data(), kScale, velocity.Width(), velocity.Height());
  SetBoundaryScalar(divergence);

  pressure.Clear();
  LinearSolveScalar<Iterations>(pressure, divergence, scratch_scalar, 1.0f, 4.0f);

  kernel::ComputeVelocity<<<kGridDim, kBlockDim>>>(velocity.Data(), pressure.Data(), kGradScale, velocity.Width(), velocity.Height());
  SetBoundaryVector(velocity);

  scratch.Clear();
}
#undef I

#endif // SOLVER_CUH_