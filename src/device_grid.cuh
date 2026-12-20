#ifndef FLUIDSIM_DEVICE_GRID_CUH
#define FLUIDSIM_DEVICE_GRID_CUH

namespace device {
template <typename T>
class DeviceGrid {
 public:
  DeviceGrid() = default;
  DeviceGrid(unsigned width, unsigned height) : width_(width), height_(height) {
    cudaMalloc(&cells_, static_cast<std::size_t>(width) * height * sizeof(T));
  }

  __host__ void Destroy() {
    if (cells_) {
      cudaFree(cells_);
    }
  }
  __host__ void Clear() { cudaMemset(cells_, 0, static_cast<std::size_t>(width_) * height_ * sizeof(T)); }
  __host__ unsigned Width() const { return width_; }
  __host__ unsigned Height() const { return height_; }
  __host__ T* Data() { return cells_; }
  __host__ const T* Data() const { return cells_; }

 private:
  unsigned width_{};
  unsigned height_{};
  T* cells_{};
};
using VectorField = DeviceGrid<float2>;
using ScalarField = DeviceGrid<float>;
}  // namespace device

#endif  //FLUIDSIM_DEVICE_GRID_CUH
