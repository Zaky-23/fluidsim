#include "fluidsim.cuh"

#include <cstdlib>

#include <glad/gl.h>

#include <cuda/algorithm>
#include <cuda/cmath>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

#include <imgui.h>
#include <backends/imgui_impl_opengl3.h>
#include <backends/imgui_impl_sdl3.h>
#include <SDL3/SDL.h>

#include "solver.cuh"

constexpr std::size_t kMaxLinearSolverIterations = 12;

namespace kernel {
#define I(x, y) ((static_cast<std::size_t>(y) * width) + (x))

namespace {
__device__ __forceinline__
uchar4 SampleColorRamp(float t) {
  struct Stop { float pos;  uchar4 color; };

  constexpr int kN = 5;
  constexpr Stop kStops[kN] = {
    {.pos = 0.00f, .color = {.x = 3, .y = 7, .z = 30}},
    {.pos = 0.25f, .color = {.x = 11, .y = 79, .z = 108}},
    {.pos = 0.55f, .color = {.x = 1, .y = 186, .z = 239}},
    {.pos = 0.82f, .color = {.x = 114, .y = 239, .z = 221}},
    {.pos = 1.00f, .color = {.x = 240, .y = 255, .z = 252}},
  };

  t = cuda::std::clamp(t, 0.0f, 1.0f);

#pragma unroll
  for (int i = 0; i < kN - 1; ++i) {
    if (t <= kStops[i + 1].pos) {
      const Stop a = kStops[i];
      const Stop b = kStops[i + 1];
      const float t0 = (t - a.pos) / (b.pos - a.pos);

      return make_uchar4(
        static_cast<uint8_t>(cuda::std::lerp(kStops[i].color.x, kStops[i + 1].color.x, t0)),
        static_cast<uint8_t>(cuda::std::lerp(kStops[i].color.y, kStops[i + 1].color.y, t0)),
        static_cast<uint8_t>(cuda::std::lerp(kStops[i].color.z, kStops[i + 1].color.z, t0)),
        255
      );
    }
  }

  // Unreachable
  return make_uchar4(255, 0, 0, 255);
}
}

__global__ void AddBrush(float2* field, int cx, int cy, int radius, unsigned width, unsigned height, float2 amount) {
  const int dx = static_cast<int>(threadIdx.x) - radius;
  const int dy = static_cast<int>(threadIdx.y) - radius;
  const int x = cx + dx;
  const int y = cy + dy;

  if (x >= 1 && x < static_cast<int>(width) - 1 && y >= 1 && y < static_cast<int>(height) - 1 && dx * dx + dy * dy <= radius * radius) {
    field[I(x, y)] = field[I(x, y)] + amount;
  }
}

__global__ void AddBrush(float* field, int cx, int cy, int radius, unsigned width, unsigned height, float amount) {
  const int dx = static_cast<int>(threadIdx.x) - radius;
  const int dy = static_cast<int>(threadIdx.y) - radius;
  const int x = cx + dx;
  const int y = cy + dy;

  if (x >= 1 && x < static_cast<int>(width) - 1 && y >= 1 && y < static_cast<int>(height) - 1 && dx * dx + dy * dy <= radius * radius) {
    field[I(x, y)] = cuda::std::clamp(field[I(x, y)] + amount, 0.0f, 255.0f);
  }
}

__global__ void WriteDensityToTexture(cudaSurfaceObject_t surfObj, const float* density, unsigned width, unsigned height) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < width && y < height) {
    // y coordinate ta3 el simulation grid yebda mel fo9 lel ta7t tsema na9alboh pcq OpenGL
    // yebda mel ta7t lel fo9
    const unsigned kSrcY = height - 1 - y;
    const float kT = cuda::std::clamp(density[I(x, kSrcY)] / 255.0f, 0.0f, 1.0f);
    const uchar4 kPixel = SampleColorRamp(cuda::std::pow(kT, 0.7f));

    surf2Dwrite(kPixel, surfObj, x * sizeof(uchar4), y);
  }
}
#undef I
}  // namespace kernel

namespace fluidsim {
namespace {
template <unsigned Iterations>
class FluidDomain2D {
 public:
  FluidDomain2D() = default;
  FluidDomain2D(unsigned width, unsigned height, float diffusion, float viscosity, float dt)
      : width_(width),
        height_(height),
        dt_(dt),
        diffusion_(diffusion),
        viscosity_(viscosity),
        old_density_(width, height),
        density_(width, height),
        pressure_(width, height),
        divergence_(width, height),
        u0_(width, height),
        u1_(width, height),
        scratch_scalar_(width, height),
        scratch_vector_(width, height) {
    Clear();
  }

  void Clear() {
    old_density_.Clear();
    density_.Clear();
    pressure_.Clear();
    divergence_.Clear();
    u0_.Clear();
    u1_.Clear();
    scratch_scalar_.Clear();
    scratch_vector_.Clear();
  }

  void AddDensity(unsigned x, unsigned y, float amount, int radius) {
    if (x >= width_ || y >= height_) {
      return;
    }

    const dim3 kBlockSize(2 * radius, 2 * radius);
    kernel::AddBrush<<<1, kBlockSize>>>(density_.Data(), static_cast<int>(x), static_cast<int>(y), radius, width_, height_, amount);
  }

  void AddVelocity(unsigned x, unsigned y, float2 amount, int radius) {
    if (x >= width_ || y >= height_) {
      return;
    }

    const dim3 kBlockSize(2 * radius, 2 * radius);
    kernel::AddBrush<<<1, kBlockSize>>>(u1_.Data(), static_cast<int>(x), static_cast<int>(y), radius, width_, height_, amount);
  }

  void Step() {
    DiffuseVector<Iterations>(u0_, u1_, scratch_vector_, viscosity_, dt_);
    Project<Iterations>(u0_, pressure_, divergence_, scratch_scalar_);

    AdvectVector(u1_, u0_, u0_, dt_);
    Project<Iterations>(u1_, pressure_, divergence_, scratch_scalar_);

    DiffuseScalar<Iterations>(old_density_, density_, scratch_scalar_, diffusion_, dt_);
    AdvectScalar(density_, old_density_, u1_, dt_);
  }

  [[nodiscard]]
  const float* Density() const { return density_.Data(); }

  [[nodiscard]]
  unsigned Width() const { return width_; }

  [[nodiscard]]
  unsigned Height() const { return height_; }

  void UpdateDiffusion(float val) { diffusion_ = val; }

  void UpdateViscosity(float val) { viscosity_ = val; }

  void UpdateDeltaTime(float val) { dt_ = val; }

  void Resize(unsigned width, unsigned height) {
    Destroy();
    width_ = width;
    height_ = height;
    old_density_ = device::ScalarField(width, height);
    density_ = device::ScalarField(width, height);
    pressure_ = device::ScalarField(width, height);
    divergence_ = device::ScalarField(width, height);
    u0_ = device::VectorField(width, height);
    u1_ = device::VectorField(width, height);
    scratch_scalar_ = device::ScalarField(width, height);
    scratch_vector_ = device::VectorField(width, height);
  }

  void Destroy() {
    old_density_.Destroy();
    density_.Destroy();
    pressure_.Destroy();
    divergence_.Destroy();
    u0_.Destroy();
    u1_.Destroy();
    scratch_scalar_.Destroy();
    scratch_vector_.Destroy();
  }

 private:
  unsigned width_{};
  unsigned height_{};
  float dt_{};
  float diffusion_{};
  float viscosity_{};
  device::ScalarField old_density_;
  device::ScalarField density_;
  device::ScalarField pressure_;
  device::ScalarField divergence_;
  device::VectorField u0_;
  device::VectorField u1_;
  device::ScalarField scratch_scalar_;
  device::VectorField scratch_vector_;
};

struct {
  FluidDomain2D<kMaxLinearSolverIterations> domain;
  bool running{false};
  struct {
    SDL_Window* handle{nullptr};
    int width{0};
    int height{0};
  } window;
  struct {
    SDL_GLContext context{nullptr};
    GLuint texture{0};
    GLuint framebuffer{0};
  } gl;
  cudaGraphicsResource_t cuda_texture{nullptr};
  struct {
    bool has_prev = false;
  } input_state;
  struct {
    ImGuiIO* io{nullptr};
    bool hide{false};
    bool update_simulation_size{false};
  } ui;
  struct {
    unsigned width{1920};
    unsigned height{1080};
    unsigned new_width{1920};
    unsigned new_height{1080};
    float diffusion{0.0001f};
    float viscosity{0.0001f};
    float delta_time{0.0001f};
    float dye_amount{100.f};
    int brush_raidus{10};
  } simulation;
} context{};
}  // namespace

int Initialize(int width, int height) {
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "Failed to initialize SDL: %s", SDL_GetError());
    return EXIT_FAILURE;
  }

  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  const float kMainDisplayScale = SDL_GetDisplayContentScale(SDL_GetPrimaryDisplay());
  context.window.handle = SDL_CreateWindow("GPU Accelerated 2D Fluid Simulation", width, height, SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
  if (!context.window.handle) {
    SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "Failed to create window: %s", SDL_GetError());
    return EXIT_FAILURE;
  }

  context.gl.context = SDL_GL_CreateContext(context.window.handle);
  if (!context.gl.context) {
    SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "Failed to create OpenGL context: %s", SDL_GetError());
    return EXIT_FAILURE;
  }
  SDL_GL_MakeCurrent(context.window.handle, context.gl.context);
  SDL_GL_SetSwapInterval(1);

  int version = gladLoadGL(SDL_GL_GetProcAddress);
  SDL_Log("OpenGL version: %d.%d\n", GLAD_VERSION_MAJOR(version), GLAD_VERSION_MINOR(version));
  SDL_Log("OpenGL renderer: %s", reinterpret_cast<const char*>(glGetString(GL_RENDERER)));

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  context.ui.io = &ImGui::GetIO();
  context.ui.io->ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
  ImGuiStyle& style = ImGui::GetStyle();
  ImGui::StyleColorsDark();
  style.FrameRounding = 3.0f;
  style.GrabRounding = 3.0f;
  style.ScaleAllSizes(kMainDisplayScale);
  style.FontScaleDpi = kMainDisplayScale;
  ImGui_ImplSDL3_InitForOpenGL(context.window.handle, context.gl.context);
  ImGui_ImplOpenGL3_Init(nullptr);

  glCreateTextures(GL_TEXTURE_2D, 1, &context.gl.texture);
  glBindTexture(GL_TEXTURE_2D, context.gl.texture);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, context.simulation.width, context.simulation.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
  glBindTexture(GL_TEXTURE_2D, 0);

  cudaGraphicsGLRegisterImage(&context.cuda_texture, context.gl.texture, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsWriteDiscard);

  glCreateFramebuffers(1, &context.gl.framebuffer);
  glNamedFramebufferTexture(context.gl.framebuffer, GL_COLOR_ATTACHMENT0, context.gl.texture, 0);

  context.running = true;
  context.window.width = width;
  context.window.height = height;
  context.domain = FluidDomain2D<kMaxLinearSolverIterations>(
    context.simulation.width,
    context.simulation.height,
    context.simulation.diffusion,
    context.simulation.viscosity,
    context.simulation.delta_time
    );

  glViewport(0, 0, width, height);

  return EXIT_SUCCESS;
}

bool IsRunning() {
  return context.running;
}

void Input() {
  SDL_Event event{};
  while (SDL_PollEvent(&event)) {
    ImGui_ImplSDL3_ProcessEvent(&event);
    switch (event.type) {
      case SDL_EVENT_QUIT:
        context.running = false;
        break;
      case SDL_EVENT_WINDOW_RESIZED: {
        glViewport(0, 0, event.window.data1, event.window.data2);
        context.window.width = event.window.data1;
        context.window.height = event.window.data2;
        break;
      }
      case SDL_EVENT_MOUSE_BUTTON_DOWN: {
        if (!context.ui.io->WantCaptureMouse && SDL_BUTTON_LEFT == event.button.button) {
          const auto x = static_cast<unsigned>(event.button.x / context.window.width * context.simulation.width);
          const auto y = static_cast<unsigned>(event.button.y / context.window.height * context.simulation.height);
          context.domain.AddDensity(x, y, context.simulation.dye_amount, context.simulation.brush_raidus);
        }
        break;
      }
      case SDL_EVENT_MOUSE_BUTTON_UP: {
        if (!context.ui.io->WantCaptureMouse && SDL_BUTTON_LEFT == event.button.button) {
          context.input_state.has_prev = false;
        }
        break;
      }
      case SDL_EVENT_MOUSE_MOTION: {
        if (!context.ui.io->WantCaptureMouse && event.motion.state & SDL_BUTTON_LMASK) {
          context.input_state.has_prev = true;
          const float dx = event.motion.xrel;
          const float dy = event.motion.yrel;
          const auto x = static_cast<unsigned>(event.motion.x / context.window.width * context.simulation.width);
          const auto y = static_cast<unsigned>(event.motion.y / context.window.height * context.simulation.height);

          context.domain.AddDensity(x, y, context.simulation.dye_amount, context.simulation.brush_raidus);
          context.domain.AddVelocity(x, y, float2{.x = dx, .y = dy}, context.simulation.brush_raidus);
        }
        break;
      }
      case SDL_EVENT_KEY_DOWN: {
        if (event.key.down && SDLK_C == event.key.key) {
          context.domain.Clear();
        }
        if (event.key.down && SDLK_H == event.key.key) {
          context.ui.hide = !context.ui.hide;
        }
        break;
      }
      default:
        break;
    }
  }
}

void Step() {
  if (context.ui.update_simulation_size) {
    context.simulation.width = context.simulation.new_width;
    context.simulation.height = context.simulation.new_height;

    cudaGraphicsUnregisterResource(context.cuda_texture);
    glDeleteFramebuffers(1, &context.gl.framebuffer);
    glDeleteTextures(1, &context.gl.texture);

    glCreateTextures(GL_TEXTURE_2D, 1, &context.gl.texture);
    glBindTexture(GL_TEXTURE_2D, context.gl.texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, context.simulation.width, context.simulation.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);

    cudaGraphicsGLRegisterImage(&context.cuda_texture, context.gl.texture, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsSurfaceLoadStore);

    glCreateFramebuffers(1, &context.gl.framebuffer);
    glNamedFramebufferTexture(context.gl.framebuffer, GL_COLOR_ATTACHMENT0, context.gl.texture, 0);

    context.ui.update_simulation_size = false;
    context.domain.Resize(context.simulation.width, context.simulation.height);
  }

  context.domain.Step();
}

void Render() {
  cudaGraphicsMapResources(1, &context.cuda_texture);

  cudaArray_t device_array;
  cudaGraphicsSubResourceGetMappedArray(&device_array, context.cuda_texture, 0, 0);

  cudaResourceDesc resource_desc{};
  resource_desc.resType = cudaResourceTypeArray;
  resource_desc.res.array.array = device_array;

  cudaSurfaceObject_t surface_object = 0;
  cudaCreateSurfaceObject(&surface_object, &resource_desc);

  constexpr dim3 kBlockDim(32, 32);
  const dim3 kGridDim((context.simulation.width + kBlockDim.x - 1) / kBlockDim.x, (context.simulation.height + kBlockDim.y - 1) / kBlockDim.y);
  kernel::WriteDensityToTexture<<<kGridDim, kBlockDim>>>(surface_object, context.domain.Density(), context.domain.Width(), context.domain.Height());

  cudaDestroySurfaceObject(surface_object);
  cudaGraphicsUnmapResources(1, &context.cuda_texture, nullptr);

  glBlitNamedFramebuffer(context.gl.framebuffer, 0, 0, 0, context.simulation.width, context.simulation.height, 0, 0, context.window.width, context.window.height, GL_COLOR_BUFFER_BIT, GL_LINEAR);

  ImGui_ImplOpenGL3_NewFrame();
  ImGui_ImplSDL3_NewFrame();
  ImGui::NewFrame();
  ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_FirstUseEver);
  if (!context.ui.hide) {
    if (ImGui::Begin("Menu", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_AlwaysAutoResize)) {
      if (ImGui::InputFloat("Diffusion", &context.simulation.diffusion, 0, 0, "%.4f")) {
        context.domain.UpdateDiffusion(context.simulation.diffusion);
      }
      if (ImGui::InputFloat("Viscosity", &context.simulation.viscosity, 0, 0, "%.4f")) {
        context.domain.UpdateViscosity(context.simulation.viscosity);
      }
      if (ImGui::InputFloat("Delta Time", &context.simulation.delta_time, 0, 0, "%.4f")) {
        context.domain.UpdateDeltaTime(context.simulation.delta_time);
      }
      ImGui::InputScalarN("Simulation Size", ImGuiDataType_U32, &context.simulation.new_width, 2);
      if (ImGui::Button("Update Size")) {
        context.ui.update_simulation_size = true;
      }
      ImGui::SliderFloat("Dye Amount", &context.simulation.dye_amount, 0.f, 255.f);
      ImGui::SliderInt("Brush Radius", &context.simulation.brush_raidus, 1, 15);

      ImGui::Text("Frame time %.3f ms/frame (%.1f FPS)", 1000.0f / context.ui.io->Framerate, context.ui.io->Framerate);
    }
    ImGui::End();
  }
  ImGui::Render();
  ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

  SDL_GL_SwapWindow(context.window.handle);
}

void Terminate() {
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplSDL3_Shutdown();
  ImGui::DestroyContext();
  context.domain.Destroy();

  cudaGraphicsUnregisterResource(context.cuda_texture);
  glDeleteFramebuffers(1, &context.gl.framebuffer);
  glDeleteTextures(1, &context.gl.texture);

  SDL_GL_DestroyContext(context.gl.context);
  SDL_DestroyWindow(context.window.handle);

  SDL_Quit();
}
}  // namespace fluidsim