# fluidsim

An interactive, GPU-accelerated 2D fluid simulation. The fluid solver runs entirely on the
GPU with CUDA, while SDL3, OpenGL, and Dear ImGui provide the window, rendering, and controls.

This project is an implementation of Jos Stam's [Real-Time Fluid Dynamics for Games](http://graphics.cs.cmu.edu/nsp/course/15-464/Fall09/papers/StamFluidforGames.pdf) and [Stable Fluids](https://graphicscomputing.fr/course/2026_2027/epita_ani3d/practice/content/05_fluids/a_stable_fluids/assets/stable_fluids.pdf)

Drag the mouse across the window to inject dye and momentum into the fluid; the smoke-like
flow is advected by the velocity field and rendered with a color ramp.

## Features

- Stable-fluids style solver: diffusion, semi-Lagrangian advection, and pressure projection
  for an incompressible velocity field.
- Jacobi linear solver with a fixed number of iterations (defined at compile time) for diffusion and pressure.
- Scalar density field (dye) rendered directly from device memory into an OpenGL texture via
  CUDA/OpenGL interop.
- Interactive ImGui panel for tuning simulation parameters at runtime.
- Mouse painting of both dye and velocity, with adjustable dye amount and brush radius.
- Vsynced render loop with an FPS readout.

## Controls

| Input | Action |
| --- | --- |
| Left click / drag | Add dye and velocity to the fluid at the cursor |
| `C` | Clear all simulation fields |
| `H` | Toggle the ImGui menu |
| Diffusion | Dye diffusion coefficient |
| Viscosity | Velocity diffusion coefficient |
| Delta Time | Simulation timestep |
| Dye Amount | Amount of dye injected per frame (0–255) |
| Brush Radius | Radius of the injection brush (1–15) |

Close the window (or quit with the platform shortcut) to exit.

## Requirements

- CMake 4.4 or newer.
- A CUDA toolkit with CUDA C++20 support (`CMAKE_CUDA_STANDARD 20`) and `nvcc`.
- An NVIDIA GPU and driver supporting CUDA, plus OpenGL 4.6 core profile.
- A C++ compiler; on MSVC the build enables `/Zc:preprocessor` for CUDA and C/C++ sources.
- The following dependencies are vendored under `deps/` and built by CMake; no separate
  installation is required:
  - SDL3 (windowing, input, OpenGL context)
  - glad (OpenGL function loader)
  - Dear ImGui with SDL3 and OpenGL3 backends

## Building

From the repository root:

```sh
cmake -S . -B build
cmake --build build --config Release
```

The executable `fluidsim` is produced in the build directory (for example,
`build/Release/fluidsim.exe` with a multi-config generator on Windows).

## Project structure

```
.
├── CMakeLists.txt          # CMake configuration, source lists, dependency targets
├── src/
│   ├── main.cu             # Entry point and the Initialize/Input/Step/Render loop
│   ├── fluidsim.cuh        # Public simulation API
│   ├── fluidsim.cu         # Window/OpenGL/CUDA setup, input, simulation domain, rendering, UI
│   ├── solver.cuh          # CUDA kernels and helpers for the fluid solver
│   ├── device_grid.cuh     # Device memory grid wrapper for scalar and vector fields
│   └── float2.inl          # Host/device arithmetic operators for float2
└── deps/
    ├── SDL/                # SDL3
    ├── glad/               # OpenGL loader
    └── imgui/              # Dear ImGui and its SDL3/OpenGL3 backends
```

## How it works

`main.cu` drives a simple frame loop:

1. `Initialize(width, height)` creates a 1280x720 by default SDL3 window with an OpenGL 4.6 core
   context, loads OpenGL through glad, initializes ImGui, registers an OpenGL texture with
   CUDA, and allocates the simulation grids. The simulation starts with a default resultion of 1920x1080 pixels.
2. `Input()` polls SDL events. Mouse motion with the left button held adds dye to the density
   field and velocity to the velocity field; keyboard shortcuts clear the fields or hide the UI.
3. `Step()` advances the fluid state. Each step diffuses velocity, projects it to a
   divergence-free field, advects velocity, projects again, then diffuses and advects the dye
   density.
4. `Render()` maps the OpenGL texture into CUDA, writes the density field to it with a color
   ramp kernel, blits the texture to the screen with bilinear filtering (`GL_LINEAR`), and
   draws the ImGui overlay.
5. `Terminate()` shuts down ImGui, frees device grids and CUDA/OpenGL resources, and closes
   the window.

The fluid state is stored in device grids (`device::ScalarField` / `device::VectorField`)
with one cell per simulation pixel. Boundary conditions are applied after each kernel pass,
and the Jacobi solver iterates 30 times per linear solve.

## Notes

- The simulation grid is allocated at the initial window size; resizing the window currently
  only updates the viewport, not the device grids.
- The final blit to the screen uses bilinear filtering (`GL_LINEAR`), so the dye texture is
  smoothly interpolated rather than pixelated.
