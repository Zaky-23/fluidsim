#ifndef FLUIDSIM_SIMULATION_CUH_
#define FLUIDSIM_SIMULATION_CUH_

namespace fluidsim {
int Initialize(int width, int height);
bool IsRunning();
void Input();
void Step();
void Render();
void Terminate();
}  // namespace fluidsim

#endif  // FLUIDSIM_SIMULATION_CUH_
