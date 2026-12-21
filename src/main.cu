#include "fluidsim.cuh"

int main() {
  if (fluidsim::Initialize(1280, 720)) {
    return 1;
  }

  while (fluidsim::IsRunning()) {
    fluidsim::Input();
    fluidsim::Step();
    fluidsim::Render();
  }

  fluidsim::Terminate();
  return 0;
}