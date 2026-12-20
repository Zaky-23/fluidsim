#include "fluidsim.cuh"

int main() {
  fluidsim::Initialize(1280, 720);

  while (fluidsim::IsRunning()) {
    fluidsim::Input();
    fluidsim::Step();
    fluidsim::Render();
  }

  fluidsim::Terminate();
  return 0;
}