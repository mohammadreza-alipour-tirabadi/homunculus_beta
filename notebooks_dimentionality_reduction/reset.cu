#include <cuda_runtime.h>
int main() {
    cudaSetDevice(1);          // change 0 to your stuck GPU's index
    cudaDeviceReset();
    return 0;
}
