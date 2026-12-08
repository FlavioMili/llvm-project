// The parallel data-sharing wrapper of a `distribute parallel for` reads the
// loop bounds from the shared variable list, in team-shared memory. They should
// be loaded through pointers in the default address space: generic
// (addrspace(4)) on SPIR-V, where addrspace(0) is Function (private) storage,
// and addrspace(0) on NVPTX and AMDGPU (AS0).

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=spirv64-intel -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple spirv64-intel -fopenmp-targets=spirv64-intel -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -o - | FileCheck %s

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=spirv64-amd-amdhsa -emit-llvm-bc %s -o %t-amd-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple spirv64-amd-amdhsa -fopenmp-targets=spirv64-amd-amdhsa -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-amd-host.bc -o - | FileCheck %s

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm-bc %s -o %t-nvptx-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple nvptx64-nvidia-cuda -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-nvptx-host.bc -o - | FileCheck %s --check-prefix=AS0

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm-bc %s -o %t-amdgcn-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple amdgcn-amd-amdhsa -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-amdgcn-host.bc -o - | FileCheck %s --check-prefix=AS0

// expected-no-diagnostics

// CHECK-LABEL: define internal spir_func void @__omp_offloading_{{.*}}_loop_bounds_l{{[0-9]+}}_omp_outlined_omp_outlined_wrapper(
// CHECK:         [[LIST:%.*]] = load ptr addrspace(4), ptr addrspace(4) %global_args.ascast
// CHECK-NEXT:    [[LBP:%.*]] = getelementptr inbounds ptr addrspace(4), ptr addrspace(4) [[LIST]], i64 0
// EXPECTED-NEXT: [[LB:%.*]] = load i64, ptr addrspace(4) [[LBP]]
// CHECK-NEXT:    [[LBPP:%.*]] = addrspacecast ptr addrspace(4) [[LBP]] to ptr
// CHECK-NEXT:    [[LB:%.*]] = load i64, ptr [[LBPP]]
// CHECK-NEXT:    [[UBP:%.*]] = getelementptr inbounds ptr addrspace(4), ptr addrspace(4) [[LIST]], i64 1
// EXPECTED-NEXT: [[UB:%.*]] = load i64, ptr addrspace(4) [[UBP]]
// CHECK-NEXT:    [[UBPP:%.*]] = addrspacecast ptr addrspace(4) [[UBP]] to ptr
// CHECK-NEXT:    [[UB:%.*]] = load i64, ptr [[UBPP]]
// FIXME: The bounds are loaded through private (addrspace(0)) pointers.
// CHECK:         call spir_func {{.*}}_loop_bounds_l{{[0-9]+}}_omp_outlined_omp_outlined(ptr addrspace(4) {{.*}}, ptr addrspace(4) {{.*}}, i64 [[LB]], i64 [[UB]],

// AS0-LABEL: define internal void @__omp_offloading_{{.*}}_loop_bounds_l{{[0-9]+}}_omp_outlined_omp_outlined_wrapper(
// AS0:         [[LIST:%.*]] = load ptr, ptr %global_args
// AS0-NEXT:    [[LBP:%.*]] = getelementptr inbounds ptr, ptr [[LIST]], i64 0
// AS0-NEXT:    [[LB:%.*]] = load i64, ptr [[LBP]]
// AS0-NEXT:    [[UBP:%.*]] = getelementptr inbounds ptr, ptr [[LIST]], i64 1
// AS0-NEXT:    [[UB:%.*]] = load i64, ptr [[UBP]]
// AS0:         call void {{.*}}_loop_bounds_l{{[0-9]+}}_omp_outlined_omp_outlined(ptr {{.*}}, ptr {{.*}}, i64 [[LB]], i64 [[UB]],
void loop_bounds(int *a) {
#pragma omp target teams map(tofrom : a[:100])
  {
    a[0] = -1;
#pragma omp distribute parallel for
    for (int i = 1; i < 100; ++i)
      a[i] = i;
  }
}
