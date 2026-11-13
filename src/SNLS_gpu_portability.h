#pragma once

#include <stdlib.h>

#ifdef __CUDACC__
#include <cuda_runtime_api.h>
#endif
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

// When compiling using the Nvidia/CUDA tools, nvcc defines the host, device, and global
// labels to identify the compilation target for a particular module. Routines that 
// are intended for the host need to be declared with __host__.  Similarly, routines 
// that are intended for the GPU need to be declared using __device__. Routines
// that are intended for both host and GPU need to be declared using both __host__ and
// __device__.
//
// For non-CUDA builds, we need to declare empty macros for portability.
//----------------------------------------------------------------------------------------

#if defined(__CUDACC__) || defined(__HIPCC__) 
#define __snls_gpu_active__
#define __snls_host__   __host__
#define __snls_device__ __device__
#define __snls_global__ __global__
#define __snls_hdev__   __host__ __device__
#else
#define __snls_host__
#define __snls_device__
#define __snls_global__
#define __snls_hdev__
#endif

// __CUDA_ARCH__ is defined when compiling for the device, the macro below is used
// to filter code that cannot be compiled for the device.
//----------------------------------------------------------------------------------------

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ > 0)) || defined(__HIP_DEVICE_COMPILE__)
#define __snls_device_only__      
#else
#define __snls_host_only__      
#endif

// Trial switches (MI300A bcc_e investigation, kit BCC_E_TRIALS.md): with
// -DSNLS_TRIAL_FN_MASK=<bits>, bit k gives function SNLS_TRIAL_FN_k (the list in that
// document) device attributes, in the device pass only (HIP). SNLS_TRIAL_FN_MODE=1:
// noinline; SNLS_TRIAL_FN_MODE=2 (default): noinline and optnone (that function is
// compiled without optimization, the rest as usual). Off by default.
// SNLS_TRIAL_FN_HOST applies them in host passes too (to test the switches on a CPU).
#if defined(SNLS_TRIAL_FN_MASK) && (defined(__HIP_DEVICE_COMPILE__) || defined(SNLS_TRIAL_FN_HOST))
#if defined(SNLS_TRIAL_FN_MODE) && (SNLS_TRIAL_FN_MODE == 1)
#define SNLS_TRIAL_FN_ATTR __attribute__((noinline))
#else
#define SNLS_TRIAL_FN_ATTR __attribute__((noinline, optnone))
#endif
#if ((SNLS_TRIAL_FN_MASK) >> 0) & 1
#define SNLS_TRIAL_FN_0 SNLS_TRIAL_FN_ATTR
#endif
#if ((SNLS_TRIAL_FN_MASK) >> 1) & 1
#define SNLS_TRIAL_FN_1 SNLS_TRIAL_FN_ATTR
#endif
#if ((SNLS_TRIAL_FN_MASK) >> 2) & 1
#define SNLS_TRIAL_FN_2 SNLS_TRIAL_FN_ATTR
#endif
#if ((SNLS_TRIAL_FN_MASK) >> 3) & 1
#define SNLS_TRIAL_FN_3 SNLS_TRIAL_FN_ATTR
#endif
#if ((SNLS_TRIAL_FN_MASK) >> 4) & 1
#define SNLS_TRIAL_FN_4 SNLS_TRIAL_FN_ATTR
#endif
#endif
#ifndef SNLS_TRIAL_FN_0
#define SNLS_TRIAL_FN_0
#endif
#ifndef SNLS_TRIAL_FN_1
#define SNLS_TRIAL_FN_1
#endif
#ifndef SNLS_TRIAL_FN_2
#define SNLS_TRIAL_FN_2
#endif
#ifndef SNLS_TRIAL_FN_3
#define SNLS_TRIAL_FN_3
#endif
#ifndef SNLS_TRIAL_FN_4
#define SNLS_TRIAL_FN_4
#endif
