#ifndef ARDA_DEVICE_KERNELS_H
#define ARDA_DEVICE_KERNELS_H

#ifdef ARDA_OPENCL
static const char device_kernels[] =
    "#ifdef DOUBLE\n"
    "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
    "typedef double real;\n"
    "#else\n"
    "typedef float real;\n"
    "#endif\n"
    "#pragma OPENCL FP_CONTRACT OFF\n"
    "__kernel void add(__global real *out, __global const real *a, __global const real *b) {\n"
    "    size_t i = get_global_id(0); out[i] = a[i] + b[i];\n"
    "}\n"
    "__kernel void axpy(__global real *out, __global const real *x, __global const real *y, real "
    "alpha) {\n"
    "    size_t i = get_global_id(0); out[i] = y[i] + alpha*x[i];\n"
    "}\n"
    "__kernel void sum(__global real *out, __global const real *x, uint n, __local real *scratch) "
    "{\n"
    "    uint i = get_local_id(0), width = get_local_size(0); real value = 0;\n"
    "    for (uint j = i; j < n; j += width) value += x[j];\n"
    "    scratch[i] = value; barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (uint step = width/2; step > 0; step /= 2) {\n"
    "        if (i < step) scratch[i] += scratch[i+step];\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    }\n"
    "    if (i == 0) out[0] = scratch[0];\n"
    "}\n"
    "__kernel void matmul(__global real *out, __global const real *a, __global const real *b,\n"
    "                     uint k, uint n) {\n"
    "    size_t i = get_global_id(0), row = i/n, col = i%n; real value = 0;\n"
    "    for (uint q = 0; q < k; ++q) value += a[row*k+q]*b[(size_t)q*n+col];\n"
    "    out[i] = value;\n"
    "}\n"
    "__kernel void spmv(__global real *out, __global const real *x, __global const uint *row,\n"
    "                   __global const uint *col, __global const real *values) {\n"
    "    size_t i = get_global_id(0); real value = 0;\n"
    "    for (uint j = row[i]; j < row[i+1]; ++j) value += values[j]*x[col[j]];\n"
    "    out[i] = value;\n"
    "}\n";
#endif

#endif
