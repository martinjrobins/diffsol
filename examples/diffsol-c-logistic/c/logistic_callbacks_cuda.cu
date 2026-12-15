/*
 * Solve the logistic equation dy/dt = r y (1 - y), y(0) = 0.1, on an NVIDIA GPU, with equations
 * that C callbacks give. Each callback launches a CUDA kernel. The program solves two lanes (two
 * values of r) at the same time, compares the solution with the exact solution, and returns a
 * non-zero exit code if they do not agree.
 *
 * Build diffsol-c with the `cuda` feature, then compile and link this file with nvcc against the
 * library and the generated header in target/<profile>/include. From the root of the workspace:
 *
 *   cargo build -p diffsol-c --release --features cuda
 *   nvcc examples/diffsol-c-logistic/c/logistic_callbacks_cuda.cu -I target/release/include \
 *      -L target/release -ldiffsol_c -Xlinker -rpath,target/release -o logistic_callbacks_cuda
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cuda.h> /* before diffsol.h, which uses its CUdevice and CUstream */
#include <cuda_runtime.h>

#include "diffsol.h"

/* ANCHOR: callbacks */
/* The views of a CUDA ODE point to device memory. Each kernel gets the views by value (the
 * pointers that a callback gets are in host memory). Element i of lane (k, b) is at
 * ptr + i * strides[0] + k * strides[1] + b * strides[2], in bytes. */
__device__ double at(const TensorView &v, size_t i, size_t k, size_t b) {
    return *(const double *)(v.ptr + i * v.strides[0] + k * v.strides[1] + b * v.strides[2]);
}

__device__ double *at_mut(const TensorViewMut &v, size_t i, size_t k, size_t b) {
    return (double *)(v.ptr + i * v.strides[0] + k * v.strides[1] + b * v.strides[2]);
}

/* One thread for each lane (k, b) of y, which is [1, nk, nb]. */
#define LANE(y)                                                                                 \
    size_t nk = (y).shape[1], nb = (y).shape[2];                                                \
    size_t lane = blockIdx.x * blockDim.x + threadIdx.x;                                         \
    if (lane >= nk * nb) return;                                                                 \
    size_t k = lane % nk, b = lane / nk;

__global__ void rhs_kernel(TensorView x, TensorView p, TensorViewMut y) {
    LANE(y)
    double xi = at(x, 0, k, b);
    *at_mut(y, 0, k, b) = at(p, 0, k, b) * xi * (1.0 - xi);
}

__global__ void rhs_jac_kernel(TensorView x, TensorView p, TensorView v, TensorViewMut y) {
    LANE(y)
    *at_mut(y, 0, k, b) = at(p, 0, k, b) * (1.0 - 2.0 * at(x, 0, k, b)) * at(v, 0, k, b);
}

__global__ void init_kernel(TensorViewMut y) {
    LANE(y)
    *at_mut(y, 0, k, b) = 0.1;
}

/* Launch `kernel` over the lanes of y, on the stream of y (the stream that diffsol uses). Do not
 * wait for the kernel: diffsol orders its own work after it on the same stream. */
#define LAUNCH(kernel, y, ...)                                                                   \
    do {                                                                                         \
        unsigned blocks = (unsigned)(((y)->shape[1] * (y)->shape[2] + 127) / 128);              \
        kernel<<<blocks, 128, 0, (cudaStream_t)(y)->device.stream>>>(__VA_ARGS__);              \
        return cudaGetLastError() != cudaSuccess; /* 0 is success */                            \
    } while (0)

static int32_t rhs(const TensorView *x, const TensorView *p, double t, TensorViewMut *y,
                   void *user_data) {
    (void)t;
    (void)user_data;
    LAUNCH(rhs_kernel, y, *x, *p, *y);
}

static int32_t rhs_jac(const TensorView *x, const TensorView *p, double t, const TensorView *v,
                       TensorViewMut *y, void *user_data) {
    (void)t;
    (void)user_data;
    LAUNCH(rhs_jac_kernel, y, *x, *p, *v, *y);
}

static int32_t init(const TensorView *p, double t, TensorViewMut *y, void *user_data) {
    (void)p;
    (void)t;
    (void)user_data;
    LAUNCH(init_kernel, y, *y);
}
/* ANCHOR_END: callbacks */

static double exact(double r, double t) {
    const double y0 = 0.1;
    return y0 * exp(r * t) / (1.0 - y0 + y0 * exp(r * t));
}

static int fail(const char *what) {
    const char *message = diffsol_last_error_message();
    fprintf(stderr, "%s failed: %s\n", what, message ? message : "(no message)");
    return 1;
}

int main(void) {
    const int32_t device = 0;
    const size_t nbatch = 2;

    /* ANCHOR: create */
    DiffsolOdeCallbacksF64 callbacks;
    memset(&callbacks, 0, sizeof(callbacks));
    callbacks.nstates = 1;
    callbacks.nparams = 1;
    callbacks.rhs = rhs;
    callbacks.rhs_jac = rhs_jac;
    callbacks.init = init;

    OdeWrapper *ode = diffsol_ode_new_callbacks_f64(&callbacks, DIFFSOL_MATRIX_TYPE_CUDA_DENSE,
                                                    DIFFSOL_LINEAR_SOLVER_TYPE_DEFAULT,
                                                    DIFFSOL_ODE_SOLVER_TYPE_BDF, nbatch, device);
    if (ode == NULL) {
        return fail("diffsol_ode_new_callbacks_f64");
    }
    /* ANCHOR_END: create */
    diffsol_ode_set_rtol(ode, 1e-8);
    diffsol_ode_set_atol(ode, 1e-8);

    /* ANCHOR: solve */
    /* The params of a CUDA ODE are in device memory: one value of r for each lane. */
    const double params[] = {1.0, 2.0};
    double *d_params = NULL;
    if (cudaMalloc(&d_params, sizeof(params)) != cudaSuccess ||
        cudaMemcpy(d_params, params, sizeof(params), cudaMemcpyHostToDevice) != cudaSuccess) {
        diffsol_ode_free(ode);
        fprintf(stderr, "cannot copy the params to the device\n");
        return 1;
    }
    /* The times can be in host or device memory. */
    const double t_eval[] = {0.0, 0.5, 1.0, 2.0, 4.0};
    const size_t n_eval = sizeof(t_eval) / sizeof(t_eval[0]);

    const size_t params_shape[] = {1, nbatch};
    TensorView params_view, t_eval_view;
    if (diffsol_tensor_view_col_major((const uint8_t *)d_params, DIFFSOL_SCALAR_TYPE_F64, 2,
                                      params_shape, DIFFSOL_MATRIX_TYPE_CUDA_DENSE, device,
                                      &params_view) != DIFFSOL_OK ||
        diffsol_tensor_view_col_major((const uint8_t *)t_eval, DIFFSOL_SCALAR_TYPE_F64, 1, &n_eval,
                                      DIFFSOL_MATRIX_TYPE_NALGEBRA_DENSE, 0,
                                      &t_eval_view) != DIFFSOL_OK) {
        cudaFree(d_params);
        diffsol_ode_free(ode);
        return fail("diffsol_tensor_view_col_major");
    }
    SolutionWrapper *solution = NULL;
    int32_t solved = diffsol_ode_solve_dense(ode, &params_view, &t_eval_view, &solution);
    cudaFree(d_params); /* diffsol copies the params, so they can be freed after the call */
    if (solved != DIFFSOL_OK) {
        diffsol_ode_free(ode);
        return fail("diffsol_ode_solve_dense");
    }

    /* ys is an (nout x n_eval x nbatch) array in device memory. Copy it to the host, then read
     * it with its strides, which are in bytes. */
    Tensor *ys = NULL;
    if (diffsol_solution_wrapper_get_ys(solution, &ys) != DIFFSOL_OK) {
        diffsol_solution_wrapper_free(solution);
        diffsol_ode_free(ode);
        return fail("diffsol_solution_wrapper_get_ys");
    }
    const size_t col_stride = diffsol_tensor_stride(ys, 1);
    const size_t lane_stride = diffsol_tensor_stride(ys, 2);
    const size_t bytes = lane_stride * diffsol_tensor_dim(ys, 2);
    uint8_t *host = (uint8_t *)malloc(bytes);
    int status = host == NULL ||
                 cudaMemcpy(host, diffsol_tensor_ptr(ys), bytes, cudaMemcpyDeviceToHost) != cudaSuccess;
    if (status != 0) {
        fprintf(stderr, "cannot copy the solution to the host\n");
    }

    printf("%8s %6s %14s %14s\n", "t", "r", "y", "exact");
    for (size_t b = 0; status == 0 && b < nbatch; b++) {
        for (size_t j = 0; j < diffsol_tensor_dim(ys, 1); j++) {
            const double y = *(const double *)(host + j * col_stride + b * lane_stride);
            const double expected = exact(params[b], t_eval[j]);
            printf("%8.3f %6.2f %14.8f %14.8f\n", t_eval[j], params[b], y, expected);
            if (fabs(y - expected) > 1e-5) {
                status = 1;
            }
        }
    }

    free(host);
    diffsol_tensor_free(ys);
    diffsol_solution_wrapper_free(solution);
    diffsol_ode_free(ode);
    /* ANCHOR_END: solve */
    if (status != 0) {
        fprintf(stderr, "the solution does not agree with the exact solution\n");
    }
    return status;
}
