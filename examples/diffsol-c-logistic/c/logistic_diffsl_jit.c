/*
 * Solve the logistic equation dy/dt = r y (1 - y), y(0) = 0.1, from DiffSL code that the
 * library compiles at run time (JIT). The program compares the solution with the exact solution
 * and returns a non-zero exit code if they do not agree.
 *
 * The library must have a JIT backend, for example the Cranelift backend. The program uses
 * Cranelift if the library has it, otherwise LLVM. To select the backend, set the environment
 * variable DIFFSOL_JIT_BACKEND to "cranelift" or "llvm".
 *
 * Build diffsol-c, then compile and link this file. From the root of the workspace:
 *
 *   cargo build -p diffsol-c --release --features diffsl-cranelift
 *   cc examples/diffsol-c-logistic/c/logistic_diffsl_jit.c -I target/release/include \
 *      -L target/release -ldiffsol_c -lm -Wl,-rpath,target/release -o logistic_diffsl_jit
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "diffsol.h"

#if !defined(DIFFSOL_DIFFSL_CRANELIFT) && !defined(DIFFSOL_DIFFSL_LLVM)
#error "diffsol-c was built without a JIT backend: enable diffsl-cranelift or diffsl-llvm"
#endif

/* ANCHOR: code */
/* The model in DiffSL. `in_i` are the parameters, `u_i` the state, `F_i` the right-hand side
 * and `out_i` the output. */
static const char *CODE = "in_i { r = 1 }\n"
                          "u_i { y = 0.1 }\n"
                          "F_i { r * y * (1 - y) }\n"
                          "out_i { y }\n";
/* ANCHOR_END: code */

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
    /* ANCHOR: create */
    /* Use Cranelift if the library has it, otherwise LLVM. The environment variable
     * DIFFSOL_JIT_BACKEND can select a different backend. */
#if defined(DIFFSOL_DIFFSL_CRANELIFT)
    int32_t backend = DIFFSOL_JIT_BACKEND_TYPE_CRANELIFT;
#else
    int32_t backend = DIFFSOL_JIT_BACKEND_TYPE_LLVM;
#endif
    const char *requested = getenv("DIFFSOL_JIT_BACKEND");
    if (requested != NULL && strcmp(requested, "llvm") == 0) {
        backend = DIFFSOL_JIT_BACKEND_TYPE_LLVM;
    } else if (requested != NULL && strcmp(requested, "cranelift") == 0) {
        backend = DIFFSOL_JIT_BACKEND_TYPE_CRANELIFT;
    }
    printf("JIT backend: %s\n", diffsol_jit_backend_type_name(backend));

    OdeWrapper *ode = diffsol_ode_new_jit(CODE, backend, DIFFSOL_MATRIX_TYPE_NALGEBRA_DENSE,
                                          DIFFSOL_LINEAR_SOLVER_TYPE_DEFAULT,
                                          DIFFSOL_ODE_SOLVER_TYPE_BDF, 0, 1);
    if (ode == NULL) {
        return fail("diffsol_ode_new_jit");
    }
    /* ANCHOR_END: create */
    diffsol_ode_set_rtol(ode, 1e-8);
    diffsol_ode_set_atol(ode, 1e-8);

    /* ANCHOR: solve */
    const double params[] = {2.0}; /* r */
    const double t_eval[] = {0.0, 0.5, 1.0, 2.0, 4.0};
    const size_t n_eval = sizeof(t_eval) / sizeof(t_eval[0]);

    /* Views of the inputs. params is [1, 1]: 1 lane of 1 value, which all the lanes of the ODE
     * use. t_eval is [n_eval]. */
    const size_t params_shape[] = {1, 1};
    TensorView params_view, t_eval_view;
    if (diffsol_tensor_view_col_major((const uint8_t *)params, DIFFSOL_SCALAR_TYPE_F64, 2,
                                      params_shape, DIFFSOL_MATRIX_TYPE_NALGEBRA_DENSE, 0,
                                      &params_view) != DIFFSOL_OK ||
        diffsol_tensor_view_col_major((const uint8_t *)t_eval, DIFFSOL_SCALAR_TYPE_F64, 1, &n_eval,
                                      DIFFSOL_MATRIX_TYPE_NALGEBRA_DENSE, 0,
                                      &t_eval_view) != DIFFSOL_OK) {
        diffsol_ode_free(ode);
        return fail("diffsol_tensor_view_col_major");
    }
    SolutionWrapper *solution = NULL;
    if (diffsol_ode_solve_dense(ode, &params_view, &t_eval_view, &solution) != DIFFSOL_OK) {
        diffsol_ode_free(ode);
        return fail("diffsol_ode_solve_dense");
    }

    /* ys is an (nout x n_eval x nbatch) array. Read it with its strides, which are in bytes. */
    Tensor *ys = NULL;
    if (diffsol_solution_wrapper_get_ys(solution, &ys) != DIFFSOL_OK) {
        diffsol_solution_wrapper_free(solution);
        diffsol_ode_free(ode);
        return fail("diffsol_solution_wrapper_get_ys");
    }
    const uint8_t *data_ptr = diffsol_tensor_ptr(ys);
    const size_t col_stride = diffsol_tensor_stride(ys, 1);

    int status = 0;
    printf("%8s %14s %14s\n", "t", "y", "exact");
    for (size_t j = 0; j < diffsol_tensor_dim(ys, 1); j++) {
        const double y = *(const double *)(data_ptr + j * col_stride);
        const double expected = exact(params[0], t_eval[j]);
        printf("%8.3f %14.8f %14.8f\n", t_eval[j], y, expected);
        if (fabs(y - expected) > 1e-5) {
            status = 1;
        }
    }

    diffsol_tensor_free(ys);
    diffsol_solution_wrapper_free(solution);
    diffsol_ode_free(ode);
    /* ANCHOR_END: solve */
    if (status != 0) {
        fprintf(stderr, "the solution does not agree with the exact solution\n");
    }
    return status;
}
