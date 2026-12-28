/*
 * The gradient and the Hessian of a loss on the solution of the logistic equation
 * dy/dt = r y (1 - y), y(0) = 0.1, with the second-order adjoint and equations that C callbacks
 * give. The program compares them with the exact values and returns a non-zero exit code if they do
 * not agree.
 *
 * The library needs no DiffSL backend. From the root of the workspace:
 *
 *   cargo build -p diffsol-c --release
 *   cc examples/diffsol-c-logistic/c/logistic_callbacks_second_order.c -I target/release/include \
 *      -L target/release -ldiffsol_c -lm -Wl,-rpath,target/release \
 *      -o logistic_callbacks_second_order
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "diffsol.h"

#define NT 4

/* The address of the value of lane (k, b). All the vectors of this model have one value for each
 * lane, see logistic_callbacks.c for the general case. */
static const double *at(const TensorView *v, size_t k, size_t b) {
    return (const double *)(v->ptr + k * v->strides[1] + b * v->strides[2]);
}

static double *at_mut(TensorViewMut *v, size_t k, size_t b) {
    return (double *)(v->ptr + k * v->strides[1] + b * v->strides[2]);
}

/* rhs: F = r x (1 - x) */
static int32_t rhs(const TensorView *x, const TensorView *p, double t, TensorViewMut *y,
                   void *user_data) {
    (void)t;
    (void)user_data;
    for (size_t b = 0; b < y->shape[2]; b++) {
        for (size_t k = 0; k < y->shape[1]; k++) {
            *at_mut(y, k, b) = *at(p, k, b) * *at(x, k, b) * (1.0 - *at(x, k, b));
        }
    }
    return 0;
}

/* The first derivatives: y = F_x v, y = F_p v, y = -F_x^T v and y = -F_p^T v. */
static int32_t rhs_jac(const TensorView *x, const TensorView *p, double t, const TensorView *v,
                       TensorViewMut *y, void *user_data) {
    (void)t;
    (void)user_data;
    for (size_t b = 0; b < y->shape[2]; b++) {
        for (size_t k = 0; k < y->shape[1]; k++) {
            *at_mut(y, k, b) = *at(p, k, b) * (1.0 - 2.0 * *at(x, k, b)) * *at(v, k, b);
        }
    }
    return 0;
}

static int32_t rhs_sens(const TensorView *x, const TensorView *p, double t, const TensorView *v,
                        TensorViewMut *y, void *user_data) {
    (void)p;
    (void)t;
    (void)user_data;
    for (size_t b = 0; b < y->shape[2]; b++) {
        for (size_t k = 0; k < y->shape[1]; k++) {
            *at_mut(y, k, b) = *at(x, k, b) * (1.0 - *at(x, k, b)) * *at(v, k, b);
        }
    }
    return 0;
}

static int32_t rhs_adjoint(const TensorView *x, const TensorView *p, double t, const TensorView *v,
                           TensorViewMut *y, void *user_data) {
    (void)t;
    (void)user_data;
    for (size_t b = 0; b < y->shape[2]; b++) {
        for (size_t k = 0; k < y->shape[1]; k++) {
            *at_mut(y, k, b) = -*at(p, k, b) * (1.0 - 2.0 * *at(x, k, b)) * *at(v, k, b);
        }
    }
    return 0;
}

static int32_t rhs_sens_adjoint(const TensorView *x, const TensorView *p, double t,
                                const TensorView *v, TensorViewMut *y, void *user_data) {
    (void)p;
    (void)t;
    (void)user_data;
    for (size_t b = 0; b < y->shape[2]; b++) {
        for (size_t k = 0; k < y->shape[1]; k++) {
            *at_mut(y, k, b) = -*at(x, k, b) * (1.0 - *at(x, k, b)) * *at(v, k, b);
        }
    }
    return 0;
}

/* ANCHOR: callbacks */
/* y = -(F_xx[u] + F_xp[v])^T w, with F_xx = -2 r and F_xp = 1 - 2 x. u is a direction of the
 * state, and v is a direction of the parameters. */
static int32_t rhs_hess_adjoint(const TensorView *x, const TensorView *p, double t,
                                const TensorView *w, const TensorView *u, const TensorView *v,
                                TensorViewMut *y, void *user_data) {
    (void)t;
    (void)user_data;
    for (size_t b = 0; b < y->shape[2]; b++) {
        for (size_t k = 0; k < y->shape[1]; k++) {
            const double fxx = -2.0 * *at(p, k, b), fxp = 1.0 - 2.0 * *at(x, k, b);
            *at_mut(y, k, b) = -(fxx * *at(u, k, b) + fxp * *at(v, k, b)) * *at(w, k, b);
        }
    }
    return 0;
}

/* y = -(F_px[u] + F_pp[v])^T w, with F_pp = 0 */
static int32_t rhs_sens_hess_adjoint(const TensorView *x, const TensorView *p, double t,
                                     const TensorView *w, const TensorView *u, const TensorView *v,
                                     TensorViewMut *y, void *user_data) {
    (void)p;
    (void)t;
    (void)v;
    (void)user_data;
    for (size_t b = 0; b < y->shape[2]; b++) {
        for (size_t k = 0; k < y->shape[1]; k++) {
            *at_mut(y, k, b) = -(1.0 - 2.0 * *at(x, k, b)) * *at(u, k, b) * *at(w, k, b);
        }
    }
    return 0;
}
/* ANCHOR_END: callbacks */

/* The initial state does not depend on r, so its derivatives are zero. */
static int32_t init(const TensorView *p, double t, TensorViewMut *y, void *user_data) {
    (void)p;
    (void)t;
    (void)user_data;
    for (size_t b = 0; b < y->shape[2]; b++) {
        for (size_t k = 0; k < y->shape[1]; k++) {
            *at_mut(y, k, b) = 0.1;
        }
    }
    return 0;
}

static int32_t init_zero_mul(const TensorView *p, double t, const TensorView *v, TensorViewMut *y,
                             void *user_data) {
    (void)p;
    (void)t;
    (void)v;
    (void)user_data;
    for (size_t b = 0; b < y->shape[2]; b++) {
        for (size_t k = 0; k < y->shape[1]; k++) {
            *at_mut(y, k, b) = 0.0;
        }
    }
    return 0;
}

static int32_t init_zero_hess(const TensorView *p, double t, const TensorView *w,
                              const TensorView *v, TensorViewMut *y, void *user_data) {
    (void)p;
    (void)t;
    (void)w;
    (void)v;
    (void)user_data;
    for (size_t b = 0; b < y->shape[2]; b++) {
        for (size_t k = 0; k < y->shape[1]; k++) {
            *at_mut(y, k, b) = 0.0;
        }
    }
    return 0;
}

static int fail(const char *what) {
    const char *message = diffsol_last_error_message();
    fprintf(stderr, "%s failed: %s\n", what, message ? message : "(no message)");
    return 1;
}

/* A view of a column-major array of doubles in host memory. */
static int32_t view(const double *data, size_t ndim, const size_t *shape, TensorView *out) {
    return diffsol_tensor_view_col_major((const uint8_t *)data, DIFFSOL_SCALAR_TYPE_F64, ndim,
                                         shape, DIFFSOL_MATRIX_TYPE_NALGEBRA_DENSE, 0, out);
}

int main(void) {
    /* ANCHOR: create */
    DiffsolOdeCallbacksF64 callbacks;
    memset(&callbacks, 0, sizeof(callbacks));
    callbacks.nstates = 1;
    callbacks.nparams = 1;
    callbacks.rhs = rhs;
    callbacks.rhs_jac = rhs_jac;
    callbacks.rhs_sens = rhs_sens;
    callbacks.rhs_adjoint = rhs_adjoint;
    callbacks.rhs_sens_adjoint = rhs_sens_adjoint;
    callbacks.rhs_hess_adjoint = rhs_hess_adjoint;
    callbacks.rhs_sens_hess_adjoint = rhs_sens_hess_adjoint;
    callbacks.init = init;
    callbacks.init_sens = init_zero_mul;
    callbacks.init_sens_adjoint = init_zero_mul;
    callbacks.init_sens_hess_adjoint = init_zero_hess;

    OdeWrapper *ode = diffsol_ode_new_callbacks_f64(&callbacks, DIFFSOL_MATRIX_TYPE_NALGEBRA_DENSE,
                                                    DIFFSOL_LINEAR_SOLVER_TYPE_DEFAULT,
                                                    DIFFSOL_ODE_SOLVER_TYPE_BDF, 1, 0);
    if (ode == NULL) {
        return fail("diffsol_ode_new_callbacks_f64");
    }
    /* ANCHOR_END: create */
    diffsol_ode_set_rtol(ode, 1e-8);
    diffsol_ode_set_atol(ode, 1e-8);

    const double params[] = {2.0}; /* r */
    const double t_eval[NT] = {0.25, 0.5, 0.75, 1.0};
    const size_t params_shape[] = {1, 1};
    const size_t t_eval_shape[] = {NT};
    TensorView params_view, t_eval_view;
    if (view(params, 2, params_shape, &params_view) != DIFFSOL_OK ||
        view(t_eval, 1, t_eval_shape, &t_eval_view) != DIFFSOL_OK) {
        return fail("diffsol_tensor_view_col_major");
    }

    /* The forward pass. The seed is NULL, so the directions are the parameters. */
    SolutionWrapper *solution = NULL;
    Adjoint2CheckpointWrapper *checkpoint = NULL;
    if (diffsol_ode_solve_adjoint2_fwd(ode, &params_view, &t_eval_view, NULL, &solution,
                                       &checkpoint) != DIFFSOL_OK) {
        return fail("diffsol_ode_solve_adjoint2_fwd");
    }

    /* The loss is the sum of y^2 / 2 over the times. Its first derivatives with respect to y are
     * ys, an (nout x nt x nbatch) array. Its second derivatives are one (nout x nout) block for
     * each time. */
    Tensor *ys = NULL;
    TensorView dgdu, d2gdu2;
    const double ones[NT] = {1.0, 1.0, 1.0, 1.0};
    const size_t d2gdu2_shape[] = {1, NT, 1};
    if (diffsol_solution_wrapper_get_ys(solution, &ys) != DIFFSOL_OK ||
        diffsol_tensor_view(ys, &dgdu) != DIFFSOL_OK ||
        view(ones, 3, d2gdu2_shape, &d2gdu2) != DIFFSOL_OK) {
        return fail("the inputs of the backward pass");
    }

    /* The backward pass: the gradient of the loss (nparams x 1 x nbatch), and the products of its
     * Hessian with the directions (nparams x ndirections x nbatch). */
    Tensor *gradient = NULL, *products = NULL;
    if (diffsol_ode_solve_adjoint2_bkwd(ode, checkpoint, &dgdu, &d2gdu2, &gradient, &products) !=
        DIFFSOL_OK) {
        return fail("diffsol_ode_solve_adjoint2_bkwd");
    }
    const double dloss = *(const double *)diffsol_tensor_ptr(gradient);
    const double d2loss = *(const double *)diffsol_tensor_ptr(products);

    diffsol_tensor_free(gradient);
    diffsol_tensor_free(products);
    diffsol_tensor_free(ys);
    diffsol_adjoint2_checkpoint_free(checkpoint);
    diffsol_solution_wrapper_free(solution);
    diffsol_ode_free(ode);

    double exact_dloss = 0.0, exact_d2loss = 0.0;
    for (size_t j = 0; j < NT; j++) {
        const double t = t_eval[j], y0 = 0.1, e = exp(params[0] * t);
        const double y = y0 * e / (1.0 - y0 + y0 * e);
        const double dy = t * y * (1.0 - y);
        const double d2y = t * dy * (1.0 - 2.0 * y);
        exact_dloss += y * dy;
        exact_d2loss += dy * dy + y * d2y;
    }
    printf("gradient %12.8f (exact %12.8f)\n", dloss, exact_dloss);
    printf("hessian  %12.8f (exact %12.8f)\n", d2loss, exact_d2loss);
    if (fabs(dloss - exact_dloss) > 1e-4 || fabs(d2loss - exact_d2loss) > 1e-4) {
        fprintf(stderr, "the derivatives do not agree with the exact values\n");
        return 1;
    }
    return 0;
}
