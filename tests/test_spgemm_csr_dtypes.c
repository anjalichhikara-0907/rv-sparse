/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * rvsp_spgemm_csr() must give the same output structure for every data type
 * it accepts. Each fixture is run as FP32, FP64 and INT8 (-> INT32); the
 * structure must match the hand-computed product exactly, including entries
 * that cancel to zero, and the values must match it too.
 *
 * All fixture values are small integers, so every product is exact in each
 * data type.
 */

#include <stdio.h>
#include <stdlib.h>

#include "rv_sparse.h"
#include "csr_fixtures.h"

static int failures = 0;
static int checks = 0;
static int skipped = 0;

static void check(int cond, const char *fx, const char *dt, const char *what)
{
    checks++;
    if (!cond)
    {
        failures++;
        printf("    FAIL  %s %s: %s\n", fx, dt, what);
    }
}

static void *convert(const float *v, int32_t n, rvsp_dtype_t dt)
{
    size_t sz = dt == RVSP_DTYPE_FP64 ? sizeof(double)
                : dt == RVSP_DTYPE_INT8 ? sizeof(int8_t)
                                        : sizeof(float);
    void *out = malloc((size_t)(n > 0 ? n : 1) * sz);
    for (int32_t i = 0; i < n; i++)
    {
        if (dt == RVSP_DTYPE_FP64)
            ((double *)out)[i] = (double)v[i];
        else if (dt == RVSP_DTYPE_INT8)
            ((int8_t *)out)[i] = (int8_t)v[i];
        else
            ((float *)out)[i] = v[i];
    }
    return out;
}

static double value_at(const void *v, int32_t i, rvsp_dtype_t out_dt)
{
    if (out_dt == RVSP_DTYPE_FP64)
        return ((const double *)v)[i];
    if (out_dt == RVSP_DTYPE_INT32)
        return (double)((const int32_t *)v)[i];
    return (double)((const float *)v)[i];
}

static void make(rvsp_csr_matrix_t *m, const rvsp_fx_csr_t *f, void *vals,
                 rvsp_dtype_t dt)
{
    rvsp_csr_create(m, f->rows, f->cols, f->nnz, (int32_t *)f->row_ptr,
                    (int32_t *)f->col_idx, vals, dt);
}

static void run(const rvsp_fx_pair_t *p, rvsp_backend_t backend,
                rvsp_dtype_t in_dt, rvsp_dtype_t out_dt, const char *dt_name)
{
    void *av = convert(p->a.values, p->a.nnz, in_dt);
    void *bv = convert(p->b.values, p->b.nnz, in_dt);
    rvsp_csr_matrix_t A, B, C = {0};
    make(&A, &p->a, av, in_dt);
    make(&B, &p->b, bv, in_dt);

    rvsp_spgemm_options_t o = {backend, in_dt, out_dt};
    rvsp_status_t st = rvsp_spgemm_csr(&A, &B, &C, &o);

    if (st == RVSP_ERROR_UNSUPPORTED_BACKEND)
    {
        skipped++;
        printf("    SKIP  %s %s: backend not in this build\n", p->name, dt_name);
    }
    else
    {
        check(st == RVSP_SUCCESS, p->name, dt_name, "status");
        if (st == RVSP_SUCCESS)
        {
            int same = C.rows == p->c.rows && C.cols == p->c.cols &&
                       C.nnz == p->c.nnz;
            for (int32_t r = 0; same && r <= p->c.rows; r++)
                same = C.row_ptr[r] == p->c.row_ptr[r];
            for (int32_t k = 0; same && k < p->c.nnz; k++)
                same = C.col_idx[k] == p->c.col_idx[k];
            check(same, p->name, dt_name, "structure");

            int vals = same;
            for (int32_t k = 0; vals && k < p->c.nnz; k++)
                vals = value_at(C.values, k, out_dt) == (double)p->c.values[k];
            check(vals, p->name, dt_name, "values");
        }
        rvsp_csr_destroy(&C);
    }

    free(av);
    free(bv);
}

int main(void)
{
    const rvsp_fx_pair_t *fx = rvsp_fx_all();
    const int n = rvsp_fx_count();

    for (int i = 0; i < n; i++)
    {
        run(&fx[i], RVSP_BACKEND_SCALAR, RVSP_DTYPE_FP32, RVSP_DTYPE_FP32, "fp32");
        run(&fx[i], RVSP_BACKEND_SCALAR, RVSP_DTYPE_FP64, RVSP_DTYPE_FP64, "fp64");
        run(&fx[i], RVSP_BACKEND_SCALAR, RVSP_DTYPE_INT8, RVSP_DTYPE_INT32, "int8");
        run(&fx[i], RVSP_BACKEND_RVV_INTRINSICS, RVSP_DTYPE_FP64, RVSP_DTYPE_FP64, "rvv-fp64");
        run(&fx[i], RVSP_BACKEND_RVV_INTRINSICS, RVSP_DTYPE_INT8, RVSP_DTYPE_INT32, "rvv-int8");
    }

    printf("test_spgemm_csr_dtypes: %d checks, %d failures, %d skipped\n",
           checks, failures, skipped);
    return failures ? 1 : 0;
}
