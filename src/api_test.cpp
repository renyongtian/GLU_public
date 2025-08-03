#include "glu.h"
#include <cstdio>

int main(int argc, char** argv)
{
    int n = 5, nnz = 9;
    double ax[] = {1.0, 1.2, 2.1, 2.0, 2.3, 3.2, 3.0, 4.0, 5.0};
    unsigned int ai[] = {0, 1, 0, 1, 2, 1, 2, 3, 4};
    unsigned int ap[] = {0, 2, 5, 7, 8, 9};
    double b[] = {1.0, 1.0, 1.0, 1.0, 1.0};
    double x_out[5];

    glu_solve_once(n, nnz, ai, ap, ax, b, x_out, false);
    for (int i = 0; i < n; ++i) {
        printf("x[%d] = %f\n", i, x_out[i]);
    }

    return 0;
}