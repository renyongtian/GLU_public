#include "glu.h"
#include "symbolic.h"
#include "numeric.h"
#include "nicslu.h"
#include "preprocess.h"
#include <vector>
#include <iostream>
#include <cstdlib>
#include <cstring>

using namespace std;

int glu_solve_once(unsigned int n,
                  unsigned int nnz,
                  unsigned int* ai,
                  unsigned int* ap,
                  double* ax,
                  double* b,
                  double* x_out,
                  int perturb=true)
{
    // 1. 分配并初始化 NicsLU
    SNicsLU* nicslu = (SNicsLU*)malloc(sizeof(SNicsLU));
    if (!nicslu) return -1;

    double* ax_backup = nullptr;
    unsigned int* ai_backup = nullptr;
    unsigned int* ap_backup = nullptr;
    int err = preprocess(nicslu, n, nnz, &ax, &ai, &ap, &ax_backup, &ai_backup, &ap_backup);
    if (err) {
        exit(1);
    }

    cout << "Matrix Row: " << n << endl;
    cout << "Original nonzero: " << nnz << endl;

    Symbolic_Matrix A_sym(n, cout, cerr);
    NicsLU_Factorize2(nicslu);
    A_sym.ExtractLUToSymbolicMatrix(nicslu);
    A_sym.csr();
    A_sym.predictLU(ai, ap, ax);
    A_sym.leveling();

    vector<double> b_vec(b, b + n);
    LUonDevice(A_sym, cout, cerr, perturb != 0);
    vector<double> x = A_sym.solve_CSR(nicslu, b_vec);

    for (size_t i = 0; i < x.size(); ++i) {
        x_out[i] = x[i];
    }

    uint__t i, j, end;
    real__t sum, tmp, n1;
    n1 = 0.;

    for (i = 0; i < n; ++i) {
        sum = 0;
        end = ap_backup[i+1];
        for (j = ap_backup[i]; j < end; ++j) {
            sum += ax_backup[j] * x[ai_backup[j]];
        }
        tmp = sum - b[i];
        if (tmp < 0.) tmp = -tmp;
        n1 += tmp;
    }
    cout << "Ax-b (1-norm): " << n1 << endl;
    
    return 0;
}
