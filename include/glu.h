#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// 直接一次性求解 Ax = b
// n: 矩阵维度
// nnz: 非零元数量
// ai: 行索引数组，长度=nnz
// ap: 列指针数组，长度=n+1
// ax: 非零元数组，长度=nnz
// b: 右端向量，长度=n
// x_out: 解向量输出，长度=n
// perturb: 是否启用扰动(0或1)
// 返回值: 0表示成功，非0表示失败
int glu_solve_once(unsigned int n,
                   unsigned int nnz,
                   unsigned int* ai,
                   unsigned int* ap,
                   double* ax,
                   double* b,
                   double* x_out,
                   int perturb);

#ifdef __cplusplus
}
#endif
