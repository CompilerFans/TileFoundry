# MMA FP32->FP32 16x16x4 Layout

<!-- tl;dr: MXMACA C500 16x16x4 FP32 MMA operand layout — one Wave has 64 threads; A/B each use 1 MTREG per thread; C uses 4 FP32 accumulator MTREG per thread; diagrams map A/B/C tile elements to tid0..tid63. -->

MMA shape:

```text
C[16 x 16] += A[16 x 4] * B[4 x 16]
```

One Wave has 64 threads. Each thread owns:

```text
A: 1 FP32  in 1 MTREG, A.MTREG0
B: 1 FP32  in 1 MTREG, B.MTREG0
C: 4 FP32 in 4 MTREG, C.MTREG0..3
```

## A Layout

Mapping:

```text
A[row][k] -> tid = k * 16 + row
```

Diagram:

```text
A[16 x 4], each cell is one FP32 in A.MTREG0

        k0     k1     k2     k3
        MTREG0 MTREG0 MTREG0 MTREG0
row 0   tid0   tid16  tid32  tid48
row 1   tid1   tid17  tid33  tid49
row 2   tid2   tid18  tid34  tid50
row 3   tid3   tid19  tid35  tid51
row 4   tid4   tid20  tid36  tid52
row 5   tid5   tid21  tid37  tid53
row 6   tid6   tid22  tid38  tid54
row 7   tid7   tid23  tid39  tid55
row 8   tid8   tid24  tid40  tid56
row 9   tid9   tid25  tid41  tid57
row10   tid10  tid26  tid42  tid58
row11   tid11  tid27  tid43  tid59
row12   tid12  tid28  tid44  tid60
row13   tid13  tid29  tid45  tid61
row14   tid14  tid30  tid46  tid62
row15   tid15  tid31  tid47  tid63
```

## B Layout

Mapping:

```text
B[k][col] -> tid = k * 16 + col
```

Diagram:

```text
B[4 x 16], each cell is one FP32 in B.MTREG0

       col0   col1   col2   col3   ...  col12  col13  col14  col15
k0     tid0   tid1   tid2   tid3   ...  tid12  tid13  tid14  tid15  <- B.MTREG0
k1     tid16  tid17  tid18  tid19  ...  tid28  tid29  tid30  tid31  <- B.MTREG0
k2     tid32  tid33  tid34  tid35  ...  tid44  tid45  tid46  tid47  <- B.MTREG0
k3     tid48  tid49  tid50  tid51  ...  tid60  tid61  tid62  tid63  <- B.MTREG0
```

## C Layout

Each thread owns four FP32 accumulator elements in `C.MTREG0..3`.

```text
C[16 x 16]

        col0   col1   col2   col3   ...  col12  col13  col14  col15
row 0   tid0   tid1   tid2   tid3   ...  tid12  tid13  tid14  tid15  <- C.MTREG0
row 1   tid0   tid1   tid2   tid3   ...  tid12  tid13  tid14  tid15  <- C.MTREG1
row 2   tid0   tid1   tid2   tid3   ...  tid12  tid13  tid14  tid15  <- C.MTREG2
row 3   tid0   tid1   tid2   tid3   ...  tid12  tid13  tid14  tid15  <- C.MTREG3

row 4   tid16  tid17  tid18  tid19  ...  tid28  tid29  tid30  tid31  <- C.MTREG0
row 5   tid16  tid17  tid18  tid19  ...  tid28  tid29  tid30  tid31  <- C.MTREG1
row 6   tid16  tid17  tid18  tid19  ...  tid28  tid29  tid30  tid31  <- C.MTREG2
row 7   tid16  tid17  tid18  tid19  ...  tid28  tid29  tid30  tid31  <- C.MTREG3

row 8   tid32  tid33  tid34  tid35  ...  tid44  tid45  tid46  tid47  <- C.MTREG0
row 9   tid32  tid33  tid34  tid35  ...  tid44  tid45  tid46  tid47  <- C.MTREG1
row10   tid32  tid33  tid34  tid35  ...  tid44  tid45  tid46  tid47  <- C.MTREG2
row11   tid32  tid33  tid34  tid35  ...  tid44  tid45  tid46  tid47  <- C.MTREG3

row12   tid48  tid49  tid50  tid51  ...  tid60  tid61  tid62  tid63  <- C.MTREG0
row13   tid48  tid49  tid50  tid51  ...  tid60  tid61  tid62  tid63  <- C.MTREG1
row14   tid48  tid49  tid50  tid51  ...  tid60  tid61  tid62  tid63  <- C.MTREG2
row15   tid48  tid49  tid50  tid51  ...  tid60  tid61  tid62  tid63  <- C.MTREG3
```

## 相关页面

- [GEMM 优化技术](gemm-optimization.md) — MMA 指令、内存优化、Split-K
- [MACA Builtin 函数参考](../../references/maca-builtins.md) — MMA builtin API 与移植参考
