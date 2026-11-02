# MMA INT8->INT32 16x16x16 Layout

<!-- tl;dr: MXMACA C500 16x16x16 INT8 input / INT32 output MMA operand layout — one Wave has 64 threads; A/B each use 1 MTREG per thread with packed i8x4 payload; C uses 4 INT32 accumulator MTREG per thread; diagrams map A/B/C tile elements to tid0..tid63. -->

MMA builtin and shape:

```text
__builtin_mxc_mma_16x16x16i8(int a, int b, v4i32 c) -> v4i32
C[16 x 16] += A[16 x 16] * B[16 x 16]
```

One Wave has 64 threads. Each thread owns:

```text
A: 4 INT8  in 1 MTREG, A.MTREG0 stores packed i8x4
B: 4 INT8  in 1 MTREG, B.MTREG0 stores packed i8x4
C: 4 INT32 in 4 MTREG, C.MTREG0..3 each stores 1 INT32
```

## A Layout

Mapping:

```text
A[row][k_base + lane] -> tid = (k_base / 4) * 16 + row
k_base in {0, 4, 8, 12}, lane in {0, 1, 2, 3}
```

Diagram:

```text
A[16 x 16], each tid cell owns 4 K-adjacent INT8 values in A.MTREG0.

        k0..3       k4..7       k8..11      k12..15
        M0:i8x4     M0:i8x4     M0:i8x4     M0:i8x4
row 0   tid0        tid16       tid32       tid48
row 1   tid1        tid17       tid33       tid49
row 2   tid2        tid18       tid34       tid50
row 3   tid3        tid19       tid35       tid51
row 4   tid4        tid20       tid36       tid52
row 5   tid5        tid21       tid37       tid53
row 6   tid6        tid22       tid38       tid54
row 7   tid7        tid23       tid39       tid55
row 8   tid8        tid24       tid40       tid56
row 9   tid9        tid25       tid41       tid57
row10   tid10       tid26       tid42       tid58
row11   tid11       tid27       tid43       tid59
row12   tid12       tid28       tid44       tid60
row13   tid13       tid29       tid45       tid61
row14   tid14       tid30       tid46       tid62
row15   tid15       tid31       tid47       tid63
```

## B Layout

Mapping:

```text
B[k_base + lane][col] -> tid = (k_base / 4) * 16 + col
k_base in {0, 4, 8, 12}, lane in {0, 1, 2, 3}
```

Diagram:

```text
B[16 x 16], each tid cell owns 4 K-adjacent INT8 values in B.MTREG0.

          col0   col1   col2   col3   ...  col12  col13  col14  col15
k0..3     tid0   tid1   tid2   tid3   ...  tid12  tid13  tid14  tid15  <- B.MTREG0:i8x4
k4..7     tid16  tid17  tid18  tid19  ...  tid28  tid29  tid30  tid31  <- B.MTREG0:i8x4
k8..11    tid32  tid33  tid34  tid35  ...  tid44  tid45  tid46  tid47  <- B.MTREG0:i8x4
k12..15   tid48  tid49  tid50  tid51  ...  tid60  tid61  tid62  tid63  <- B.MTREG0:i8x4
```

## C Layout

Each thread owns four INT32 accumulator elements in `C.MTREG0..3`.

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

Note:

- Confirmed by the MMA usage code: each thread passes one `int` operand for A and one `int` operand for B, so each operand is one MTREG containing packed `i8x4`.
- Not confirmed by that code alone: the byte lane order inside the packed `int`, namely whether byte0/byte1/byte2/byte3 maps to increasing K order.

## 相关页面

- [GEMM 优化技术](gemm-optimization.md) — MMA 指令、内存优化、Split-K
- [MACA Builtin 函数参考](../../references/maca-builtins.md) — MMA builtin API 与移植参考
