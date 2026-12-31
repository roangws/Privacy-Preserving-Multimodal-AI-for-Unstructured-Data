# Synthetic addition results

All 72 measured sums met the absolute error threshold of 0.00001. The largest observed coordinate difference was 4.292e-08. The largest relative L2 difference was 1.287e-09.

Ten simulated clients supplied synthetic float64 arrays. The table uses medians over 12 trials. Upload is the sum sent by ten clients. Reply measures one encrypted aggregate. MB denotes one million bytes.

| Coordinates per client | Blocks | Plain input MB | Upload MB | Reply MB | Clear sum ms | Coordinator ms | Encrypted path ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4095 | 1 | 0.3276 | 3.3138 | 0.3315 | 0.0141 | 3.6148 | 30.7795 |
| 4096 | 1 | 0.3277 | 3.3131 | 0.3312 | 0.0129 | 3.6639 | 30.8175 |
| 4097 | 2 | 0.3278 | 6.6276 | 0.6629 | 0.0135 | 7.3950 | 60.6191 |
| 8192 | 2 | 0.6554 | 6.6279 | 0.6629 | 0.0197 | 7.1797 | 61.1885 |
| 8193 | 3 | 0.6554 | 9.9420 | 0.9941 | 0.0209 | 11.0353 | 90.2906 |
| 32768 | 8 | 2.6214 | 26.5102 | 2.6510 | 0.0635 | 29.9261 | 249.5305 |

## Paired changes in upload size

- From 4,096 to 4,097 coordinates, uploads grew in 12 of 12 pairs. The median size ratio was 2.001.
- From 8,192 to 8,193 coordinates, uploads grew in 12 of 12 pairs. The median size ratio was 1.500.

An extra coordinate at either boundary requires another encrypted block in this implementation. For a fair cost comparison, record both the number of coordinates and how the sender packs them.

The coordinator ran in a separate local process with a public context. The harness held the secret key and decrypted only sums. All processes shared a computer. Timings exclude setup. The clear sum and encrypted path cover different operations, so their ratio cannot estimate a training slowdown.

These measurements cannot identify the historical encryption stack, establish a privacy guarantee, or validate a predictive model. The checks verify internal consistency of saved records. Exact timings and ciphertext sizes vary between runs.
