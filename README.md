## Reed-Solomon Erasure Codes with FFT

This repository contains the Python implementation for the report **"Comparative Study of Lin-Chung-Han FFT Algorithm versus Gaussian Elimination for Reed-Solomon Erasure Codes"** of capstone project (December 2025). 

## Overview

This project implements a Reed-Solomon erasure encoding-decoding scheme using `Python`, with following content: 

- Field operation library of binary extension field $\mathbb{F}_{2^8}$ aka GF(256).

- A rough Reed-Solomon encoder-decoder with Vandermonde matrix and Gaussian elimination.

- An additive FFT/IFFT implemented by iteration (but not recursion), handling evaluation and interpolation seperately between $\{d_i\}$ and its point set of polynomial on a novel basis, $\{D(\omega)=\sum_{i=0}^{2^k-1}d_iX_i(\omega) \mid \omega \in V_k+\beta\}$ .

- A formal derivative calculator transforming $D(\omega)$ to its formal derivative on $\omega$, $D'(\omega)=\sum_{i=0}^{2^k-1}d'_iX_i(\omega)$ .

- A simple approach of XOR-based Fast Walsh-Hadamard Transform.

- Encoder and decoder of traditional $(n,k)$ Reed-Solomon Code using FFT/IFFT above, with limitation that $n$ must be a power of 2.

- An extension to encoder and decoder to handle multi-packet transferring.

## Files

- `GF256.py`: Implementation and encapsulation of binary extension field operations, with an internal counter of every field operation.

- `ReedSolomon.py`: Implementation of Reed-Solomon encoder and decoder with Vandermonde matrix and Gaussian elimination. This code seems to have some issues; it fails to decode under certain circumstances.

- `ReedSolomonFFT.py`: Implementation of FFT-based Reed-Solomon encoder and decoder aka Lin-Chung-Han Algorithm. Test with random message and erasure mask $R$ is applied to the code.

## Run

```bash
# under the same folder with this document
# You can change N, k and L in file before running this command.
python ReedSolomonFFT.py
```

## References

[1] S.-J. Lin, T. Y. Al-Naffouri, Y.-S. Han, and W.-H. Chung, "Novel polynomial basis with fast Fourier transform and its application to Reed-Solomon erasure codes'', **IEEE Trans. Inf. Theory*, vol. 62, no. 11, pp. 6284--6299, Nov. 2016.
