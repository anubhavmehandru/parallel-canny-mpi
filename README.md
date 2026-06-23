# 🔪 Parallel Canny Edge Detection (MPI)

A from-scratch implementation of the **Canny edge detector** in C++/Qt, distributed across processes with **MPI** — built to study a problem that shows up in almost every distributed stencil computation: **what breaks at the boundaries when you split the work, and how to fix it correctly.**

![Built with C++ · Qt · MPI](https://img.shields.io/badge/built%20with-C%2B%2B17%20%C2%B7%20Qt5%20%C2%B7%20MPI-00599c) ![From scratch — no OpenCV](https://img.shields.io/badge/dependencies-no%20OpenCV-success) ![License: MIT](https://img.shields.io/badge/license-MIT-blue)

---

## 🎯 Purpose

Image filters like Canny are *stencil operations* — every output pixel depends on a neighbourhood of input pixels. That makes them embarrassingly parallel in principle: cut the image into strips, give one strip to each process, done. In practice, naive partitioning silently produces **wrong results** along every cut, because the pixels at a strip's edge no longer see their true neighbours.

This project implements the full pipeline by hand (no OpenCV) so the data dependencies are explicit, then uses it to demonstrate three things:

1. A correct **serial reference** for the algorithm.
2. **Why** a naive MPI domain decomposition corrupts the output (visible seams).
3. How a **halo / ghost-region** strategy restores correctness with minimal extra data.

The goal was understanding the *correctness* side of data-parallelism — not just splitting a loop, but reasoning about the data each task actually needs — plus a small storage I/O benchmark to characterise the layer underneath.

---

## 🖼 Results

| Serial | MPI (naive split) | MPI + halo |
|:------:|:-----------------:|:----------:|
| ![Serial](serial_edges.jpg) | ![MPI](mpi_edges.jpg) | ![Halo](halo_edges.jpg) |
| Reference output | **Horizontal seams** at every strip boundary | Seams eliminated; matches the reference |

Input:

![Input](input.jpg)

Run with 4 processes, the naive split produces **three visible seams** — exactly at the 3 interior boundaries between the 4 strips. The halo version removes them.

---

## ⚠️ Why the seams appear

Each strip is processed independently, but the Canny pipeline reads beyond a pixel at several stages:

| Stage | Stencil | Radius |
|-------|---------|:------:|
| Gaussian blur | 5×5 | 2 |
| Sobel `Gx`/`Gy` | 3×3 | 1 |
| Non-maximum suppression | 3×3 (gradient direction) | 1 |
| Hysteresis | 8-connected flood fill | 1 |

At a strip's top and bottom rows, those neighbourhoods fall outside the strip. The process treats the missing rows as the image border, so gradients, suppression, and edge linking all behave as if there were a real edge there — which is precisely the seam. The error is invisible inside each strip and guaranteed at every cut.

---

## 🛠 Approach

**Pipeline (all variants).** Grayscale → Gaussian blur → Sobel gradients → magnitude (normalised 0–255) → non-maximum suppression → hysteresis thresholding (`sigma = 1.4`, `tmin = 20`, `tmax = 40`). Hysteresis is implemented as a BFS flood fill from strong edges through connected weak edges, which keeps edge linking deterministic regardless of scan order.

**Parallel decomposition.** Rank 0 loads the image; dimensions and pixels are broadcast to all ranks; each rank owns a contiguous band of `height / size` rows and writes its result back via `MPI_Gather`.

**Halo handling.** The fix is to give each rank one extra row above and below its band before running the pipeline, then crop those rows off before gathering. Because the full image is broadcast to every rank, the halo rows are read directly from the local copy rather than exchanged point-to-point — a deliberate simplification (see tradeoffs).

---

## ⚖️ Design decisions & tradeoffs

- **Broadcast vs. scatter.** Broadcasting the whole image to every rank keeps the halo logic trivial (no neighbour messaging) at the cost of `O(n)` memory per rank. A memory-scalable version would `MPI_Scatter` the strips and exchange halos with `MPI_Sendrecv` between neighbours — the right move for images that don't fit in a single node's memory.
- **Halo width.** Halo size is governed by the largest stencil radius in the pipeline. A single-row halo removes the visually dominant seams (driven by suppression and edge linking); widening it to match the Gaussian radius would make the bands fully independent of partition count.
- **Hysteresis across boundaries.** Edge linking is inherently global — a weak edge can chain across a strip. The halo bounds this to the immediate boundary; a fully exact result would require a second linking pass over the seam regions after the gather.

---

## 🗂 Project layout

| File | Description |
|------|-------------|
| `canny_serial.cpp` | Serial Canny edge detector (reference implementation) |
| `canny_mpi.cpp` | MPI version — strip decomposition, no halo (demonstrates the seams) |
| `canny_mpi_halo.cpp` | MPI version with halo rows — seam-free output |
| `io_benchmark.cpp` | Storage-layer benchmark: large sequential copy + many small-file reads/writes |

---

## 🚀 Build & run

**Dependencies:** a C++17 compiler, **Qt5** (Core + Gui), and an **MPI** implementation (OpenMPI / MPICH).

```bash
# Serial
g++ -std=c++17 -fPIC -o canny_serial canny_serial.cpp `pkg-config --cflags --libs Qt5Core Qt5Gui`
./canny_serial                      # → serial_edges.jpg

# MPI, naive split (demonstrates seams)
mpic++ -std=c++17 -fPIC -o canny_mpi canny_mpi.cpp `pkg-config --cflags --libs Qt5Core Qt5Gui`
mpirun -np 4 ./canny_mpi            # → mpi_edges.jpg

# MPI with halo (correct)
mpic++ -std=c++17 -fPIC -o canny_mpi_halo canny_mpi_halo.cpp `pkg-config --cflags --libs Qt5Core Qt5Gui`
mpirun -np 4 ./canny_mpi_halo       # → halo_edges.jpg
```

All three read `input.jpg` from the working directory and write their output alongside it.

```bash
# Storage I/O benchmark (generates its own ~500 MB test file on first run)
g++ -std=c++11 -o io_benchmark io_benchmark.cpp
./io_benchmark
```

---

## 🔭 Possible extensions

- Scatter + point-to-point halo exchange to remove the full-image broadcast
- Separable Gaussian/Sobel convolution (two 1D passes instead of one 2D) for fewer multiplies
- A boundary-region second pass to make hysteresis linking exact across strips

---

## 📄 License

[MIT](LICENSE)
