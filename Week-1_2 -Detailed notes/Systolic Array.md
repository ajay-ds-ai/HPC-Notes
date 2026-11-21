---
tags: [hpc, hardware, tpu, accelerators, matrix-multiplication]
created: 2026-11-17
aliases: [Systolic Arrays, Systolic Architecture]
---
# Systolic Array

## In brief
A **systolic array** is a grid of simple processing elements (PEs), each doing a multiply-accumulate (MAC). Data is pumped through the grid in rhythm, like blood pulsing through the body (hence "systolic"). Each PE passes its result straight to its neighbour instead of writing back to memory.

## How it works
- Weights are loaded into the PEs and stay put.
- Input data flows in from one edge, one step per clock cycle.
- Each PE multiplies, adds to the running sum, and forwards the value to the next PE.
- Final results emerge from the opposite edge.

## Why it matters
- **Fewer memory accesses:** data is reused as it moves through the grid, so memory bandwidth is not the bottleneck.
- **Power efficient:** simple, regular, tightly packed hardware.
- **Ideal for matrix multiplication**, the core operation of neural networks.
- **Limitation:** rigid and specialized, poor for irregular or branching workloads.

## Where it's used
- Google [[GPU vs TPU|TPU]] (matrix multiply unit, e.g. 128x128 or 256x256 grid)
- NVIDIA tensor cores use a similar idea at smaller scale

> [!note] Key idea
> Data moves through a grid of MAC units in lockstep, being reused at every step, so matrix math runs fast with little memory traffic.

Related: [[GPU vs TPU]] · [[Node vs GPU in HPC]]