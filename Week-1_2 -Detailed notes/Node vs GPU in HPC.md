
A **node** in HPC is one complete computer within a cluster. It is a single server (usually a rack-mounted box) with its own CPUs, RAM, local storage, network interface, and operating system. An HPC cluster is basically many such nodes connected by a fast network (InfiniBand, for example) and managed by a job scheduler like Slurm. When you submit a job, you request resources in terms of nodes, e.g. "give me 4 nodes."

A **GPU** is not a computer in itself. It is an accelerator, a processor specialized for massively parallel math (matrix operations, in the case of AI), and it sits inside a node as a component, usually plugged in over PCIe or NVLink. It has its own high-bandwidth memory (HBM), but it cannot run on its own. It needs a host CPU, an OS, and a network connection, all of which the node provides.

**How they relate**

## Node vs GPU in HPC

| Aspect        | Node                                   | GPU                                       |
| ------------- | -------------------------------------- | ----------------------------------------- |
| What it is    | Complete server                        | Accelerator card/module                   |
| Contains      | CPUs, RAM, disks, NICs, and often GPUs | Thousands of small cores, HBM memory      |
| Runs an OS    | Yes                                    | No (driven by the host CPU)               |
| Role          | Unit of allocation in a cluster        | Unit of parallel compute inside a node    |
| Typical count | Tens to thousands per cluster          | 0-8 per node (4 or 8 common for AI nodes) |

> [!note] Key idea
> A node is a full computer. A GPU is an accelerator that lives inside a node and depends on the host CPU, OS, and network the node provides.

Related: [[Week-1_2 _Master Notes]] 


A typical AI/GPU node might look like this: 2 CPUs, 1-2 TB RAM, 8 GPUs connected to each other via NVLink, and several network cards linking it to other nodes. An example is an NVIDIA DGX H100 node with 8 H100 GPUs.


---
tags: [hpc, gpu, tpu, accelerators, ml-hardware]
created: 2026-11-17
aliases: [TPU vs GPU]
---

# GPU vs TPU

## Summary
A **GPU** is a general-purpose parallel processor. It started as graphics hardware and evolved into a flexible accelerator for any highly parallel workload (AI, simulation, rendering, scientific computing).

A **TPU** (Tensor Processing Unit) is a chip Google designed specifically for neural network math, mainly large matrix multiplications. It trades flexibility for efficiency on that one job.

## Core design difference
- **GPU:** thousands of small programmable cores, plus specialized tensor cores (on NVIDIA) for matrix math. Runs almost any parallel code written in CUDA.
- **TPU:** built around a **systolic array**, a grid of multiply-accumulate units where data flows from one unit to the next without constantly returning to memory. Very power-efficient for matrix multiplication, but narrower in what it does well.

## Comparison

| Aspect | GPU | TPU |
|---|---|---|
| Made by | NVIDIA, AMD, Intel | Google only |
| Designed for | General parallel computing, incl. AI | Neural network tensor math |
| Core architecture | Thousands of programmable cores + tensor cores | Systolic array matrix units |
| Flexibility | High (graphics, HPC, AI, anything parallel) | Narrower (ML workloads) |
| Software stack | CUDA, PyTorch, TensorFlow, huge ecosystem | JAX, TensorFlow, PyTorch/XLA via the XLA compiler |
| Availability | Buy hardware or rent from any cloud | Mostly rented via Google Cloud (some Edge TPUs exist) |
| Scaling | NVLink within node, InfiniBand/Ethernet between nodes | TPU pods with custom interconnect (ICI) linking many chips |
| Strength | Versatility, ecosystem, ease of use | Cost/power efficiency at large-scale training and inference |

## Practical implications
- **Ecosystem:** GPUs have far wider software and community support; most research code assumes CUDA. TPUs work best with JAX or TensorFlow, and PyTorch goes through XLA, which can need code adjustments.
- **Scale:** TPUs are organized in pods where thousands of chips are wired together with a dedicated interconnect, which suits very large training runs. GPU clusters reach similar scale with more varied networking.
- **Lock-in:** TPUs exist only in Google's infrastructure. GPUs can be on-prem or on any cloud.
- **Placement:** like a GPU, a TPU is an accelerator attached to a host machine, so the [[Node vs GPU in HPC|node vs accelerator]] distinction applies to both.

> [!success] Rule of thumb
> Use **GPUs** for flexibility, portability, and the broadest tooling. Consider **TPUs** for large, well-supported ML workloads on Google Cloud where cost per compute matters.

Related: [[Node vs GPU in HPC]] · [[CUDA]] · [[JAX]] · [[Systolic Array]]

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