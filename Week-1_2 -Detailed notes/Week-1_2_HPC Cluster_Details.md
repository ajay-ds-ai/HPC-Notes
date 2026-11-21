```
[ User Laptop ] ──(SSH)──► [ Login Node ] (Never run compute here!)
                                 │
                          (sbatch script)
                                 ▼
                        [ SLURM Scheduler ]
                                 │
          ┌──────────────────────┼──────────────────────┐
          ▼                      ▼                      ▼
   [ Compute Node 1 ]     [ Compute Node 2 ]     [ Compute Node N ]
   ┌────────────────┐     ┌────────────────┐     ┌────────────────┐
   │ 2x Multi-Core  │     │ 2x Multi-Core  │     │ 2x Multi-Core  │
   │ CPUs (Host)    │     │ CPUs (Host)    │     │ CPUs (Host)    │
   │       │ PCIe   │     │       │ PCIe   │     │       │ PCIe   │
   │ 4-8x GPUs      │     │ 4-8x GPUs      │     │ 4-8x GPUs      │
   │ (NVLink mesh)  │     │ (NVLink mesh)  │     │ (NVLink mesh)  │
   └───────┬────────┘     └───────┬────────┘     └───────┬────────┘
           └──────────────────────┼──────────────────────┘
                                  │ (InfiniBand / Slingshot)
                                  ▼
                   [ Shared Parallel File System ] (Lustre / GPFS)
```

Your diagram illustrates the classic anatomy of a **High-Performance Computing (HPC) cluster** or modern **AI Supercomputer**. Because hundreds of researchers share thousands of expensive CPUs and GPUs, you cannot simply log into a server and run a Python script directly—doing so on the **Login Node** will freeze the entry point for everyone else.

Instead, these six technologies work together as an assembly line: **SLURM** and **`sbatch`** manage *who* gets to use the hardware and *when*, **NVLink** and **InfiniBand/Slingshot** handle ultra-fast communication *inside* and *between* servers, and **Lustre/GPFS** feed massive datasets to all servers simultaneously.

---

## 1. Orchestration & Job Scheduling: SLURM & `sbatch`

### SLURM (Simple Linux Utility for Resource Management)

**SLURM** is the open-source "air traffic controller" and resource manager for the supercomputer. It sits between the Login Node and the Compute Nodes, maintaining a real-time inventory of every CPU core, gigabyte of RAM, and GPU across the entire cluster.

* **Resource Allocation:** When you request 16 GPUs across 2 nodes, SLURM checks which nodes are free, locks them exclusively for your user account, and prevents anyone else's code from interfering with yours.
* **Job Queueing & Priority:** If the cluster is full, SLURM places your request in a queue. It calculates priority based on "fair-share" algorithms (how much compute you've used recently, job size, and account tier) and automatically starts your job the split-second the hardware frees up.
* **Process Launching & Cleanup:** Once nodes are assigned, SLURM spins up your tasks across all nodes, monitors their health, and kills any stray processes once your time limit expires.

### `sbatch` (Submit Batch Script)

**`sbatch`** is the specific SLURM command-line tool you run on the Login Node to hand your job over to the SLURM scheduler. It takes a shell script (usually ending in `.sh` or `.slurm`) containing both resource requests (`#SBATCH` directives) and the actual commands you want to run.

Once you run `sbatch my_job.sh`, SLURM gives you a Job ID, and you can immediately close your laptop. Your job will run asynchronously in the background when resources become available.

```bash
#!/bin/bash
#SBATCH --job-name=llm_training       # Name of the job
#SBATCH --nodes=2                     # Request 2 Compute Nodes
#SBATCH --ntasks-per-node=4           # 4 tasks per node (1 per GPU)
#SBATCH --gpus-per-node=4             # Request 4 GPUs per node
#SBATCH --time=04:00:00               # Max wall-clock time (4 hours)
#SBATCH --output=logs/job_%j.out      # Where to save terminal output

# Load required software modules
module load cuda/12.4 nccl

# Launch the actual distributed job across the allocated nodes
srun python train_model.py --batch-size 256

```

---

## 2. High-Speed Interconnects: NVLink Mesh vs. InfiniBand / Slingshot

In distributed computing (like training a Large Language Model or running fluid dynamics), the biggest bottleneck is rarely raw math speed—it is **communication latency**. Hardware interconnects are split into **Intra-node** (inside one server box) and **Inter-node** (between separate server boxes).

### NVLink Mesh (Intra-Node GPU-to-GPU)

Notice in your diagram how the CPUs connect to the GPUs via **PCIe**, while the GPUs themselves sit in an **NVLink mesh**.

* **The Problem with PCIe:** Standard PCIe (Peripheral Component Interconnect Express) connects the CPU to the GPUs. Even PCIe Gen 5 maxes out around 128 GB/s bidirectional bandwidth. When 4 or 8 GPUs inside the same server need to constantly exchange billions of neural network weights (All-Reduce operations), routing that traffic through the PCIe lanes and CPU creates a massive traffic jam.
* **How NVLink Mesh Solves It:** **NVLink** is NVIDIA’s proprietary high-speed, direct wire protocol between GPUs. In an **NVLink Mesh** (or via **NVSwitch** chips on 8-GPU boards like the NVIDIA HGX H100/B200), every GPU inside that single Compute Node is wired directly to every other GPU in an "all-to-all" topology.
* **Performance Impact:** GPUs bypass the host CPU and PCIe bus completely. They can read and write directly to each other's VRAM at blazing speeds—up to **900 GB/s** per GPU on Hopper (H100) and **1,800 GB/s (1.8 TB/s)** on Blackwell (B200)—making 8 separate GPUs act almost like a single giant GPU.

### InfiniBand & Slingshot (Inter-Node Networking)

What happens when your job requires 64 GPUs across 8 separate Compute Nodes? NVLink mainly stays inside a single node (or single rack). To connect Compute Node 1, Compute Node 2, and Compute Node N—and link them all to the storage system—clusters use specialized fabric networks instead of standard office Ethernet.

* **Why Standard Ethernet Fails:** Traditional TCP/IP Ethernet involves heavy operating system overhead. Every network packet must pass through the OS kernel and CPU, adding puluhan of microseconds of latency and dropping packets when traffic spikes.
* **RDMA (The Secret Weapon):** Both InfiniBand and Slingshot rely on **RDMA (Remote Direct Memory Access)**. RDMA allows the network card in Compute Node 1 to read and write data *directly* into the RAM or GPU memory (via GPUDirect RDMA) of Compute Node 2 with **zero CPU involvement** and zero OS kernel overhead, slashing latency down to 1–2 microseconds.
* **InfiniBand (NVIDIA / Mellanox):** The gold standard in AI clusters and supercomputing. It uses a specialized "lossless" switch protocol with ultra-low latency and massive throughput (400 Gbps for NDR InfiniBand, 800 Gbps for XDR).
* **HPE Cray Slingshot:** A competing supercomputer interconnect designed by Cray (now Hewlett Packard Enterprise) used in many of the world's largest exascale supercomputers (such as *Frontier* and *Aurora*). It is based on high-speed Ethernet standards enhanced with adaptive routing and congestion control specifically built to prevent network "traffic jams" across tens of thousands of nodes.

| Feature | PCIe (Host to GPU) | NVLink Mesh (Intra-Node) | InfiniBand / Slingshot (Inter-Node) |
| --- | --- | --- | --- |
| **Scope** | Inside 1 server (CPU ↔ GPU) | Inside 1 server (GPU ↔ GPU) | Across entire cluster (Node ↔ Node & Storage) |
| **Typical Speed** | 64 – 128 GB/s | 900 – 1,800 GB/s per GPU | 200 – 800 Gbps (25 – 100 GB/s per port) |
| **Primary Role** | Booting tasks, loading host data | Ultra-fast gradient/tensor sharing | Multi-node scaling & reading storage |

---

## 3. Shared Parallel File Systems: Lustre & GPFS

At the bottom of your diagram, all Compute Nodes connect over the InfiniBand/Slingshot network to a **Shared Parallel File System**.

### Why Not Use Local SSDs or Standard NFS?

If you have 100 Compute Nodes working together on a 50-terabyte dataset, copying 50 TB to every node's local SSD wastes huge amounts of time and storage. Conversely, if all 100 nodes try to read from a standard single-server network drive (like NAS/NFS) at the exact same millisecond, that single storage server's network card and controller will instantly choke.

**Parallel File Systems** solve this by **striping** data across dozens or hundreds of physical storage servers simultaneously, while presenting a single unified directory (like `/scratch` or `/work`) to every node in the cluster.

![[Pasted image 20261114214628.png]]
### Lustre

An open-source parallel file system that powers the majority of the world's Top 500 supercomputers. As shown in the architecture diagram above, Lustre achieves massive scale by strictly separating **file metadata** (where a file is located, permissions, filenames) from **actual file contents**:

* **MDS / MDT (Metadata Server / Target):** When a Compute Node asks to open `dataset.tar`, it asks the MDS first. The MDS doesn't hold the file data; it simply hands the Compute Node a map showing which storage servers hold the chunks of that file.
* **OSS / OST (Object Storage Server / Target):** The workhorses that hold the actual data blocks. A single large file is split ("striped") into chunks across dozens of OSTs. Once the Compute Node has the map from the MDS, it talks directly to 50 OSS servers in parallel over InfiniBand, aggregating their speeds to read data at hundreds of gigabytes per second.

### GPFS (General Parallel File System — now IBM Storage Scale)

**GPFS** (officially rebranded by IBM as **IBM Storage Scale**, though engineers still call it GPFS) is a commercial, enterprise-grade alternative to Lustre.

* **Architecture Difference:** Unlike Lustre's strict separation of Metadata Servers and Object Servers, GPFS uses a distributed, decentralized token-management system across **NSDs (Network Shared Disks)**. Every storage server can handle both data and metadata tasks.
* **Lustre vs. GPFS in Practice:**
* **Lustre** shines at raw, brute-force sequential bandwidth for massive files (e.g., streaming multi-terabyte physics checkpoints at 1+ TB/s). However, it notoriously struggles if you have millions of tiny 4 KB files (like unzipped image datasets), because the Metadata Server (MDS) gets overwhelmed.
* **GPFS** handles millions of small files, complex enterprise permissions, data tiering (automatically moving old files to cheap tape/cold storage), and high-availability failover much more gracefully than Lustre, making it heavily favored in corporate AI labs, finance, and biomedical clusters.



---

## Putting It All Together: Life of a Job

1. **Login:** You SSH from your laptop into the **Login Node** and prepare your Python code and an `sbatch` script.
2. **Submission:** You run `sbatch train.slurm`. The **SLURM Scheduler** queues your request and finds 2 idle **Compute Nodes**.
3. **Data Ingestion:** Your job starts. Both Compute Nodes reach down through the **InfiniBand/Slingshot** fabric into the **Lustre/GPFS** file system, pulling training batches in parallel into their host CPUs and across the **PCIe** bus into GPU memory.
4. **Compute & Sync:** Each node's 8 GPUs crunch the math and share intermediate tensors at 900+ GB/s over their internal **NVLink mesh**. At the end of each step, Compute Node 1 and Compute Node 2 synchronize their updated weights with each other over **InfiniBand/Slingshot**, then write the final trained model checkpoint back down to **Lustre/GPFS**.


**NVLink vs. InfiniBand (The Office Building Analogy):**

- Imagine a Compute Node is a **single office building** with 8 GPU workers inside, and a Supercomputer is a **whole city of buildings**.
    
- **NVLink Mesh** is the **high-speed elevator _inside_ one building** connecting the 8 GPUs on the same motherboard.
    
- **InfiniBand / Slingshot** is the **bullet train _between_ separate buildings** (connecting Node 1 to Node 2 and to the central Lustre warehouse).