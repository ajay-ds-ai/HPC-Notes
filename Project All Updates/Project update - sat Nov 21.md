---
title: HPC Capstone - Project Briefing for a New Team Member
tags:
  - hpc-capstone
  - llm-serving
  - iit-bombay
  - briefing
created: 2026-11-21
status: in-progress
related:
  - "[[HPC Capstone]]"
  - "[[Kaggle Setup]]"
  - "[[Smoke Test Results]]"
  - "[[Study Topics]]"
  - "[[HPC Capstone - Updated Plan of Action]]"
---

# Project briefing: Capacity planning for LLM serving

> [!summary] One-line version
> We are finding out how many people one GPU can serve at the same time when it runs an AI chatbot, what limits it, which settings raise the limit, and how to predict the answer for a new situation.

## 1. What we are trying to achieve

Think of the GPU as a **restaurant kitchen** and the chatbot users as **customers**.

- A few customers: smooth service.
- Too many customers: orders pile up and everyone waits.
- A company deploying an internal chatbot must decide how many kitchens (GPUs) to buy. Today most people guess.

Our project answers four questions:

1. **How many users can one GPU handle** before answers become too slow?
2. **What limits it?** (reading the question, writing the answer, or memory?)
3. **Which tweaks help most?** (like a better kitchen layout)
4. **Can we build a calculator** that predicts the answer for a new model or workload?

> [!note] Why it fits the course
> The guidelines want a working baseline, profiling, at least two optimisation techniques, benchmarks, and reproducible code with a report. This is Area 2 (LLM inference and serving). See [[HPC Capstone]].

## 2. What we have done so far

**Setup (all free)**
- Got free GPU time on Kaggle: 2 Tesla T4 cards with 15 GB each. Used about 2h18m of the 30h weekly quota.
- Installed the serving software (vLLM) and loaded a small model (Qwen 1.5B).
- Wrote a test script that plays a crowd of 1 to 80 simultaneous users and records the results in CSV files.

**What we learned** (details in [[Smoke Test Results]])

| Finding                                    | In plain words                                                                                                                        |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| Traffic type matters hugely                | At 40 users, short chat gave about 1,020 words/sec, but long unique documents gave only about 143. Same GPU, 7x difference.           |
| Long documents saturate the GPU very early | With long unique prompts, one T4 starts to struggle at about 4-6 simultaneous users.                                                  |
| Reading the question is the bottleneck     | Reading a long prompt takes about 0.6 s on its own. Most of the GPU's time goes there.                                                |
| Prefix caching is a big win                | When many users ask about the same document, remembering it (caching) gave 1.9x to 5.7x more throughput and 9-16x faster first words. |
| Our memory formula works                   | We computed how much memory each token needs, and it matched what the software reported.                                              |

> [!warning] Honest status
> These are early results from single runs. Some earlier runs were contaminated because the same prompts were reused across levels. We fixed that. Treat the numbers as preliminary until repeated 3 times.

**Not done yet**
- A plain "before" baseline without vLLM's tricks
- Profiling (explaining *why*, not just *what*)
- A second optimisation technique
- The predictive calculator
- Plots and the report
- The TA ticket (draft ready, see [[HPC Capstone - Updated Plan of Action]])

## 3. Next steps, in order

1. **Rebuild the server** next session (disks reset, so reinstall).
2. **Find the ceiling** with caching on (48, 64, 96 users).
3. **Build the baseline:** a simple Hugging Face server that handles requests one by one.
4. **Add a mixed workload:** some users share a document, some do not.
5. **Tune settings:** batch size and chunk size knobs.
6. **Try quantisation:** a smaller 4-bit model, with a quality check.
7. **Profile one run** to prove the bottleneck.
8. **Try a bigger model** (3B, then maybe 7B in 4-bit).
9. **Build the calculator** and test it on settings it has not seen.
10. **Write the report** and produce plots with one script.

> [!tip] Rule for every experiment
> Change one thing at a time. Run it 3 times. Write a line in the run log: date, server settings, command, output file.

## 4. Splitting work without overlap

| Track                             | Owner                   | Does                                                                         | Hands over                                  |
| --------------------------------- | ----------------------- | ---------------------------------------------------------------------------- | ------------------------------------------- |
| **A. Serving and optimisation**   | you                     | Server setup, vLLM settings, caching, quantisation, model sizes              | Server flags and a named CSV per experiment |
| **B. Load testing and profiling** | colleague               | Load script upgrades (bursty traffic, real datasets), metrics, profiler runs | Updated script and profile traces           |
| **C. Modelling and report**       | third member, or shared | Calculator, statistics, plots, report                                        | Plots, model, final document                |

**Rules to avoid collisions**
- One person owns each file. The script belongs to Track B. Server settings belong to Track A.
- All results go to one shared folder with the same CSV format.
- Final "official" runs are made by one person on one GPU type (T4), so numbers are comparable.
- Each person uses their own Kaggle account. Do not share one account or create extras.

 
## 5. Bringing your colleague up to speed (30 minutes)

1. Read this note, then [[Study Topics]] items 1-3.
2. Create a Kaggle account and verify the phone number so GPU and internet are enabled.
3. Get the patched script and the saved results from the shared folder.
4. Next session, run a 1-user and 10-user test to confirm their setup matches yours.
5. Agree on the run log format and the folder layout.

> [!question] Open questions for the TA
> - Is a 1.5-3B model on free T4 GPUs acceptable?
> - Is using vLLM fine if our contribution is measurement, tuning, ablations and the calculator, or must we build a component ourselves?
> - Can we use PyTorch Profiler and `nvidia-smi` instead of Nsight and DCGM?
> - What are the deadline and deliverables?

Want me to turn the work split into a week-by-week plan for two people, or write the baseline server and the open-loop load generator next? Both are linked from [[HPC Capstone]].
```