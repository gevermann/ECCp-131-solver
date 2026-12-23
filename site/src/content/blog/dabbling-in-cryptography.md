---
title: "Dabbling in Cryptography Without the Pure-Math Chops"
description: "How a HealthAI ML engineer went from Bruce Schneier's Applied Cryptography and ecdlp.live drand racing to CUDA kernels with Gemini."
pubDate: 2026-12-23
eyebrow: "Origin Story & Engineering Notes"
tags: ["cryptography", "ecdlp.live", "cuda", "drand", "gemini"]
ogTitle: "Dabbling in Cryptography, ecdlp.live & AI-Assisted GPU Systems"
ogDescription: "From Bruce Schneier's Applied Cryptography to racing drand seeds on ecdlp.live and optimizing CPU/CUDA elliptic curve kernels heavily with Gemini."
---

## Always Curious About Cryptography (Even Without the Math Degree)

I've been fascinated by cryptography for as long as I've been in computer science — I still have my dog-eared copy of Bruce Schneier's *Applied Cryptography* lying around on the shelf. At the same time, I'll be the first to admit I don't have the deep number-theory or algebraic geometry background to invent new cryptanalytic attacks. My day job is machine learning and HealthAI (and writing [Dad Strength Daily](https://dadstrengthdaily.com) on the side), not academic cryptography.

That changed from passive reading to hands-on tinkering when I stumbled onto [ecdlp.live](https://ecdlp.live) — a daily live competition solving elliptic curve discrete logarithm puzzles (36-bit through 109-bit curves) seeded right at midnight UTC from the public `drand` randomness beacon. Suddenly there was a real, measurable leaderboard where the algorithms were well-known, and the game came down to pure **systems engineering**.

## Leaning Into the Systems Engineering Side

When you aren't going to out-theorem professional cryptographers, you play to your strengths: **latency, throughput, and tight inner loops**. For `ecdlp.live`, that split cleanly into two fun engineering problems:

1. **Fetching the `drand` seed as fast as physically possible:** Every millisecond spent waiting on a slow HTTP poll after midnight is a millisecond your competitors are already walking the curve. Building a direct BLS12-381 `drand` GossipSub client and low-latency midnight runner shaved seed acquisition down to the wire so the solver kicks off almost instantaneously when a new round drops.
2. **Squeezing CPU and CUDA kernels:** From fast baby-step/giant-step and kangaroo/rho CPU solvers up through custom `5x28`-bit Montgomery CUDA kernels, warp-specialized batch inversion, compact Pornin 2020 binary XGCD, zero register spills, and L2-resident memory layouts, every profiling cycle turned into concrete percentage gains you could immediately see on the clock.

All of that `ecdlp.live` code lives in a companion open-source repository:

- **[github.com/gevermann/ecdlp-live-toolkit](https://github.com/gevermann/ecdlp-live-toolkit)** — High-performance CPU/CUDA solvers (36–109 bit), BLS12-381 `drand` GossipSub client, and low-latency midnight runner collecting all of the `ecdlp.live` work.

## Building Heavily With AI Models (Mostly Gemini)

I want to be completely transparent about how this code came together: both [ecdlp-live-toolkit](https://github.com/gevermann/ecdlp-live-toolkit) and this **ECCp-131** distributed solver were built with heavy use of AI coding and reasoning models — **mostly Gemini at this point**.

Working with AI didn't replace engineering rigor; it multiplied how many micro-architectural hypotheses I could test in an evening. Instead of spending a week hand-coding one PTX instruction schedule or porting `5x28`-bit Montgomery arithmetic to Apple Metal and Vulkan SPIR-V, I could prototype ten variants, inspect real `cuobjdump` SASS, run strict warm A-B-A benchmarks on actual RTX 5090 silicon, and throw away everything that didn't beat baseline.

> **Trust, but cryptographically verify:** Elliptic curve math is wonderfully unforgiving — a single wrong carry bit breaks everything. Every AI-assisted optimization here has to survive bit-exact CPU reference checks, 21 Pornin boundary vectors, planted 131-bit discrete-log recovery tests, and zero-hazard `compute-sanitizer` runs (`memcheck`, `racecheck`, `synccheck`) before it ever touches `main`.

## From Daily Puzzles to a 29-Year-Old Challenge

After pushing the `ecdlp.live` kernels as far as they would go, the natural question was what happens when you point the same systems engineering mindset at the smallest unsolved prime-field Certicom challenge from 1997: **ECCp-131**.

That turned into this site — an open, MIT-licensed distributed search with pre-built binaries for NVIDIA CUDA, AMD/Intel Vulkan, and Apple Silicon Metal, plus an independently verified C11 radix collision store. If you've got spare GPU cycles (or just want to watch the speed curve climb), come [join the live search](/) or check out the [GPU solver architecture](/gpu).
