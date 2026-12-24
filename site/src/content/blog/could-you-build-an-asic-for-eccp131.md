---
title: "Could You Build a Custom Chip (ASIC) to Crack ECCp-131 in a Week?"
description: "We designed and verified an open-source elliptic-curve ASIC and ran the silicon math: GPUs crush ASICs at 131 bits, while 5 nm chips take over around 146 bits."
pubDate: 2026-12-24
eyebrow: "Hardware & Silicon Economics"
tags: ["asic", "silicon", "hardware", "eccp-131", "gpu"]
ogTitle: "Could You Build a Custom ASIC to Crack ECCp-131 in a Week?"
ogDescription: "We designed and formally verified an open-source ECC Pollard's rho ASIC to find out where rented GPUs beat custom silicon — and where 5 nm ASICs take over."
---

Whenever people hear that we are running hundreds of thousands of GPU-hours to break the 29-year-old **Certicom ECCp-131** cryptography puzzle, the very first question is always the same:

> *"Bitcoin mining moved from graphics cards to custom ASICs over a decade ago. Couldn't you just build a custom chip and crack ECCp-131 in a week?"*

It's a great question — and instead of guessing on the back of a napkin, we went ahead and **designed, simulated, formally proved, and synthesized an open-source elliptic-curve ASIC** right inside the repository ([`hw/` on GitHub](https://github.com/gevermann/ECCp-131-solver/tree/main/hw)) to get real numbers.

The short answer is a fun paradox: **technically yes** — around 300 modern 5 nm chips could crack ECCp-131 in seven days for about **$2,500 of electricity**. **Economically, not even close** — renting spare gaming GPUs beats building a custom 5 nm chip by **more than 250×**.

Here is the plain-English breakdown of why.

---

## What Is an ASIC, and Why Is It Faster Than a GPU?

A modern graphics card like an **NVIDIA RTX 5090** is a Swiss Army knife built for 3D video games and AI models. Most of its giant 750 mm² silicon die is spent on ray-tracing hardware, AI matrix engines (Tensor Cores), video encoders, display controllers, and massive high-speed memory interfaces.

Our elliptic-curve solver barely touches any of that. All it does — trillions of times per second — is add points together on a curve modulo a 131-bit prime number.

An **ASIC** (*Application-Specific Integrated Circuit*) throws away every gaming and AI feature, keeps **only** the tiny math calculator needed for elliptic-curve steps, and stamps **tens of thousands of copies** side-by-side onto a single piece of silicon.

<figure>
  <img
    src="/images/asic-vs-gpu-die-layout.svg"
    alt="To-scale silicon floorplan comparing a 750 mm² NVIDIA RTX 5090 GPU die against a 400 mm² custom 5 nm ECC ASIC packed with 29,616 math cores, plus a gate-level breakdown of our open-source ecc_rho_core RTL."
    width="960"
    height="776"
    loading="eager"
  />
  <figcaption><strong>Silicon floorplan drawn to physical millimeter scale:</strong> throwing away gaming, AI, display, and GDDR7 circuits shrinks the chip by 47% while packing 29,616 dedicated ECC math cores onto a 20 × 20 mm 5 nm die. Below: the measured Yosys gate breakdown of one open-source <code>ecc_rho_core</code>.</figcaption>
</figure>

---

## So We Actually Built the Chip Blueprint

To anchor our numbers in real gates instead of wild guesses, we wrote a complete, vendor-free SystemVerilog chip design in [`hw/`](https://github.com/gevermann/ECCp-131-solver/tree/main/hw). Rather than hardwiring it to one puzzle, we made it a **programmable prime-field ECC engine** that handles any prime curve from 64 bits up to 256 bits (including ECCp-131, `ecdlp.live` puzzles, and Bitcoin's `secp256k1`):

- **Bit-exact math compatibility:** Standard hardware multipliers pick fixed powers of two that don't match our GPU solver's 140-bit Montgomery domain. By adding a programmable final shift register, a single hardware multiplier produces the **exact same Distinguished Points** as our production CUDA, Metal, Vulkan, and C11 solvers.
- **Zero-multiplier modular division:** Every curve step needs a modular inverse, which is normally ~50× slower than multiplying. Our hardware inverter computes it using pure bit-shifts and additions — zero multipliers required — and is mathematically guaranteed never to hang.
- **Verified like real silicon:** We simulated the full 8-pin chip over a real SPI serial interface until it discovered a real Certicom ECCp-131 Distinguished Point matching our C11 replayer to the last bit, passed **6 SymbiYosys formal verification runs** (safety + reachability checks with `Yices` and `Bitwuzla`), and synthesized the design with **Yosys** to extract real gate counts and chip areas on 130 nm (`SKY130`), 7 nm (`ASAP7`), and Xilinx UltraScale+ FPGAs.

---

## How Many Custom Chips Break ECCp-131 in One Week?

Breaking ECCp-131 in **7 days** requires **58.3 trillion steps per second** — roughly **1,704 RTX 5090s** pulling a full megawatt of power (~$21,500 in datacenter electricity for the week).

When we scaled our synthesized elliptic-curve cores onto a large **400 mm² 5 nm chip** (paired with Montgomery batching so dozens of walks share one inverter), we ran straight into a classic modern chip-design wall called **dark silicon**:

- **At normal voltage (`0.65 V`):** Packing ~29,600 math cores onto one 400 mm² 5 nm chip makes the die so dense that running all of them at full clock speed would draw over 1.5 kilowatts and melt the package. Throttled back to a realistic `450 W` heat limit, the chip slows down to `0.27 GHz` (`74 billion steps/s` — only ~2.2× faster than an RTX 5090).
- **At Bitcoin-miner voltage (`0.40 V` near-threshold DVFS):** Because chip power drops with the *square* of voltage, lowering the voltage to `0.40 V` (the exact trick used in modern 5 nm Bitcoin miners like the Antminer S21) lets the same chip run **2.6× faster** inside the same power budget: **`192 billion steps/s`** at `386 W` (**5.6× an RTX 5090**, and **8.7× more energy-efficient per step**!).

Here is how the options stack up for a 1-week ECCp-131 sprint (including `1.25×` datacenter cooling/PUE overhead at `$0.10/kWh`):

| Hardware Target | Speed / Chip | Power | Energy / Step | Chips Needed (1 Week) | 1-Week Electricity |
|---|---:|---:|---:|---:|---:|
| **Custom 3 nm ASIC** (400 mm², 0.38 V DVFS) | **285 B/s** | 447 W | **1.57 nJ** | **205 chips** | **$1,924** |
| **Custom 5 nm ASIC** (400 mm², 0.40 V DVFS) | **192 B/s** | 386 W | **2.01 nJ** | **304 chips** | **$2,465** |
| **Custom 7 nm ASIC** (200 mm², exact RTL) | 29.4 B/s | 250 W | 8.50 nJ | 1,981 chips | $10,400 |
| **Xilinx VU13P FPGA** (16 nm, DSP-batched est.) | ~3.5 B/s | 225 W | 64.3 nJ | ~16,650 FPGAs | ~$78,700 |
| **NVIDIA RTX 5090** (4 nm, measured) | 34.2 B/s | 600 W | 17.5 nJ | 1,704 GPUs | $21,470 |
| **NVIDIA RTX 5070 Ti** (4 nm, measured) | 13.8 B/s | 229 W | 16.6 nJ | 4,220 GPUs | $20,312 |

*(Note: our Yosys gate synthesis uses simple area-only logic libraries without commercial Booth multiplier cells; a full commercial 5 nm physical flow would push chip throughput another ~30–40% higher toward ~270 B/s.)*

---

## The Catch: Why GPUs Still Win by 260× on ECCp-131

If ~300 chips can finish a 29-year-old puzzle in a single week for $2,500 of electricity, why aren't we ordering silicon tomorrow?

Because of **the printing press problem**.

Making individual chips on a 300 mm silicon wafer is surprisingly affordable — a 5 nm wafer costs around **$16,500** and yields roughly 100 working 400 mm² dies (about **$590 per chip** once packaged, tested, and mounted on a 450 W server board at volume).

What costs a fortune is building the printing press *before chip #1 ever comes off the line*: roughly 70–80 extreme-ultraviolet (EUV) photomasks, chip verification engineering, EDA software licenses, and packaging tooling — easily **$25 million+** upfront at 5 nm.

Meanwhile, **NVIDIA already paid an even larger upfront bill** for its 4 nm Blackwell chips and spread that cost across tens of millions of gaming PCs and AI servers. Because our solver fits inside a GPU's on-chip L2 cache, renting spare **RTX 5070 Ti** GPUs on spot marketplaces costs roughly **$96,000** for the entire ECCp-131 search (`$0.136/hr` P25 spot on Vast.ai).

### What About Cheaper Shared Shuttles or FPGAs?

There *are* ways to cut upfront chip costs dramatically, and every one of them runs into a simple catch:

- **Shared prototype shuttles (MPWs):** Services like TSMC CyberShuttle, Muse, and Europractice let 30–80 teams split one mask set. Hobby 130 nm shuttles like **Tiny Tapeout** or 1 mm² `SKY130` MPWs cost just **a few thousand dollars** — awesome for putting a small educational elliptic-curve demo chip on your desk! — and 28 nm–5 nm shuttles drop prototype costs to `$50k–$800k+`. The catch is that shuttles only deliver **~40–100 tiny prototype dies**, nowhere near enough aggregate speed to solve ECCp-131 (and fabs don't allow volume production off a shared shuttle).
- **Reprogrammable FPGAs:** Zero mask cost, *but* programmable routing eats huge area and power. Even a `$6,000+` high-end **Xilinx VU13P** maxes out around `~3.5 B/s` — roughly **4× slower than a single `$750` RTX 5070 Ti**.

---

## Where Custom Silicon *Does* Beat GPUs

Here is the coolest insight from the study. Because Pollard's rho scales as the square root of the curve size, **every +2 bits of key length doubles the total work** (and every +10 bits multiplies the work by **32×**).

Upfront mask cost stays fixed at ~$25M, while GPU rental cost explodes exponentially. That creates a sharp crossover right around **145–146 bits**:

<figure>
  <img
    src="/images/asic-vs-gpu-cost-crossover.svg"
    alt="Log-scale total cost chart from ECCp-131 to ECCp-160 comparing rented RTX 5070 Ti GPUs against a custom 5 nm ASIC with $25M upfront NRE. GPUs are ~264x cheaper at ECCp-131, crossover occurs near ECCp-146, and the ASIC is ~14x cheaper at ECCp-160."
    width="960"
    height="496"
    loading="lazy"
  />
  <figcaption><strong>The $25 million printing press:</strong> GPU rental cost doubles every +2 bits of key length, while the 5 nm ASIC starts on a flat ~$25M mask/NRE floor and crosses underneath GPUs around <strong>ECCp-146</strong>.</figcaption>
</figure>

| Puzzle Size | Expected Steps | Rented GPUs (RTX 5070 Ti Spot) | Custom 5 nm ASIC (NRE + Chips + Power) | Cheaper Option |
|---|---:|---:|---:|---|
| **ECCp-131** | 3.52 × 10<sup>19</sup> | **$96,400** | $25.4M | **GPUs (~264× cheaper)** |
| **ECCp-140** | 1.06 × 10<sup>21</sup> | **$4.01M** | $25.6M | **GPUs (~6× cheaper)** |
| **ECCp-146** | 8.45 × 10<sup>21</sup> | $32.1M | **$27.2M** | **5 nm ASIC (crossover)** |
| **ECCp-150** | 3.38 × 10<sup>22</sup> | $128.5M | **$33.4M** | **5 nm ASIC (~4× cheaper)** |
| **ECCp-160** | 1.08 × 10<sup>24</sup> | $4.11B | **$294.3M** | **5 nm ASIC (~14× cheaper)** |

*(Curves above 138 bits also lose ~28% GPU speed when they overflow our 5×28-bit CUDA kernel into 6 limbs, pushing the crossover slightly earlier.)*

And just to keep perspective on real-world security: **256-bit elliptic curves** (used by HTTPS, Apple/Signal messaging, and Bitcoin) are **billions of billions of times harder than ECCp-131** (and still hundreds of trillions of times harder than ECCp-160) — completely safe from both GPUs and custom ASICs alike.

---

## The Takeaway

ECCp-131 sits in a fascinating historical sweet spot: **too small to justify a $25M custom 5 nm ASIC**, yet **just small enough that ordinary consumer GPUs — united by an open community — can finally crack a puzzle that has stood since 1997**.

If you want to explore the open-source chip RTL, formal proofs, Yosys synthesis scripts, or LibreLane/OpenROAD configs, everything is MIT-licensed in [`hw/` on GitHub](https://github.com/gevermann/ECCp-131-solver/tree/main/hw). And if you have spare GPU cycles to put toward solving ECCp-131 the practical way, come [join the live search](/) or dive into [how the GPU solver works](/gpu)!
