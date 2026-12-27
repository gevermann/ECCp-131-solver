---
title: "Could You Build a Custom Chip (ASIC) to Crack ECCp-131 in a Week?"
seoTitle: "Can a 5 nm ASIC Crack ECCp-131? Custom Chip vs. GPU Cost"
description: "I built an open-source elliptic-curve ASIC blueprint to test if 5 nm chips beat GPUs on ECCp-131: 304 chips take 1 week, yet rented GPUs win by ~260×."
pubDate: 2026-12-24
eyebrow: "Hardware & Silicon Economics"
tags: ["asic", "eccp-131", "elliptic-curve", "gpu-vs-asic", "silicon", "hardware"]
ogTitle: "Could You Build a Custom 5 nm Chip to Crack ECCp-131 in a Week?"
ogDescription: "304 custom 5 nm chips could crack ECCp-131 in a week for ~$2,500 of power — yet rented gaming GPUs still win by ~260×. Inside the open-source blueprint and silicon math."
ogImage: "/images/og-asic-eccp131.png"
ogImageAlt: "NVIDIA RTX 5090 GPU vs. custom 5 nm elliptic-curve ASIC comparison: 304 chips for 1 week, ~260× cheaper on rented GPUs at ECCp-131, crossover around 146 bits."
---

Whenever people hear that we are running hundreds of thousands of GPU-hours to break the 29-year-old **Certicom ECCp-131** cryptography puzzle, the very first question is always the same:

> *"Bitcoin mining moved from graphics cards to custom ASICs over a decade ago. Couldn't you just build a custom chip and crack ECCp-131 in a week?"*

It's a great question. I'm not a hardware engineer, so instead of guessing on the back of a napkin, I used the same [AI-assisted workflow behind the GPU solver](/blog/dabbling-in-cryptography) to **design, simulate, verify, and compile a real open-source elliptic-curve chip blueprint** right inside the repository ([`hw/` on GitHub](https://github.com/gevermann/ECCp-131-solver/tree/main/hw)) — then ran the silicon and factory math on actual gate counts.

The short answer is a funny split: **technically yes** — roughly 300 modern 5-nanometer chips (5 nm, the tiny transistor scale inside flagship phones and AI GPUs) could crack ECCp-131 in seven days for about **$2,500–$2,800 of electricity**. **Economically, not even close** — renting spare gaming GPUs beats building a custom 5 nm chip by **~260×**.

Here's how the math works out.

---

## What Is an ASIC, and Why Is It Faster Than a GPU?

A flagship graphics card like an **NVIDIA RTX 5090** is a Swiss Army knife built for 3D video games and AI models. Most of its giant 750 mm² silicon die is spent on ray-tracing hardware, AI matrix engines (Tensor Cores), video encoders, display controllers, and massive high-speed video memory interfaces.

Our elliptic-curve solver barely touches any of that. All it does — tens of billions of times per second per GPU, and trillions across a cluster — is add points together on a curve modulo a 131-bit prime number.

An **ASIC** (*Application-Specific Integrated Circuit*) throws away every gaming and AI feature, keeps **only** the tiny math calculator needed for elliptic-curve steps, and stamps **tens of thousands of copies** side-by-side onto a single piece of silicon.

<figure>
  <img
    src="/images/asic-vs-gpu-die-layout.svg"
    alt="To-scale silicon floorplan comparing a 750 mm² NVIDIA RTX 5090 GPU die against a 400 mm² modeled custom 5 nm ECC chip packed with 29,616 math cores."
    width="960"
    height="510"
    loading="eager"
  />
  <figcaption><strong>Silicon floorplan drawn to physical millimeter scale:</strong> stripping away gaming, AI, display, and external video-memory circuits cuts chip area by 47% while packing 29,616 dedicated elliptic-curve math cores onto 400 mm² of 5 nm silicon.</figcaption>
</figure>

---

## Designing an Open-Source Elliptic-Curve ASIC Blueprint

To anchor the numbers in real logic gates rather than hand-waving, I wrote a complete, open-source chip blueprint in [`hw/`](https://github.com/gevermann/ECCp-131-solver/tree/main/hw) using SystemVerilog (the standard language engineers use to design silicon). Rather than hardwiring it to one puzzle, it is a programmable elliptic-curve engine that handles any curve from 64 bits up to 256 bits (including ECCp-131, `ecdlp.live` puzzles, and Bitcoin's `secp256k1`):

- **Bit-exact with our GPU solver:** Standard hardware multipliers choose bit widths that are multiples of their word size (144, 160, or 192 bits), skipping our GPU solver's 140-bit Montgomery math layout. By adding a small programmable final adjustment and variable barrel shifter, a single hardware multiplier finds the exact same *Distinguished Points* (the rare checkpoint results we save to spot collisions) as our CUDA, Metal, Vulkan, and C11 solvers.
- **Tiny, multiplier-free division:** Every step of our curve-cracking algorithm (*Pollard's rho*) needs a modular inverse (the finite-math equivalent of division) to compute a unique normal (affine) x-coordinate for the next jump. Doing that naively costs ~195 multiplications via Fermat's Little Theorem (and even a heavily tuned GPU binary inverter takes ~10–20× a multiply). Our hardware inverter solves it in ~185 clock cycles using only simple bit-shifts and additions — zero multipliers required — and is mathematically guaranteed to finish on every input without hanging.
- **Tested like real silicon:** I simulated the full chip over a simple 8-signal serial link (SPI, like a Raspberry Pi sensor) until it discovered a real ECCp-131 checkpoint matching our C reference verifier to the last bit, ran **6 automated formal verification proofs** on the arithmetic building blocks (full 256-bit proof for modular add/subtract and exhaustive scaled 6-bit proofs for the multiplier and inverter), and compiled the design into standard-cell gate counts and pre-layout cell areas on 130 nm, 7 nm, and reprogrammable FPGA targets. *(For hardware folks: verified with Verilator/cocotb + SymbiYosys/`Yices`/`Bitwuzla` and synthesized with Yosys against `SKY130` and `ASAP7` proxy libraries, plus Xilinx UltraScale+ FPGAs.)*

---

## How Many Custom 5 nm Chips Break ECCp-131 in One Week?

Breaking ECCp-131 in **7 days** requires **58.3 trillion steps per second** — **1,704 RTX 5090s** pulling a full megawatt of power (~$21,500 in datacenter electricity for the week).

Our exact open-source blueprint (`hw/rtl/`) runs one walk at a time per core. For a realistic production chip, a silicon team would scale those same measured math blocks into a **modeled batched design** — widening the multiplier to three parallel 64-bit units with a tiny 5.4 KB per-core memory so **512 walks across 8 lanes share a single slow inverter**.

Scaling that batched core onto **400 mm² of 5 nm silicon** hits a classic modern chip-design wall called **dark silicon**:

- **At normal voltage (`0.65 V`):** Packing 29,616 math cores onto 400 mm² makes the silicon so dense that running all of them at full clock speed would draw ~1.85 kilowatts and overheat the chip. Throttled back to a realistic `450 W` heat limit, the chip slows to `0.27 GHz` (`73.8 billion steps/s` — only ~2.2× faster than an RTX 5090).
- **At Bitcoin-miner low voltage (`0.40 V`):** Because dynamic chip power drops with the *square* of voltage, lowering the voltage to `0.40 V` lets the same silicon area run **2.6× faster** inside the heat budget: **`192 billion steps/s`** at `386 W` of silicon power (**5.6× an RTX 5090**).
- **One real-world hardware catch:** Unlike a Bitcoin SHA-256 miner (which has almost no on-chip memory), our batched ECC design carries ~172 MB of fast on-chip memory (SRAM) — and running `386 W` at `0.40 V` pulls nearly 1,000 amps! In real hardware, you solve both the way modern Bitcoin miners (like the Antminer S21) actually do: split that 400 mm² budget into **smaller voltage-stacked dies wired in series on a board** (which also improves wafer yield) and feed the SRAM a separate higher-voltage rail (or 8-transistor low-voltage cells).

Here is how the options stack up for a 1-week ECCp-131 sprint (including 25% datacenter cooling/power overhead at `$0.10/kWh`):

| Hardware Target | Steps / Sec per Chip | Power | Energy / Step | Chips Needed (1 Week) | 1-Week Electricity |
|---|---:|---:|---:|---:|---:|
| **Custom 3 nm ASIC** (modeled batched, 400 mm², 0.38 V) | **285 billion** | 447 W\* | **1.57 nJ** | **205 chips** | **$1,924** |
| **Custom 5 nm ASIC** (modeled batched, 400 mm², 0.40 V) | **192 billion** | 386 W\* | **2.01 nJ** | **304 chips** | **$2,465** |
| **Custom 7 nm ASIC** (exact unbatched blueprint, 200 mm²) | 29.4 billion | 250 W\* | 8.50 nJ | 1,981 chips | $10,400 |
| **High-end FPGA** (Xilinx VU13P, 16 nm, batched est.) | ~3.5 billion | 225 W | 64.3 nJ | ~16,650 FPGAs | ~$78,700 |
| **NVIDIA RTX 5090** (TSMC 4NP / 5 nm-class, 600 W cap) | 34.2 billion | 600 W | 17.5 nJ | 1,704 GPUs | $21,470 |
| **NVIDIA RTX 5070 Ti** (TSMC 4NP / 5 nm-class, measured) | 13.8 billion | 229 W | 16.6 nJ | 4,220 GPUs | $20,312 |

*\*Note: ASIC wattage and energy (in nanojoules — lower is better) are die-only silicon power; adding ~10–15% for board voltage regulators and fans trims the wall-to-wall energy edge of the 5 nm ASIC vs. an RTX 5090 from `8.7×` to `~7.5×` (and 1-week electricity from `$2,465` to `~$2,800`). Conversely, our open-source gate synthesis uses generic logic blocks without commercial Booth/Wallace multiplier synthesis or full-adder standard cells; a commercial 5 nm flow could push chip speed another ~30–40% higher toward ~270 billion steps/s.*

---

## The Catch: Why GPUs Still Win by ~260× on ECCp-131

If ~300 chips can finish a 29-year-old puzzle in a single week for ~$2,500–$2,800 of electricity, why aren't we ordering silicon tomorrow?

Because of **the printing press problem**.

Making individual chips on a 12-inch (300 mm) silicon wafer is surprisingly affordable — a 5 nm wafer costs around **$16,500** and yields roughly 100 working 400 mm² dies (about **$590 per chip** once packaged, tested, and mounted on a 450 W server board at volume).

What costs a fortune is building the printing press *before chip #1 ever comes off the line*: roughly **75–85 photomasks** (the microscopic stencils used to print circuits onto silicon, including ~12–15 extreme-ultraviolet EUV layers), chip verification engineering, chip-design software licenses, and packaging tooling — easily **$25 million+** upfront at 5 nm.

Meanwhile, **NVIDIA already paid an even larger upfront bill** for its TSMC 4NP (5 nm-class) Blackwell chips and spread that cost across tens of millions of gaming PCs and AI servers. Because our solver's live walks fit inside a GPU's fast on-chip memory (L2 cache), renting spare **RTX 5070 Ti** GPUs on spot marketplaces like Vast.ai (`$0.136/hr` lower-quartile spot pricing) costs roughly **$96,400** for the entire ECCp-131 search *(assuming persistent off-box walk-slot checkpointing so spot preemptions do not discard partial `w = 30` walks)*.

### What About Cheaper Shared Shuttles or FPGAs?

There *are* ways to cut upfront chip costs dramatically, and every one of them runs into a simple catch:

- **Shared prototype shuttles:** Services like TSMC CyberShuttle, Muse, and Europractice let 30–80 teams split one mask set. Hobbyist 130 nm shuttles like **Tiny Tapeout** or 1 mm² prototype runs cost just **a few thousand dollars** — awesome for putting a tiny educational elliptic-curve demo chip on your desk! — and 28 nm–5 nm shuttles drop prototype costs to `$50k–$800k+`. The catch is that shuttles only deliver **~40–100 tiny prototype dies**, nowhere near enough aggregate speed to solve ECCp-131 (and chip factories don't allow volume production off a shared shuttle).
- **Reprogrammable chips (FPGAs):** Zero mask cost, *but* programmable wiring eats huge area and power. Our unbatched chip blueprint fits ~101 cores (`0.07 billion steps/s`) on an `$8,000+` high-end **Xilinx VU13P**, and even an optimized batched FPGA design maxes out around `~3.5 billion steps/s` — roughly **4× slower than a single `$750` RTX 5070 Ti**.

---

## Where Custom 5 nm Silicon Beats GPUs (The ECCp-146 Crossover)

Here's where the math gets really interesting. Because [Pollard's rho](/math) scales with the square root of the curve size, **every +2 bits of key length doubles the total work** (and every +10 bits multiplies the work by **32×**).

Upfront design and mask costs stay fixed around ~$25M, while GPU rental cost explodes exponentially. That creates a sharp crossover right around **145–146 bits**:

<figure>
  <img
    src="/images/asic-vs-gpu-cost-crossover.svg"
    alt="Simplified log-scale cost chart from ECCp-131 to ECCp-160 comparing rented RTX 5070 Ti GPUs against a custom 5 nm chip with a $25M upfront wall. GPUs are ~260× cheaper at ECCp-131, custom silicon crosses over around ECCp-146, and custom silicon is ~14× cheaper at ECCp-160."
    width="960"
    height="446"
    loading="lazy"
  />
  <figcaption><strong>The $25 million printing press:</strong> GPU rental cost doubles every +2 bits of key length, while a custom 5 nm chip starts on a flat ~$25M upfront wall and crosses underneath GPUs around <strong>ECCp-146</strong>.</figcaption>
</figure>

| Puzzle Size | Expected Steps | Rented GPUs (RTX 5070 Ti Spot) | Custom 5 nm ASIC (Upfront + Chips + Power) | Cheaper Option |
|---|---:|---:|---:|---|
| **ECCp-131** | 3.52 × 10<sup>19</sup> | **$96,400** | $25.4M | **GPUs (~264× cheaper)** |
| **ECCp-140** | 1.06 × 10<sup>21</sup> | **$4.01M** | $25.6M | **GPUs (~6.4× cheaper)** |
| **ECCp-146** | 8.45 × 10<sup>21</sup> | $32.1M | **$27.2M** | **5 nm ASIC (crossover)** |
| **ECCp-150** | 3.38 × 10<sup>22</sup> | $128.5M | **$33.4M** | **5 nm ASIC (~3.9× cheaper)** |
| **ECCp-160** | 1.08 × 10<sup>24</sup> | $4.11B | **$294.3M** | **5 nm ASIC (~14× cheaper)** |

*(Model notes already factored into the table and chart above: ECCp-131 uses Certicom's exact 130.2-bit prime order while 140–160 assume full 2<sup>k</sup> orders; curves above 138 bits lose ~28% GPU speed when numbers outgrow our 5-word CUDA math layout into a 6th word; and ASIC totals size a ≤1-year fleet with a 25-wafer minimum factory order plus conservative >144-bit sizing.)*

And just to keep perspective on real-world security: **255–256-bit elliptic curves** (used by HTTPS, Signal, and Bitcoin) are **roughly 2–9 billion billion times harder than ECCp-131** (`~2–9 × 10¹⁸×`, and still tens to hundreds of trillions of times harder than ECCp-160 — see [the full math breakdown](/math)) — completely safe from both GPUs and custom ASICs alike.

---

## The Takeaway

ECCp-131 lands right in an odd historical sweet spot: **too small to justify a $25M custom 5 nm ASIC**, yet **just small enough that ordinary consumer GPUs — united by an open community — can finally crack a puzzle that has stood since 1997**.

If you want to explore the open-source chip source code, formal proofs, gate-synthesis scripts, or silicon economics model, everything is MIT-licensed in [`hw/` on GitHub](https://github.com/gevermann/ECCp-131-solver/tree/main/hw). And if you have spare GPU cycles to put toward solving ECCp-131 the practical way, come [join the live search](/) or dive into [how the GPU solver works](/gpu)!
