# FlashAttention from First Principles: IO-Aware Exact Attention via Tiling and Recomputation

**Nand Patel**

*Based on: Dao, Fu, Ermon, Rudra & Ré, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness," NeurIPS 2022. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)*

---

## Abstract

Self-attention is the computational core of the Transformer, yet its O(N²) time and memory complexity in sequence length N makes long-context training prohibitively expensive. Most efforts to address this trade model quality for speed. FlashAttention takes a different path: it computes *exact* attention but reorganizes the computation to be **IO-aware**—minimizing reads and writes between slow GPU High-Bandwidth Memory (HBM) and fast on-chip SRAM.

In this article I explain the algorithm from first principles—the memory wall, tiled softmax, the online rescaling trick, and recomputation in the backward pass—and present my own from-scratch implementation as custom Triton GPU kernels. The goal is to show that understanding hardware is not optional for modern ML systems: it is *the* lever that unlocks longer context, lower memory, and faster training.

---

## Introduction

The race toward longer context in large language models—from 2K tokens in early GPT-2 to 128K and beyond in modern systems—is bottlenecked by self-attention. Given input sequences Q, K, V ∈ ℝ^(N×d) (queries, keys, values), standard attention computes:

- **S = Q Kᵀ** ∈ ℝ^(N×N)
- **P = softmax(S)** ∈ ℝ^(N×N)
- **O = P V** ∈ ℝ^(N×d)

The matrix S alone requires O(N²) memory. At sequence length N = 16,384 and head dimension d = 64 in FP16, S occupies ~512 MB *per head*—a cost that makes naïve attention untenable for long sequences.

Many approximate attention methods (Linformer, Performer, sparse patterns) reduce FLOPs to near-linear, yet they often fail to deliver proportional wall-clock speedups. Dao et al. identify the reason: *these methods ignore IO*—the cost of reading and writing data between levels of GPU memory. On a modern A100 GPU, the compute throughput (~312 TFLOPS FP16) dwarfs HBM bandwidth (~2 TB/s); most attention operations are **memory-bound**, not compute-bound.

FlashAttention keeps the exact computation above but *never materializes the full N×N matrices S or P in HBM*. Instead it tiles Q, K, V into SRAM-sized blocks, computes softmax incrementally via an **online rescaling trick**, and fuses the entire forward pass into a single GPU kernel. The backward pass **recomputes** S and P on-the-fly rather than storing them, trading a modest increase in FLOPs for a dramatic reduction in memory traffic.

In this article I:

1. Explain *why* HBM access is the bottleneck (The Memory Wall).
2. Derive the tiled forward pass and the online softmax rescaling step by step (The FlashAttention Algorithm).
3. Walk through the memory-efficient backward pass via recomputation (The Backward Pass).
4. Present my custom Triton kernel implementation with engineering details (My Implementation).

---

**[Insert image 1: hero_standard_vs_flash.png — Standard Attention vs FlashAttention: the N×N matrix is never materialized.]**

---

## The Memory Wall

### GPU Memory Hierarchy

Modern GPUs have a three-level memory hierarchy relevant to kernel programming:

- **Registers:** ~256 KB per SM, latency ~1 cycle (bandwidth not the limiting factor).
- **SRAM (shared memory):** ~192 KB per SM, ~20 MB total, ~19 TB/s bandwidth, latency ~few cycles.
- **HBM:** 40–80 GB, 1.5–2.0 TB/s bandwidth, latency ~hundreds of cycles.

SRAM is roughly **10× faster** than HBM but **1000× smaller**. Every byte that must travel to or from HBM costs precious time. As compute throughput has scaled faster than memory bandwidth generation over generation, an increasing fraction of operations are *memory-bound*: the GPU spends most of its time waiting for data, not computing.

---

**[Insert image 2: gpu_memory_hierarchy_wall.png — GPU memory hierarchy (Registers → SRAM → HBM) and the three HBM round-trips that make standard attention IO-bound.]**

---

### Why Standard Attention is IO-Bound

The standard implementation runs three separate GPU kernels:

1. **Matmul:** Load Q, K from HBM → compute S = QKᵀ → write S to HBM.
2. **Softmax:** Load S from HBM → compute P = softmax(S) → write P to HBM.
3. **Matmul:** Load P, V from HBM → compute O = PV → write O to HBM.

Each step reads and writes an N×N (or N×d) matrix to HBM. The total HBM traffic is **Θ(Nd + N²)**, dominated by the quadratic N² terms for S and P. Even though the softmax itself is a simple elementwise operation, it is *memory-bound*: the GPU finishes the arithmetic long before the data transfer completes.

This is the **memory wall**. FlashAttention's core insight is that we can avoid the N² HBM traffic entirely by restructuring the computation so that S and P *never leave SRAM*.

---

## The FlashAttention Algorithm

FlashAttention fuses the three kernels of standard attention into **one**, processing Q, K, V in *blocks* that fit in SRAM. The key challenge: softmax is a *global* operation—the denominator ℓᵢ = Σⱼ e^(sᵢⱼ) couples all columns of K. FlashAttention overcomes this with an **online rescaling trick** that computes the exact softmax incrementally, one block at a time.

### Tiling: Block Decomposition

Partition:

- **Q** into Tᵣ = ⌈N / Bᵣ⌉ blocks Q₁,…,Q_{Tᵣ}, each of size Bᵣ × d.
- **K, V** into Tᶜ = ⌈N / Bᶜ⌉ blocks Kⱼ, Vⱼ, each of size Bᶜ × d.

Block sizes are chosen so that one block triple (Qᵢ, Kⱼ, Vⱼ) plus the intermediate Sᵢⱼ ∈ ℝ^(Bᵣ×Bᶜ) fits in SRAM. From the paper:

- **Bᶜ = ⌊M / (4d)⌋**
- **Bᵣ = min(⌊M / (4d)⌋, d)**

where M is the SRAM capacity. The factor of 4 accounts for storing Qᵢ, Kⱼ, Vⱼ, and Sᵢⱼ simultaneously in FP32.

---

**[Insert image 3: tiling_block_decomposition.png — Tiling: Q, K, V partitioned into blocks; only the highlighted blocks load into SRAM. The full N×N matrix is never formed.]**

---

### The Online Softmax Trick

The crux of FlashAttention is computing softmax *without* access to the full row of S. We process blocks K₁, K₂, … one at a time, maintaining running statistics.

**Numerically stable softmax.** For a vector x ∈ ℝ^B:

- m(x) = maxᵢ xᵢ
- f(x) = exp(x − m(x))
- ℓ(x) = Σᵢ f(x)ᵢ
- softmax(x) = f(x) / ℓ(x)

**Merging two blocks.** Given two blocks x⁽¹⁾, x⁽²⁾ and the concatenation x = [x⁽¹⁾ x⁽²⁾]:

- **m(x) = max(m(x⁽¹⁾), m(x⁽²⁾))**
- **ℓ(x) = e^(m(x⁽¹⁾)−m(x)) ℓ(x⁽¹⁾) + e^(m(x⁽²⁾)−m(x)) ℓ(x⁽²⁾)**

One of the two exponential correction factors is always e⁰ = 1 (whichever block had the larger max), so the update is both numerically stable and cheap. We can therefore maintain (mᵢ, ℓᵢ) per query row and update them incrementally as each new key block Kⱼ arrives.

---

**[Insert image 4: online_softmax_three_term_update.png — Online softmax: running statistics (mᵢ, ℓᵢ, Oᵢ) updated incrementally per key block via the three-term output update rule.]**

---

### Deriving the Output Update Rule

We want to maintain a running output Oᵢ that is always a correctly normalized partial attention output over all key blocks processed *so far*.

**Setup.** After processing key blocks 1,…,j−1, we have: mᵢ^old (running row-max), ℓᵢ^old (running sum of exponentiated scores), Oᵢ^old (running output, already normalized by ℓᵢ^old).

**New block arrives.** When block Kⱼ, Vⱼ is loaded, we compute:

- Sᵢⱼ = Qᵢ Kⱼᵀ
- m̃ᵢⱼ = rowmax(Sᵢⱼ)
- P̃ᵢⱼ = exp(Sᵢⱼ − m̃ᵢⱼ)
- ℓ̃ᵢⱼ = rowsum(P̃ᵢⱼ)

**Merge statistics:**

- **mᵢ^new = max(mᵢ^old, m̃ᵢⱼ)**
- **ℓᵢ^new = e^(mᵢ^old − mᵢ^new) ℓᵢ^old + e^(m̃ᵢⱼ − mᵢ^new) ℓ̃ᵢⱼ**

**The three-term output update.** The fully normalized output after including block j is:

**Oᵢ^new = (1/ℓᵢ^new) · [ e^(mᵢ^old−mᵢ^new) · ℓᵢ^old · Oᵢ^old  +  e^(m̃ᵢⱼ−mᵢ^new) · P̃ᵢⱼ Vⱼ ]**

In code, this becomes three operations per iteration:

1. **Rescale old output:** acc_o ← acc_o × α_old, where α_old = e^(mᵢ^old − mᵢ^new).
2. **Add new contribution:** acc_o ← acc_o + α_new · (P̃ᵢⱼ Vⱼ), where α_new = e^(m̃ᵢⱼ − mᵢ^new).
3. **Renormalize:** acc_o ← acc_o / ℓᵢ^new.

*Implementation tip:* Oᵢ, ℓᵢ, and mᵢ must be kept in *registers or SRAM* across the inner loop over K/V blocks. They are written back to HBM only once, when the outer loop over query blocks finishes.

---

### Forward Pass: Algorithm 1

**Input:** Q, K, V in HBM; SRAM of size M.  
**Output:** O, L (logsumexp for backward).

1. Set Bᶜ = ⌊M/(4d)⌋, Bᵣ = min(⌊M/(4d)⌋, d). Initialize O = 0, ℓ = 0, m = −∞.
2. Partition Q into Tᵣ blocks of size Bᵣ×d; K, V into Tᶜ blocks of size Bᶜ×d.
3. For j = 1 to Tᶜ: load Kⱼ, Vⱼ from HBM to SRAM. For i = 1 to Tᵣ: load Qᵢ, Oᵢ, ℓᵢ, mᵢ to SRAM. On chip: compute Sᵢⱼ = Qᵢ Kⱼᵀ, block softmax stats, merge (mᵢ^new, ℓᵢ^new), and the three-term Oᵢ update. Write Oᵢ, ℓᵢ, mᵢ back to HBM.
4. Store Lᵢ = mᵢ + log ℓᵢ for each row i (for backward). Return O, L.

**Theorem (Correctness & Complexity).** This algorithm returns O = softmax(QKᵀ)V with O(N²d) FLOPs and O(N) additional memory beyond inputs and output.

**Theorem (IO Complexity).** Standard attention requires Θ(Nd + N²) HBM accesses. FlashAttention requires Θ(N² d² M⁻¹) HBM accesses. For d = 64, M ≈ 100 KB, FlashAttention performs roughly **25× fewer** HBM accesses per N² term. The paper reports up to 9× fewer in practice, with ~7.6× wall-clock speedup on GPT-2 attention.

**Proposition (Optimality).** No exact attention algorithm can achieve o(N² d² M⁻¹) HBM accesses for all M ∈ [d, Nd]. FlashAttention is **asymptotically optimal** in its HBM access pattern.

---

**[Insert image 5: io_complexity_comparison.png — IO complexity: Standard Θ(Nd+N²) vs FlashAttention Θ(N²d²/M). ~25× fewer HBM accesses. Asymptotically optimal.]**

---

## The Backward Pass: Recomputation

The backward pass is where the memory savings compound. Standard backprop through attention requires storing S and P (or at least P)—an O(N²) memory cost—to compute gradients dQ, dK, dV. FlashAttention's insight: **don't store them. Recompute them.**

We saved the per-row logsumexp Lᵢ = mᵢ + log ℓᵢ from the forward pass, so we can reconstruct Pᵢⱼ from Q, K, and L on-the-fly:

**Pᵢⱼ = exp(Sᵢⱼ − Lᵢ),** where **Sᵢⱼ = Qᵢ Kⱼᵀ**.

This costs extra FLOPs (recomputing Sᵢⱼ via a matmul) but *avoids reading the N×N matrix P from HBM*, which is the dominant cost. The net effect: the backward pass is actually **faster** than the standard implementation despite doing more arithmetic.

### Deriving the Gradients

Given upstream gradient dO = ∂φ/∂O:

- **dV = Pᵀ dO** (per block: dvⱼ = Σᵢ Pᵢⱼ doᵢ).
- **dP = dO Vᵀ** (per element: dPᵢⱼ = doᵢᵀ vⱼ).
- **dSᵢⱼ = Pᵢⱼ (dPᵢⱼ − Dᵢ),** where **Dᵢ = Σⱼ Pᵢⱼ dPᵢⱼ = doᵢᵀ oᵢ**. This identity is computed on-chip as a single row-wise dot product—no O(N²) storage.
- **dQ = τ · dS · K**, **dK = τ · dSᵀ Q**, where τ = 1/√d.

---

**[Insert image 6: backward_pass_recomputation.png — Backward pass: recompute Sᵢⱼ, Pᵢⱼ on-chip from Lᵢ instead of storing O(N²). More FLOPs but 9× fewer HBM accesses → 5.7× faster.]**

---

## My Implementation: Custom Triton Kernels

I implemented FlashAttention from scratch as custom Triton GPU kernels, called from PyTorch. Triton is a language and compiler for writing GPU kernels with explicit control over tiling, shared memory, and thread-block scheduling.

### Forward Kernel (core loop)

```python
# Each program owns one (batch, head, query_block) triple
pid = tl.program_id(0)
block_m = pid % num_block_m
bh = pid // num_block_m

q = tl.load(q_ptrs, mask=q_mask, other=0.0)
m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
acc_o = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

for block_n in range(num_block_n):
    k = tl.load(k_ptrs, mask=k_mask, other=0.0)
    v = tl.load(v_ptrs, mask=v_mask, other=0.0)
    s_ij = tl.dot(q, tl.trans(k)) * scale
    if IS_CAUSAL:
        causal_mask = offs_m[:, None] >= offs_n[None, :]
        s_ij = tl.where(causal_mask, s_ij, float("-inf"))
    m_ij = tl.max(s_ij, axis=1)
    p_ij = tl.exp(s_ij - m_ij[:, None])
    l_ij = tl.sum(p_ij, axis=1)
    m_new = tl.maximum(m_i, m_ij)
    alpha_old = tl.exp(m_i - m_new)
    alpha_ij = tl.exp(m_ij - m_new)
    l_new = alpha_old * l_i + alpha_ij * l_ij
    acc_o = acc_o * alpha_old[:, None]
    pv = tl.dot(p_ij.to(v.dtype), v)
    acc_o = acc_o + alpha_ij[:, None] * pv
    acc_o = acc_o / l_new[:, None]
    m_i, l_i = m_new, l_new

tl.store(o_ptrs, acc_o, mask=q_mask)
tl.store(l_ptrs, m_i + tl.log(l_i), mask=offs_m < seq_len)
```

### Backward Kernel (core loop)

```python
q = tl.load(q_ptrs, mask=q_mask, other=0.0)
o = tl.load(o_ptrs, mask=q_mask, other=0.0)
do = tl.load(do_ptrs, mask=q_mask, other=0.0)
L_i = tl.load(l_ptrs, mask=offs_m < seq_len, other=0.0)
dq_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

for block_n in range(num_block_n):
    k = tl.load(k_ptrs, mask=k_mask, other=0.0)
    v = tl.load(v_ptrs, mask=v_mask, other=0.0)
    s_ij = tl.dot(q, tl.trans(k)) * scale
    p_ij = tl.exp(s_ij - L_i[:, None])
    dv_contrib = tl.dot(tl.trans(p_ij.to(v.dtype)), do)
    dp_ij = tl.dot(do, tl.trans(v))
    D_i = tl.sum(do * o, axis=1)
    ds_ij = p_ij * (dp_ij - D_i[:, None])
    dq_acc += tl.dot(ds_ij.to(q.dtype), k) * scale
    dk_contrib = tl.dot(tl.trans(ds_ij.to(k.dtype)), q) * scale
    tl.atomic_add(dk_ptrs, dk_contrib.to(K.dtype.element_ty), mask=dk_mask)
    tl.atomic_add(dv_ptrs, dv_contrib.to(V.dtype.element_ty), mask=dv_mask)

tl.store(dq_ptrs, dq_acc.to(q.dtype), mask=q_mask)
```

### Engineering Decisions

- **BLOCK_M = BLOCK_N = 64:** A 64×64 tile fits (Qᵢ, Kⱼ, Vⱼ, Sᵢⱼ) in SRAM and saturates tensor cores.
- **BLOCK_D = next_pow2(d), ≤ 128:** Power-of-two for Triton vectorization; cap keeps SRAM usage in check.
- **One program per (b, h, i):** B×H×Tᵣ programs in total; each program loops over all key blocks.
- **tl.atomic_add for dK, dV:** Multiple query blocks contribute to the same key/value block; atomics avoid race conditions.
- **Causal mask:** `offs_m[:, None] >= offs_n[None, :]` generates the lower-triangular mask on-chip with no HBM access.
- **Store Lᵢ = mᵢ + log ℓᵢ:** A single scalar per row is enough to recompute Pᵢⱼ = exp(Sᵢⱼ − Lᵢ) in the backward pass.

---

### Correctness & Benchmarks

Kernels are validated against a PyTorch dense causal attention reference. Forward tolerance: &lt; 10⁻² max absolute error. Backward: &lt; 10⁻¹ (FP16 accumulation, atomic-add ordering).

*[Placeholder: add your benchmark table and throughput plot from your runs of `python -m kernels.benchmark_triton` and `benchmarks/plot_efficiency.py`.]*

---

*[Placeholder: insert your actual benchmark throughput plot from your runs.]*

---

## Conclusion

The dominant bottleneck in self-attention is not the O(N²d) FLOPs—it is the Θ(Nd + N²) bytes of HBM traffic required to materialize and read back the N×N attention matrix. FlashAttention eliminates this by:

1. **Tiling** Q, K, V into SRAM-sized blocks so that Sᵢⱼ and Pᵢⱼ are computed on-chip and never written to HBM.
2. Using an **online softmax** (the rescaling trick) to maintain exact running statistics (mᵢ, ℓᵢ, Oᵢ) as each key block arrives, updating the output via the three-term rule.
3. **Recomputing** Sᵢⱼ and Pᵢⱼ in the backward from the saved logsumexp Lᵢ, trading a small FLOP increase for a massive reduction in memory traffic.

The result is an algorithm that is **exact** (no approximation), **IO-optimal**, and in practice 5–7× faster than standard attention on common sequence lengths.

Implementing this from scratch as Triton kernels reinforced a core lesson: *understanding hardware is not optional*. The gap between a mathematically correct PyTorch implementation and a hardware-aware fused kernel can be an order of magnitude in wall-clock time. For modern ML systems—where context length, batch size, and training throughput are the competitive axes—low-level systems engineering is the lever that matters most.

---

## References

1. T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness," *NeurIPS* 2022. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
2. P. Tillet, H. S. Kung, and D. Cox, "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations," *MAPL* 2019.
3. A. Vaswani et al., "Attention Is All You Need," *NeurIPS* 2017.
4. M. N. Rabe and C. Staats, "Self-Attention Does Not Need O(n²) Memory," arXiv:2112.05682, 2021.
5. M. Milakov and N. Gimelshein, "Online Normalizer Calculation for Softmax," arXiv:1805.02867, 2018.
