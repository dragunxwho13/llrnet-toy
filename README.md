# llrnet-toy

A tiny, CPU-only re-creation of the **LLRNet idea** from NVIDIA's pyAerial examples:
a small neural network that replaces the soft demapper in a receiver.

> **Not affiliated with NVIDIA.** This is my own NumPy code. It is **not** pyAerial
> and **not** a full 5G NR receiver. I don't have an NVIDIA GPU, so I read NVIDIA's
> example notebooks and rebuilt the core idea from scratch on a CPU.

## The experiment

16-QAM bits go through a noisy channel. Two receivers turn the received symbols into soft bit values (LLRs):

1. **Classical:** a max-log soft demapper that assumes a clean AWGN channel.
2. **Learned:** a two-layer neural network (64 + 64 units) trained to output the LLRs.

Two scenarios, compared by bit error rate (BER) against SNR:

| Scenario | What changes |
|---|---|
| **A. Clean AWGN** | The classical demapper's home turf. |
| **B. AWGN + I/Q imbalance** | An impairment the classical demapper does not model (gain mismatch 1.25, phase mismatch 12 degrees). |

## Run it

```bash
pip install numpy matplotlib
python llrnet_toy.py
```

It trains both networks, prints a BER table, and saves `llrnet_toy_result.png`.
Needs Python 3.9+, `numpy` and `matplotlib`. No GPU, no PyTorch.

## Reference results (16 dB SNR)

Output of this script with the fixed seed (`SEED = 7`). Your numbers may differ slightly.

| Scenario | Classical demapper | Neural net |
|---|---|---|
| A. Clean AWGN | 1.85e-03 | 1.86e-03 |
| B. AWGN + I/Q imbalance | 2.23e-02 | 1.01e-03 |

<details>
<summary><b>Full table, all SNRs (click to expand)</b></summary>

**A. Clean AWGN**

| SNR (dB) | Classical | Neural net |
|---|---|---|
| 4 | 1.87e-01 | 1.88e-01 |
| 6 | 1.41e-01 | 1.41e-01 |
| 8 | 9.83e-02 | 9.83e-02 |
| 10 | 5.89e-02 | 5.89e-02 |
| 12 | 2.83e-02 | 2.84e-02 |
| 14 | 9.41e-03 | 9.49e-03 |
| 16 | 1.85e-03 | 1.86e-03 |
| 18 | 1.43e-04 | 1.58e-04 |
| 20 | 5.83e-06 | 5.83e-06 |

**B. AWGN + I/Q imbalance**

| SNR (dB) | Classical | Neural net |
|---|---|---|
| 4 | 1.79e-01 | 1.69e-01 |
| 6 | 1.38e-01 | 1.24e-01 |
| 8 | 1.02e-01 | 8.24e-02 |
| 10 | 7.09e-02 | 4.59e-02 |
| 12 | 4.68e-02 | 1.97e-02 |
| 14 | 3.08e-02 | 5.78e-03 |
| 16 | 2.23e-02 | 1.01e-03 |
| 18 | 1.86e-02 | 6.25e-05 |
| 20 | 1.68e-02 | 1.67e-06 |

Values near or below 1e-5 come from very few error events (a few errors in about 1.2M bits), so treat them as noisy.

</details>

## How to read it

- **Scenario A is a tie.** On a clean noise-only channel the classical method is already near-optimal, so the network can at best match it.
- **Scenario B is a stress test, not a fair fight.** A real receiver would estimate and correct I/Q imbalance before demapping. The point is the idea: a model can learn what the formulas leave out.

## Try it yourself

<details>
<summary><b>Experiments to try (click to expand)</b></summary>

| Change | Where | What to look for |
|---|---|---|
| Weaker imbalance | `G, PHI = 1.05, np.deg2rad(3.0)` | Does the gap between the receivers shrink? |
| No imbalance at all | `G, PHI = 1.0, 0.0` | Both curves should match again. |
| Bigger network | `MLP([3, 64, 64, 4])` to `MLP([3, 128, 128, 4])` | Does it help, or is the small net enough? |
| Fewer training samples | `n=400_000` in `train_net` | How little data still works? |
| Add phase noise | in `channel()`, multiply `x` by `np.exp(1j * 0.05 * rng.standard_normal(x.shape))` | Does the network adapt? |
| Different seed | `SEED = 7` | How much do the numbers move between runs? |

</details>

## Files

| File | What it is |
|---|---|
| `llrnet_toy.py` | The whole experiment (data, both receivers, training, evaluation, plot). |
| `requirements.txt` | `numpy`, `matplotlib`. |

## Source of the idea

NVIDIA's pyAerial examples (LLRNet and related notebooks):
https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/pyaerial/examples.html

The LLRNet idea is described in "Machine LLRning: Learning to Softly Demodulate" (Shental and Hoydis), https://arxiv.org/abs/1907.01512.
