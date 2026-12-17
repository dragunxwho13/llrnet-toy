"""
llrnet_toy.py  -  a tiny CPU-only version of the LLRNet idea.

What it does
------------
16-QAM bits go through a noisy channel. Two receivers turn the received
symbols into soft bit values (LLRs):
  1. Classical: max-log soft demapper (assumes a clean AWGN channel).
  2. Learned:   a small neural network (2 hidden layers) trained to output LLRs.
We compare bit error rate (BER) vs SNR in two scenarios:
  A. Clean AWGN channel            (the classical demapper's home turf)
  B. AWGN + I/Q imbalance          (an impairment the classical demapper does not model)

This is NOT NVIDIA pyAerial and not a 5G NR receiver. It is a small
re-creation of the idea behind the LLRNet notebook, written from scratch.

Needs: Python 3.9+, numpy, matplotlib      (pip install numpy matplotlib)
Run:   python llrnet_toy.py
"""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 7
rng = np.random.default_rng(SEED)

# ---------- 16-QAM, Gray mapped, unit average power ----------
LEV = np.array([-3, -1, 1, 3]) / np.sqrt(10)
AXIS_BITS = {0: (0, 0), 1: (0, 1), 2: (1, 1), 3: (1, 0)}   # level index -> 2 bits
BITS = np.zeros((16, 4), dtype=np.int8)
CONST = np.zeros(16, dtype=complex)
for i in range(4):
    for q in range(4):
        b = AXIS_BITS[i] + AXIS_BITS[q]
        idx = b[0] * 8 + b[1] * 4 + b[2] * 2 + b[3]
        BITS[idx] = b
        CONST[idx] = LEV[i] + 1j * LEV[q]


def modulate(bits):
    idx = bits[:, 0] * 8 + bits[:, 1] * 4 + bits[:, 2] * 2 + bits[:, 3]
    return CONST[idx]


# ---------- channel ----------
G, PHI = 1.25, np.deg2rad(12.0)           # I/Q imbalance: gain and phase mismatch
MU = (1 + G * np.exp(-1j * PHI)) / 2
NU = (1 - G * np.exp(1j * PHI)) / 2


def channel(x, snr_db, impaired):
    sigma2 = 10 ** (-np.asarray(snr_db) / 10.0)
    if impaired:
        x = MU * x + NU * np.conj(x)
    n = np.sqrt(sigma2 / 2) * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    return x + n, sigma2


# ---------- classical max-log demapper (assumes ideal AWGN, known noise variance) ----------
def classical_llr(y, sigma2):
    d2 = np.abs(y[:, None] - CONST[None, :]) ** 2          # (N, 16)
    llr = np.empty((len(y), 4))
    for k in range(4):
        d0 = d2[:, BITS[:, k] == 0].min(axis=1)
        d1 = d2[:, BITS[:, k] == 1].min(axis=1)
        llr[:, k] = (d0 - d1) / sigma2                      # log P(b=1)/P(b=0), max-log
    return llr


# ---------- tiny MLP in NumPy (Adam, BCE-with-logits) ----------
class MLP:
    def __init__(self, sizes, lr=3e-3):
        self.W = [rng.standard_normal((a, b)) * np.sqrt(2 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.lr, self.t = lr, 0
        self.mW = [np.zeros_like(w) for w in self.W]; self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]; self.vb = [np.zeros_like(b) for b in self.b]

    def forward(self, x):
        self.a = [x]
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            x = x @ w + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0)
            self.a.append(x)
        return x

    def step(self, x, bits):
        z = self.forward(x)
        p = 1 / (1 + np.exp(-z))
        loss = -np.mean(bits * np.log(p + 1e-9) + (1 - bits) * np.log(1 - p + 1e-9))
        d = (p - bits) / len(x)
        self.t += 1
        for i in reversed(range(len(self.W))):
            gW, gb = self.a[i].T @ d, d.sum(0)
            if i > 0:
                d = (d @ self.W[i].T) * (self.a[i] > 0)
            for m, v, P, g in ((self.mW, self.vW, self.W, gW), (self.mb, self.vb, self.b, gb)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                P[i] -= self.lr * (m[i] / (1 - 0.9 ** self.t)) / (np.sqrt(v[i] / (1 - 0.999 ** self.t)) + 1e-8)
        return loss


def features(y, snr_db):
    return np.stack([y.real, y.imag, np.full(len(y), snr_db / 20.0)], axis=1)


def train_net(impaired, n=400_000, epochs=25, batch=2048):
    snr = rng.uniform(4, 22, n)
    bits = rng.integers(0, 2, (n, 4)).astype(np.int8)
    y, _ = channel(modulate(bits), snr, impaired)
    X = np.stack([y.real, y.imag, snr / 20.0], axis=1)
    net = MLP([3, 64, 64, 4])
    for ep in range(epochs):
        net.lr = 3e-3 * (0.5 * (1 + np.cos(np.pi * ep / epochs)) * 0.95 + 0.05)   # cosine decay
        order = rng.permutation(n)
        losses = [net.step(X[order[i:i + batch]], bits[order[i:i + batch]]) for i in range(0, n, batch)]
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"    epoch {ep + 1:2d}/{epochs}  loss {np.mean(losses):.4f}")
    return net


def evaluate(net, impaired, snrs, n=300_000):
    out = []
    for s in snrs:
        bits = rng.integers(0, 2, (n, 4)).astype(np.int8)
        y, sigma2 = channel(modulate(bits), s, impaired)
        ber_c = np.mean((classical_llr(y, sigma2) > 0) != bits)
        ber_n = np.mean((net.forward(features(y, s)) > 0) != bits)
        out.append((s, ber_c, ber_n))
    return out


if __name__ == "__main__":
    t0 = time.time()
    snrs = list(range(4, 21, 2))
    results = {}
    for name, impaired in (("A. Clean AWGN", False), ("B. AWGN + I/Q imbalance", True)):
        print(f"\nScenario {name}: training the network...")
        net = train_net(impaired)
        results[name] = evaluate(net, impaired, snrs)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (name, rows) in zip(axes, results.items()):
        s = [r[0] for r in rows]
        ax.semilogy(s, [max(r[1], 1e-6) for r in rows], "o-", label="Classical max-log demapper")
        ax.semilogy(s, [max(r[2], 1e-6) for r in rows], "s-", label="Small neural net")
        ax.set_title(name); ax.set_xlabel("SNR (dB)"); ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("Bit error rate"); axes[0].legend()
    fig.suptitle("16-QAM soft demapping on a laptop CPU (NumPy toy, not pyAerial)")
    fig.tight_layout(); fig.savefig("llrnet_toy_result.png", dpi=160)

    print("\n=== BER results (your numbers will differ slightly) ===")
    for name, rows in results.items():
        print(f"\n{name}\n  SNR(dB)   classical      neural net")
        for s, c, nn in rows:
            print(f"  {s:5d}     {c:.2e}      {nn:.2e}")
    print(f"\nDone in {time.time() - t0:.0f} s. Plot saved as llrnet_toy_result.png")
