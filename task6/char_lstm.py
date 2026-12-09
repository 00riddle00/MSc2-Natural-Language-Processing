# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 6: character-based text generation with an LSTM (PyTorch).

Trains a character-level LSTM on texts by one author from the NLTK
Gutenberg corpus (architecture as in Hapke et al. 2019, Chapter 9, and
lecture slides 36-42), then generates text at three sampling temperatures.

Usage:
    uv run python char_lstm.py            # full run
    uv run python char_lstm.py --epochs 1 # quick smoke test

Everything the report needs is written to outputs/.
"""

import argparse
import json
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import nltk
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 451
AUTHOR = "Jane Austen"
FILE_IDS = ["austen-persuasion.txt"]  # one or more texts by the same author
LOWERCASE = True  # as in the book; keeps the vocabulary small (~50 chars)

MAXLEN = 40  # input sequence length (task requirement)
STEP = 3  # stride between overlapping sequences (as in the book)
UNITS = 128  # LSTM hidden units (as in the book and slide 39)
BATCH_SIZE = 128
LEARNING_RATE = 0.01  # RMSprop, as in the book
VAL_FRACTION = 0.05  # last 5 % of sequences, held out to monitor overfitting

GEN_LENGTH = 400  # characters generated per sample
TEMPERATURES = [0.2, 0.7, 1.2]  # task requirement
PROGRESS_EVERY = 5  # print a sample during training every N epochs

OUT = Path("outputs")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Corpus
# ---------------------------------------------------------------------------
def load_corpus():
    nltk.download("gutenberg", quiet=True)
    from nltk.corpus import gutenberg

    text = "\n".join(gutenberg.raw(fid) for fid in FILE_IDS)
    return text.lower() if LOWERCASE else text


# ---------------------------------------------------------------------------
# 2-3. Character dictionaries
# ---------------------------------------------------------------------------
def build_vocab(text):
    chars = sorted(set(text))
    char_indices = {c: i for i, c in enumerate(chars)}  # char -> index
    indices_char = {i: c for i, c in enumerate(chars)}  # index -> char
    return chars, char_indices, indices_char


# ---------------------------------------------------------------------------
# 4. Overlapping 40-character sequences and their next-character targets
# ---------------------------------------------------------------------------
def make_sequences(text, char_indices):
    encoded = np.array([char_indices[c] for c in text], dtype=np.int64)
    starts = np.arange(0, len(text) - MAXLEN, STEP)
    X = np.stack([encoded[s : s + MAXLEN] for s in starts])  # (n, 40)
    y = encoded[starts + MAXLEN]  # (n,)
    return torch.from_numpy(X), torch.from_numpy(y)


# ---------------------------------------------------------------------------
# 5. Model
# ---------------------------------------------------------------------------
class CharLSTM(nn.Module):
    """One-hot characters -> LSTM(128) -> last hidden state -> Linear(V).

    Inputs are one-hot encoded inside forward(), so only integer indices
    are stored. The softmax is applied inside nn.CrossEntropyLoss during
    training and explicitly in predict_proba() during generation.
    """

    def __init__(self, vocab_size, units):
        super().__init__()
        self.vocab_size = vocab_size
        self.lstm = nn.LSTM(vocab_size, units, batch_first=True)
        self.dense = nn.Linear(units, vocab_size)

    def forward(self, x_idx):  # x_idx: (batch, 40) integer indices
        x = F.one_hot(x_idx, self.vocab_size).float()  # (batch, 40, V)
        _, (h_last, _) = self.lstm(x)  # h_last: (1, batch, units)
        return self.dense(h_last[-1])  # logits: (batch, V)

    @torch.no_grad()
    def predict_proba(self, x_idx):
        return F.softmax(self(x_idx), dim=-1)


# ---------------------------------------------------------------------------
# 6. Training
# ---------------------------------------------------------------------------
def run_epoch(model, X, y, loss_fn, optimizer=None, gen=None):
    """One pass over (X, y); trains if an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    order = (
        torch.randperm(len(X), generator=gen, device=X.device)
        if training
        else torch.arange(len(X), device=X.device)
    )
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for i in range(0, len(X), BATCH_SIZE):
            idx = order[i : i + BATCH_SIZE]
            logits = model(X[idx])
            loss = loss_fn(logits, y[idx])
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(idx)
            count += len(idx)
    return total / count


# ---------------------------------------------------------------------------
# 7. Sampling with temperature
# ---------------------------------------------------------------------------
def sample(preds, temperature, rng):
    """Draw a character index from preds rescaled by temperature."""
    preds = np.asarray(preds, dtype=np.float64)
    logits = np.log(preds + 1e-12) / temperature
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))


def generate(model, seed, temperature, char_indices, indices_char, rng):
    model.eval()
    window = [char_indices[c] for c in seed]
    out = []
    for _ in range(GEN_LENGTH):
        x = torch.tensor([window], device=DEVICE)
        preds = model.predict_proba(x)[0].cpu().numpy()
        nxt = sample(preds, temperature, rng)
        out.append(indices_char[nxt])
        window = window[1:] + [nxt]
    return "".join(out)


def word_stats(generated, corpus_words):
    """Share of generated words that occur in the corpus, and distinct words."""
    words = re.findall(r"[a-z]+", generated)
    real = sum(w in corpus_words for w in words)
    return {
        "words": len(words),
        "real_word_share": round(real / len(words), 3) if words else 0.0,
        "distinct_word_share": round(len(set(words)) / len(words), 3) if words else 0.0,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    gen = torch.Generator(device=DEVICE).manual_seed(SEED)
    OUT.mkdir(exist_ok=True)
    print(f"Device: {DEVICE}")

    # Steps 1-4: data
    text = load_corpus()
    chars, char_indices, indices_char = build_vocab(text)
    X, y = make_sequences(text, char_indices)
    n_val = int(len(X) * VAL_FRACTION)
    X_tr, y_tr = X[:-n_val].to(DEVICE), y[:-n_val].to(DEVICE)
    X_val, y_val = X[-n_val:].to(DEVICE), y[-n_val:].to(DEVICE)

    stats = {
        "author": AUTHOR,
        "file_ids": FILE_IDS,
        "lowercase": LOWERCASE,
        "total_characters": len(text),
        "unique_characters": len(chars),
        "vocabulary": "".join(chars),
        "maxlen": MAXLEN,
        "step": STEP,
        "sequences_total": len(X),
        "sequences_train": len(X_tr),
        "sequences_val": len(X_val),
        "device": str(DEVICE),
        "torch_version": torch.__version__,
    }
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    # Step 5: model
    model = CharLSTM(len(chars), UNITS).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    summary = (
        f"{model}\n\n"
        + "\n".join(
            f"{name:20s} {tuple(p.shape)!s:16s} {p.numel():>8,d}"
            for name, p in model.named_parameters()
        )
        + f"\n\nTotal trainable parameters: {n_params:,d}\n"
    )
    print(summary)
    (OUT / "model_summary.txt").write_text(summary)
    stats["parameters"] = n_params

    loss_fn = nn.CrossEntropyLoss()  # softmax + categorical cross-entropy
    optimizer = torch.optim.RMSprop(
        model.parameters(), lr=LEARNING_RATE, alpha=0.9, eps=1e-7
    )  # alpha/eps as in Keras' RMSprop

    # Fixed seed sequence, reused for every temperature (task step 7)
    seed_start = len(text) // 2
    seed = text[seed_start : seed_start + MAXLEN]

    # Step 6: training
    rng = np.random.default_rng(SEED)
    history = {"epoch": [], "loss": [], "val_loss": [], "seconds": []}
    progress = []
    best_val, best_epoch = float("inf"), 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        tr_loss = run_epoch(model, X_tr, y_tr, loss_fn, optimizer, gen)
        val_loss = run_epoch(model, X_val, y_val, loss_fn)
        secs = time.time() - t_ep
        for k, v in zip(history, (epoch, tr_loss, val_loss, secs)):
            history[k].append(v)
        print(
            f"epoch {epoch:3d}/{args.epochs}  loss {tr_loss:.4f}  "
            f"val_loss {val_loss:.4f}  ({secs:.1f} s)"
        )
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            torch.save(model.state_dict(), OUT / "best.pt")
        if epoch % PROGRESS_EVERY == 0:
            g = generate(model, seed, 0.7, char_indices, indices_char, rng)
            block = f"--- epoch {epoch}, T=0.7 ---\n{seed}|{g[:200]}\n"
            print(block)
            progress.append(block)

    stats["training_seconds"] = round(time.time() - t0, 1)
    stats["epochs"] = args.epochs
    stats["final_train_loss"] = history["loss"][-1]
    stats["final_val_loss"] = history["val_loss"][-1]
    stats["best_val_loss"] = best_val
    stats["best_epoch"] = best_epoch

    (OUT / "progress_samples.txt").write_text("\n".join(progress))
    with (OUT / "history.csv").open("w") as f:
        f.write(",".join(history) + "\n")
        for row in zip(*history.values()):
            f.write(",".join(str(v) for v in row) + "\n")

    # Loss curves for the report
    plt.figure(figsize=(6, 4))
    plt.plot(history["epoch"], history["loss"], label="training")
    plt.plot(history["epoch"], history["val_loss"], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "loss.pdf")
    plt.savefig(OUT / "loss.png", dpi=150)

    # Step 7: three samples, same seed, same length, different temperatures
    model.load_state_dict(torch.load(OUT / "best.pt", map_location=DEVICE))
    rng = np.random.default_rng(SEED)
    corpus_words = set(re.findall(r"[a-z]+", text.lower()))
    lines = [f"Seed ({MAXLEN} chars): {seed!r}\n"]
    stats["samples"] = {}
    for t in TEMPERATURES:
        g = generate(model, seed, t, char_indices, indices_char, rng)
        lines.append(f"===== temperature {t} =====\n{seed}{g}\n")
        stats["samples"][str(t)] = word_stats(g, corpus_words)
        print(lines[-1])
        print(stats["samples"][str(t)])
    (OUT / "samples.txt").write_text("\n".join(lines))
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
