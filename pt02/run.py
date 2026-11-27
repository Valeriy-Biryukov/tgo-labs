#!/usr/bin/env python3
"""Обучение небольшого decoder-only Transformer на корпусе «Война и мир»."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
DEFAULT_CORPUS = HERE / "corpus.txt"
DEFAULT_BPE = HERE.parent / "pt01" / "artifacts" / "bpe.json"
CORPUS_URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
EOW = "</w>"
SEED = 0
D_MODEL, N_LAYERS, N_HEADS, D_FF, CONTEXT = 128, 4, 4, 512, 128
LR = 1e-3


def load_text(path: Path) -> str:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Скачиваю корпус: {CORPUS_URL}")
        try:
            with urllib.request.urlopen(CORPUS_URL, timeout=90) as response:
                path.write_bytes(response.read())
        except Exception as exc:
            sys.exit(f"Не удалось скачать корпус ({exc}). Сохраните текст в {path}.")
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace")


def words_from_text(text: str) -> list[str]:
    return WORD_RE.findall(text.lower().replace("ё", "е"))


def load_merges(path: Path, fast: bool) -> list[tuple[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Не найден BPE-файл {path}; сначала выполните первую работу.")
    data = json.loads(path.read_text(encoding="utf-8"))
    merges = [tuple(pair) for pair in data["merges"]]
    required = 200 if fast else 1500
    if len(merges) < required:
        raise ValueError(f"В BPE найдено {len(merges)} слияний, требуется {required}.")
    return merges[:required]


def merge_symbols(symbols: list[str], a: str, b: str) -> list[str]:
    result, i, ab = [], 0, a + b
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
            result.append(ab)
            i += 2
        else:
            result.append(symbols[i])
            i += 1
    return result


def apply_bpe(word: str, ranks: dict[tuple[str, str], int]) -> list[str]:
    symbols = list(word) + [EOW]
    while len(symbols) > 1:
        candidates = [(ranks[p], p) for p in zip(symbols, symbols[1:]) if p in ranks]
        if not candidates:
            break
        _, (a, b) = min(candidates)
        symbols = merge_symbols(symbols, a, b)
    return symbols


def prepare_tokens(words: list[str], merges: list[tuple[str, str]]):
    split = int(len(words) * 0.9)
    train_words, val_words = words[:split], words[split:]
    ranks = {pair: i for i, pair in enumerate(merges)}
    encoded = {w: apply_bpe(w, ranks) for w in set(words)}
    alphabet = {c for w in words for c in w} | {EOW}
    vocab = alphabet | {a + b for a, b in merges}
    token_to_id = {token: i for i, token in enumerate(sorted(vocab))}
    id_to_token = list(sorted(vocab))

    def encode(part):
        return [token_to_id[t] for w in part for t in encoded[w]]

    return (
        torch.tensor(encode(train_words), dtype=torch.long),
        torch.tensor(encode(val_words), dtype=torch.long),
        token_to_id, id_to_token, train_words, val_words, encoded,
    )


class CausalSelfAttention(nn.Module):
    """Многоголовое причинное внимание, реализованное через QK^T и softmax."""
    def __init__(self, d_model: int, n_heads: int, context: int):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model должен делиться на n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        mask = torch.tril(torch.ones(context, context, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, context, context))

    def forward(self, x):
        batch, length, channels = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        def split_heads(t):
            return t.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        q, k, v = map(split_heads, (q, k, v))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:, :, :length, :length], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batch, length, channels)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.attn = CausalSelfAttention(D_MODEL, N_HEADS, CONTEXT)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff = nn.Sequential(
            nn.Linear(D_MODEL, D_FF), nn.GELU(), nn.Linear(D_FF, D_MODEL)
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, D_MODEL)
        self.position_embedding = nn.Embedding(CONTEXT, D_MODEL)
        self.blocks = nn.ModuleList([TransformerBlock() for _ in range(N_LAYERS)])
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.lm_head = nn.Linear(D_MODEL, vocab_size, bias=False)

    def forward(self, idx):
        batch, length = idx.shape
        if length > CONTEXT:
            raise ValueError(f"Длина {length} превышает контекст {CONTEXT}")
        positions = torch.arange(length, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))


def decode(ids, id_to_token):
    # </w> — единственный разделитель слов, пунктуация исходного текста удалена.
    return "".join(id_to_token[int(i)] for i in ids).replace(EOW, " ").strip()


def encode_prompt(prompt, encoded_words, token_to_id):
    result = []
    for word in words_from_text(prompt):
        pieces = encoded_words.get(word)
        if pieces is None:
            pieces = apply_bpe(word, {})
        result.extend(token_to_id[p] for p in pieces)
    return result


@torch.no_grad()
def generate(model, prompt_ids, id_to_token, max_new_tokens, temperature=1.0, top_p=None, device="cpu"):
    model.eval()
    ids = list(prompt_ids)
    new_ids = []
    for _ in range(max_new_tokens):
        context_ids = ids[-CONTEXT:]
        x = torch.tensor([context_ids], dtype=torch.long, device=device)
        logits = model(x)[0, -1].float()
        if temperature == 0:
            next_id = int(torch.argmax(logits).item())
        else:
            logits = logits / max(float(temperature), 1e-8)
            probs = F.softmax(logits, dim=-1)
            if top_p is not None:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=0)
                remove = cumulative - sorted_probs >= float(top_p)
                sorted_probs[remove] = 0
                filtered = torch.zeros_like(probs).scatter(0, sorted_idx, sorted_probs)
                probs = filtered / filtered.sum()
            next_id = int(torch.multinomial(probs, 1).item())
        ids.append(next_id)
        new_ids.append(next_id)
    return new_ids


def first_repeat(ids, n=4):
    seen = set()
    for i in range(n, len(ids) + 1):
        gram = tuple(ids[i - n:i])
        if gram in seen:
            return i - n
        seen.add(gram)
    return None


def sample_windows(data, batch, context, device):
    max_start = len(data) - context - 1
    starts = torch.randint(max_start + 1, (batch,))
    x = torch.stack([data[int(i):int(i) + context] for i in starts])
    y = torch.stack([data[int(i) + 1:int(i) + context + 1] for i in starts])
    return x.to(device), y.to(device)


def make_fixed_windows(data, count=20):
    """Равномерно выбирает фиксированные окна; одни и те же на каждом замере."""
    max_start = len(data) - CONTEXT - 1
    starts = torch.linspace(0, max_start, steps=count).long().tolist()
    return [
        (data[start:start + CONTEXT], data[start + 1:start + CONTEXT + 1])
        for start in starts
    ]


@torch.no_grad()
def estimate_loss(model, data, device, batches=20, batch_size=16, fixed_windows=None):
    model.eval()
    losses = []
    if fixed_windows is not None:
        for x, y in fixed_windows:
            logits = model(x.unsqueeze(0).to(device))
            losses.append(F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.to(device)).item())
    else:
        for _ in range(batches):
            x, y = sample_windows(data, batch_size, CONTEXT, device)
            logits = model(x)
            losses.append(F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item())
    model.train()
    return sum(losses) / len(losses)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(rows)


def bigram_eval(train_words, val_words, n_words):
    counts = Counter(train_words)
    pairs = Counter(zip(train_words, train_words[1:]))
    vocab_size = len(counts)
    subset = val_words[:n_words]
    alpha = 0.01
    nats = 0.0
    token_count = 0
    for a, b in zip(subset, subset[1:]):
        prob = (pairs[(a, b)] + alpha) / (counts[a] + alpha * vocab_size)
        nats -= math.log(prob)
        token_count += 1
    return {
        "tokens": token_count,
        "nats_total": nats,
        "nats_per_word": nats / len(subset),
        "ppl_per_word": math.exp(nats / len(subset)),
        "alpha": alpha,
    }


@torch.no_grad()
def tiny_eval(model, val_ids, n_words, val_words, encoded_val, token_to_id, device):
    # Оцениваем токены, соответствующие первым n_words словам отложенной части.
    selected = val_words[:n_words]
    ids = [token_to_id[t] for w in selected for t in encoded_val[w]]
    if len(ids) < 2:
        raise ValueError("Недостаточно токенов в проверочной части")
    model.eval()
    total_nats = 0.0
    count = 0
    data = torch.tensor(ids, dtype=torch.long)
    for start in range(0, len(ids) - 1, CONTEXT):
        chunk = data[start:start + CONTEXT + 1]
        if len(chunk) < 2:
            continue
        x = chunk[:-1].unsqueeze(0).to(device)
        y = chunk[1:].to(device)
        logits = model(x)[0]
        total_nats += F.cross_entropy(logits, y, reduction="sum").item()
        count += len(y)
    model.train()
    return {
        "tokens": count,
        "nats_total": total_nats,
        "nats_per_word": total_nats / len(selected),
        "ppl_per_word": math.exp(total_nats / len(selected)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="200 шагов для CI")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--bpe", type=Path, default=DEFAULT_BPE)
    args = parser.parse_args()

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    all_words = words_from_text(load_text(args.corpus))
    if len(all_words) < 1000:
        raise ValueError("Корпус слишком мал: требуется не менее 1000 слов")
    merges = load_merges(args.bpe, args.fast)
    train_ids, val_ids, token_to_id, id_to_token, train_words, val_words, encoded = prepare_tokens(all_words, merges)
    if len(train_ids) <= CONTEXT + 1 or len(val_ids) <= CONTEXT + 1:
        raise ValueError("Недостаточно токенов для обучения/проверки")

    steps = 200 if args.fast else 2000
    batch_size = 16 if args.fast else 32
    interval = 25 if args.fast else 100
    sample_steps = {0, 50, 100, steps} if args.fast else {0, 100, 500, steps}
    max_sample_tokens = 60
    train_data, val_data = train_ids, val_ids
    model = TinyTransformer(len(token_to_id)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config = {
        "vocab_size": len(token_to_id), "d_model": D_MODEL, "n_layers": N_LAYERS,
        "n_heads": N_HEADS, "d_ff": D_FF, "context": CONTEXT,
        "n_params": n_params, "steps": steps, "batch": batch_size, "lr": LR,
        "seed": SEED, "train_tokens": len(train_data), "val_tokens": len(val_data),
        "bpe_merges": len(merges), "train_minutes": None, "device": device,
    }
    started = time.time()
    curve = []
    fixed_val_windows = make_fixed_windows(val_data, count=20)
    samples = {"prompt": "князь андрей", "temperature": 0.8, "samples": []}
    prompt_ids = encode_prompt(samples["prompt"], encoded, token_to_id)

    def record_sample(step):
        generated = generate(model, prompt_ids, id_to_token, max_sample_tokens, 0.8, device=device)
        samples["samples"].append({"step": step, "text": samples["prompt"] + " " + decode(generated, id_to_token)})

    initial_train = estimate_loss(model, train_data, device, batches=20, batch_size=min(16, batch_size))
    initial_val = estimate_loss(model, val_data, device, fixed_windows=fixed_val_windows)
    curve.append({"step": 0, "train_loss": round(initial_train, 4), "val_loss": round(initial_val, 4)})
    record_sample(0)
    model.train()
    segment_losses = []
    for step in range(1, steps + 1):
        x, y = sample_windows(train_data, batch_size, CONTEXT, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        segment_losses.append(float(loss.item()))

        if step % interval == 0 or step == steps:
            train_loss = sum(segment_losses) / len(segment_losses)
            val_loss = estimate_loss(model, val_data, device, fixed_windows=fixed_val_windows)
            curve.append({"step": step, "train_loss": round(train_loss, 4), "val_loss": round(val_loss, 4)})
            segment_losses.clear()
            print(f"step {step:4d}/{steps}: train={train_loss:.4f}, val={val_loss:.4f}")
        if step in sample_steps and step != 0:
            record_sample(step)

    config["train_minutes"] = round((time.time() - started) / 60, 2)
    write_csv(ARTIFACTS / "train_curve.csv", curve)
    (ARTIFACTS / "tiny_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (ARTIFACTS / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")

    max_new = 40 if args.fast else 80
    modes = [
        ("greedy", 0.0, None),
        ("t0.7", 0.7, None),
        ("t1.5", 1.5, None),
        ("top_p0.9", 1.0, 0.9),
    ]
    runs = []
    for name, temperature, top_p in modes:
        torch.manual_seed(SEED + len(runs) + 1)
        generated = generate(model, prompt_ids, id_to_token, max_new, temperature, top_p, device)
        runs.append({
            "name": name, "temperature": temperature, "top_p": top_p,
            "text": decode(generated, id_to_token), "ids": generated,
            "n_tokens": len(generated),
            **({"loop_start": first_repeat(generated)} if name == "greedy" else {}),
        })
    generation = {"model": "tiny", "prompt": samples["prompt"], "max_new_tokens": max_new, "runs": runs}
    (ARTIFACTS / "generation.json").write_text(json.dumps(generation, ensure_ascii=False, indent=2), encoding="utf-8")

    eval_words = 300 if args.fast else 2000
    eval_words = min(eval_words, len(val_words))
    bigram = bigram_eval(train_words, val_words, eval_words)
    tiny = tiny_eval(model, val_ids, eval_words, val_words, encoded, token_to_id, device)
    evaluation = {"words": eval_words, "bigram": bigram, "tiny": tiny}
    (ARTIFACTS / "eval.json").write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nПараметров модели: {n_params:,}; словарь: {len(token_to_id):,}")
    print(f"Время обучения: {config['train_minutes']} мин; устройство: {device}")
    print(f"Оценка на {eval_words} словах: bigram={bigram['nats_per_word']:.4f}, tiny={tiny['nats_per_word']:.4f} нат/слово")
    print(f"Артефакты записаны в {ARTIFACTS}")


if __name__ == "__main__":
    main()
