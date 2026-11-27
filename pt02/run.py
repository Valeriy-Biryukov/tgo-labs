#!/usr/bin/env python3
"""pt02: обучение небольшого decoder-only Transformer на «Войне и мире».

Запуск из любой папки:
    python pt02/run.py
    python pt02/run.py --fast
"""
import argparse
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS_PATH = HERE / "corpus.txt"
BPE_PATH = HERE.parent / "pt01" / "artifacts" / "bpe.json"
CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/"
    "word2vec-russian-novels/master/books_before/WarAndPeace.txt"
)
WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
EOW = "</w>"
SEED = 42


def load_text(path: Path) -> str:
    """Читает локальный корпус или скачивает его по ссылке из задания."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Скачиваю корпус: {CORPUS_URL}")
        try:
            with urllib.request.urlopen(CORPUS_URL, timeout=60) as response:
                path.write_bytes(response.read())
        except Exception as exc:
            sys.exit(
                f"Не удалось скачать корпус ({exc}). "
                f"Положите текст вручную в {path}."
            )

    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def tokenize_words(text: str) -> list[str]:
    """Нижний регистр, ё→е; знаки препинания не включаются в поток."""
    return WORD_RE.findall(text.lower().replace("ё", "е"))


def load_bpe(path: Path, fast: bool) -> list[tuple[str, str]]:
    """Загружает ранжированные слияния из первой лабораторной."""
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден файл BPE: {path}. Сначала выполните pt01/run.py."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    merges = data["merges"]
    limit = 200 if fast else 1500
    if len(merges) < limit:
        raise ValueError(
            f"В {path} найдено только {len(merges)} слияний, требуется {limit}."
        )
    return [tuple(pair) for pair in merges[:limit]]


def merge_symbols(symbols: list[str], left: str, right: str) -> list[str]:
    """Сливает все неперекрывающиеся вхождения пары слева направо."""
    merged = []
    i = 0
    joined = left + right
    while i < len(symbols):
        if (
            i + 1 < len(symbols)
            and symbols[i] == left
            and symbols[i + 1] == right
        ):
            merged.append(joined)
            i += 2
        else:
            merged.append(symbols[i])
            i += 1
    return merged


def apply_bpe(word: str, ranks: dict[tuple[str, str], int]) -> list[str]:
    """Применяет BPE: на каждом шаге выбирает доступную пару с лучшим рангом."""
    symbols = list(word) + [EOW]
    while len(symbols) > 1:
        candidates = [
            (ranks[pair], pair)
            for pair in zip(symbols, symbols[1:])
            if pair in ranks
        ]
        if not candidates:
            break
        _, (left, right) = min(candidates)
        symbols = merge_symbols(symbols, left, right)
    return symbols


def prepare_data(
    words: list[str], merges: list[tuple[str, str]]
) -> tuple[list[int], list[int], dict[str, int]]:
    """Делит слова 90/10 и кодирует их одним потоком BPE-id."""
    split_at = int(len(words) * 0.9)
    train_words = words[:split_at]
    val_words = words[split_at:]

    ranks = {pair: rank for rank, pair in enumerate(merges)}
    encoded_cache = {word: apply_bpe(word, ranks) for word in set(words)}

    alphabet = {char for word in words for char in word} | {EOW}
    vocabulary = alphabet | {left + right for left, right in merges}
    token_to_id = {token: idx for idx, token in enumerate(sorted(vocabulary))}

    def encode(part: list[str]) -> list[int]:
        return [
            token_to_id[token]
            for word in part
            for token in encoded_cache[word]
        ]

    train_ids = encode(train_words)
    val_ids = encode(val_words)
    return train_ids, val_ids, token_to_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    parser.add_argument("--bpe", type=Path, default=BPE_PATH)
    args = parser.parse_args()

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    words = tokenize_words(load_text(args.corpus))
    if len(words) < 2:
        sys.exit("В корпусе недостаточно слов для обучения.")

    merges = load_bpe(args.bpe, args.fast)
    train_ids, val_ids, token_to_id = prepare_data(words, merges)

    print(f"Слов в корпусе: {len(words):,}")
    print(f"Слов обучения: {int(len(words) * 0.9):,}")
    print(f"Слов проверки: {len(words) - int(len(words) * 0.9):,}")
    print(f"BPE-слияний: {len(merges)}")
    print(f"Размер словаря: {len(token_to_id):,}")
    print(f"Токенов обучения: {len(train_ids):,}")
    print(f"Токенов проверки: {len(val_ids):,}")
    print("Подготовка данных завершена. Следующий этап — модель Transformer.")


if __name__ == "__main__":
    main()
