#!/usr/bin/env python3
"""Собирает корпус рассказов А. И. Куприна из открытого текстового каталога Lib.ru.

Результат: JSONL, одна запись на одно произведение:
{"title": "...", "text": "полный текст произведения"}

Скрипт не изменяет исходные файлы и не сохраняет скачанные тексты отдельно.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path

BASE = "https://lib.ru/LITRA/KUPRIN/"

# Отдельные произведения, перечисленные в каталоге Lib.ru.
# Не включаем крупные романы/сборники, чтобы не смешивать разные тексты.
WORKS = [
    ("Куст сирени", "lilacbsh.txt"),
    ("Чудесный доктор", "doctor.txt"),
    ("Белый пудель", "whpoodle.txt"),
    ("Слон", "elephant.txt"),
    ("Изумруд", "emerald.txt"),
    ("Конокрады", "hrsthief.txt"),
    ("Дознание", "inquiry.txt"),
    ("Ночлег", "nghtlodg.txt"),
    ("Тапер", "pianist.txt"),
    ("Пиратка", "pirate.txt"),
    ("Святая ложь", "saintlie.txt"),
    ("Телеграфист", "telegrph.txt"),
    ("Ю-ю", "yu-yu.txt"),
    ("Гамбринус", "gambrinus.txt"),
    ("Синяя звезда", "bluestar.txt"),
    ("Анафема", "anathema.txt"),
    ("Блондель", "blondel.txt"),
    ("Allez!", "allez.txt"),
    ("Сапсан", "r_sapsan.txt"),
]

def decode_text(raw: bytes) -> str:
    # Для старых русскоязычных страниц Lib.ru обычно используется KOI8-R.
    candidates = ("koi8-r", "cp1251", "utf-8")
    decoded = []
    for enc in candidates:
        try:
            value = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        bad = value.count("\ufffd")
        cyr = sum("А" <= ch.upper() <= "Я" or ch == "Ё" for ch in value)
        decoded.append((bad, -cyr, value))
    if not decoded:
        return raw.decode("utf-8", errors="replace")
    decoded.sort(key=lambda x: (x[0], x[1]))
    return decoded[0][2]

def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\xa0", " ")
    # Удаляем технические строки Lib.ru, не затрагивая литературные абзацы.
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            lines.append("")
            continue
        if re.match(r"^(?:OCR|Оцифровка|Источник:|http://|https://)", s, re.I):
            continue
        if s in {"***", "* * *", "====", "----"}:
            continue
        lines.append(line.rstrip())
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def main():
    out = Path("data/kuprin.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    failed = []

    for title, filename in WORKS:
        url = BASE + filename
        print(f"Загружаю: {title} ({filename})", flush=True)
        request = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0 (compatible; educational corpus builder)"}
        )
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                raw = response.read()
            text = clean_text(decode_text(raw))
            if len(text) < 1000:
                failed.append((title, f"слишком короткий текст: {len(text)} символов"))
                continue
            records.append({"title": title, "text": text})
            print(f"  OK: {len(text):,} символов")
        except Exception as exc:
            failed.append((title, str(exc)))
        time.sleep(0.4)

    if not records:
        raise SystemExit("Не удалось загрузить ни одного произведения. Проверьте доступ Colab к lib.ru.")

    # Записываем только после завершения загрузки: исходные данные не затрагиваются.
    with out.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    total_chars = sum(len(x["text"]) for x in records)
    print("\nГОТОВО")
    print(f"Файл: {out}")
    print(f"Произведений загружено: {len(records)} из {len(WORKS)}")
    print(f"Всего символов: {total_chars:,}")
    print("\nСостав корпуса:")
    for item in records:
        print(f"- {item['title']}: {len(item['text']):,} символов")
    if failed:
        print("\nНе удалось загрузить:")
        for title, reason in failed:
            print(f"- {title}: {reason}")
    print("\nВажно: каждая строка — отдельное оригинальное произведение, не пересказ.")

if __name__ == "__main__":
    main()
