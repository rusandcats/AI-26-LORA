#!/usr/bin/env python3
"""Подготовка корпуса Даниила Хармса из открытого текста Lib.ru.
Сохраняет JSONL в data/harms.jsonl; исходные файлы не изменяет.
"""
from __future__ import annotations
import argparse, json, re, subprocess
from html import unescape
from pathlib import Path

URL = "https://www.lib.ru/HARMS/harms.txt"
MIN_CHARS = 200

def decode(raw: bytes) -> str:
    # Для этой страницы Lib.ru используется KOI8-R.
    return raw.decode("koi8-r", errors="replace")

def clean(text: str) -> str:
    text = unescape(text).replace("\r", "\n").replace("\xa0", " ")
    text = re.sub(r"<script\\b.*?</script>|<style\\b.*?</style>", " ", text, flags=re.I|re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    lines=[]
    for line in text.splitlines():
        s=line.strip()
        if not s: lines.append(""); continue
        if re.match(r"^(?:http|www\\.|lib\\.ru|скачано|источник:)",s,re.I): continue
        lines.append(s)
    text="\n".join(lines)
    text=re.sub(r"[ \t]+", " ", text)
    text=re.sub(r"\n{3,}","\n\n",text)
    return text.strip()

def split_stories(text: str) -> list[dict[str,str]]:
    # Заголовки произведений на странице оформлены отдельными строками
    # прописными буквами; текст между заголовками становится отдельной записью.
    lines=text.splitlines(); records=[]; title=None; body=[]
    def flush():
        nonlocal title, body
        value="\n".join(body).strip()
        if title and len(value)>=MIN_CHARS:
            records.append({"title":title,"text":value})
        body=[]
    for line in lines:
        s=line.strip()
        is_heading=(len(s)>=3 and len(s)<=120 and any(c.isalpha() for c in s)
                    and s.upper()==s and not s.startswith(("http","www")))
        if is_heading:
            flush(); title=s
        elif title:
            body.append(line)
    flush()
    # Если разметка страницы не распознана, сохраняем страницу одним документом,
    # но не выдаём её за набор отдельных рассказов.
    if not records and len(text)>=MIN_CHARS:
        records=[{"title":"Текст Хармса (единый источник)","text":text}]
    return records

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=Path('data/harms.jsonl')); a=p.parse_args()
    raw=subprocess.run(['curl','-4','-fsSL','--retry','3','--max-time','180',URL],check=True,capture_output=True).stdout
    text=clean(decode(raw)); records=split_stories(text)
    if not records: raise SystemExit('После очистки не осталось текстов длиной от 200 символов.')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',encoding='utf-8') as f:
        for row in records: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(f'Хармс: {len(records)} текстов; {sum(len(x["text"]) for x in records)} символов -> {a.out}')
if __name__=='__main__': main()
