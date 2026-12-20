# LoRA: Даниил Хармс и Александр Куприн

В проекте я сравниваю базовую модель `Qwen/Qwen2.5-1.5B-Instruct` и два отдельных LoRA-адаптера: на корпусе Даниила Хармса и на корпусе Александра Куприна. Полные веса базовой модели не дообучаются и не сохраняются. Все создаваемые файлы находятся внутри папок `data/` и `output/`; исходные файлы и исходный диск не изменяются.

## Состав проекта

- `scripts/prepare_data.py` — загрузка и подготовка корпуса Хармса.
- `scripts/prepare_kuprin.py` — загрузка и подготовка корпуса Куприна.
- `scripts/train_lora.py` — обучение одного адаптера на JSONL.
- `scripts/generate.py` — три сравнимые генерации: база, Хармс, Куприн.
- `report.md` — описание эксперимента и его фактического статуса.
- `generations.template.md` — структура файла генераций.

## Установка

```bash
pip install -r requirements.txt
```

Для запуска на GPU рекомендуется среда Google Colab. Скрипты используют обычную точность FP16/BF16; это LoRA, не 4-bit QLoRA.

## Подготовка корпусов

```bash
python scripts/prepare_data.py --out data/harms.jsonl
python scripts/prepare_kuprin.py
```

Оба скрипта создают UTF-8 JSONL: одна запись содержит `title` и полный текст в поле `text`. Минимальная длина записи — 200 символов. Состав и объём корпуса определяются реально доступными источниками в момент запуска; скрипты печатают итоговое количество текстов и символов. Тексты произведений в репозиторий не включаются.

## Обучение

Гиперпараметры для обоих запусков одинаковы; меняется только корпус:

```bash
python scripts/train_lora.py --data data/harms.jsonl --out output/harms --epochs 3 --max-length 768 --seed 42
python scripts/train_lora.py --data data/kuprin.jsonl --out output/kuprin --epochs 3 --max-length 768 --seed 42
```

Используются `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, модули `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, batch size 1, gradient accumulation 8, effective batch 8, AdamW и learning rate `2e-4`. Loss считается по ответу; токены пользовательского промпта маскируются. Сохраняются только веса адаптера и токенизатор.

## Генерация

```bash
python scripts/generate.py --harms output/harms --kuprin output/kuprin --out generations.md --temperature 0.8 --max-new-tokens 400 --seed 42
```

Один бытовой промпт и одинаковые параметры применяются ко всем трём вариантам. Скрипт создаёт `generations.md` с фактическими ответами модели.

## Проверка синтаксиса

```bash
python -m py_compile scripts/prepare_data.py scripts/prepare_kuprin.py scripts/train_lora.py scripts/generate.py
```
