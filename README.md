# LLM-FineTuning-LoRA

Проект по дообучению языковой модели (LoRA) для ответов на вопросы по Python на русском языке.

**Модель:** [Vikhr-Qwen-2.5-0.5B-Instruct](https://huggingface.co/Vikhrmodels/Vikhr-Qwen-2.5-0.5b-Instruct) — русскоязычная версия Qwen-2.5-0.5B-Instruct, дообученная на датасете GrandMaster-PRO-MAX.

**Результат:** средняя оценка ответов выросла с **4.5/10** до **6.8/10** после оптимизации датасета и подбора гиперпараметров. Финальный LoRA-адаптер: `lora_model_qwen_v3/`.

---

## Что внутри

```text
.
├── fine_tuning/
│   ├── train.py          # обучение LoRA (CPU/GPU)
│   └── README.md
├── inference/
│   ├── chat.py           # интерактивный чат в терминале
│   └── README.md
├── lora_model_qwen_v3/   # финальный LoRA-адаптер (6.8/10)
├── example_dataset.json  # 34 примера: базовые темы Python + анти-примеры
├── requirements.txt
└── README.md
```

---

## Установка

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r .\requirements.txt
```

Для GPU (опционально, CUDA 12.8):

```powershell
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Проверка:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

---

## Быстрый старт: чат с готовым адаптером

```powershell
python .\inference\chat.py `
    --base_model "Vikhrmodels/Vikhr-Qwen-2.5-0.5B-Instruct" `
    --lora_model ".\lora_model_qwen_v3" `
    --system_prompt "Ты — Python-эксперт. Отвечай на русском, кратко, с примерами кода." `
    --max_length 192 `
    --temperature 0.3
```

> ⚠️ Запускать **из корня проекта** — путь `lora_model_qwen_v3` относительный.
>
> При первом запуске базовая модель (~1 ГБ) скачается автоматически в `models/`.

**Без LoRA** (только базовая модель):

```powershell
python .\inference\chat.py --base_model "Vikhrmodels/Vikhr-Qwen-2.5-0.5B-Instruct" --max_length 192 --temperature 0.3
```

---

## Обучение

### CPU (финальная конфигурация, ~5 минут)

```powershell
python .\fine_tuning\train.py `
    --model_name "Vikhrmodels/Vikhr-Qwen-2.5-0.5B-Instruct" `
    --dataset_path ".\example_dataset.json" `
    --output_dir ".\lora_model_qwen_v3" `
    --per_device_train_batch_size 1 `
    --gradient_accumulation_steps 1 `
    --max_length 256 `
    --num_train_epochs 5 `
    --learning_rate 1e-4 `
    --logging_steps 5 `
    --device cpu
```

### GPU (быстрее, с 4-bit quantization)

```powershell
python .\fine_tuning\train.py `
    --model_name "Vikhrmodels/Vikhr-Qwen-2.5-0.5B-Instruct" `
    --dataset_path ".\example_dataset.json" `
    --output_dir ".\lora_model_qwen_v3_gpu" `
    --use_4bit `
    --num_train_epochs 5 `
    --device cuda
```

**Примечания:**
- На CPU `--use_4bit` **не используйте** — скрипт сам отключит.
- На слабом железе уменьшайте `--per_device_train_batch_size` (минимум 1).
- `--max_length 256` — минимально достаточное (средняя длина примера — 134 токена; при 256 ничего не обрезается).
- `--num_train_epochs 5` — 160 шагов при 34 примерах.

---

## Датасет

`example_dataset.json` — **34 примера** по базовым темам Python:
- переменные, `if/else`, списки, кортежи, словари, строки, функции, циклы, классы, наследование, декораторы, lambda, list comprehensions, файлы, генераторы, `datetime`, `set`, `enumerate`, JSON, `*args/**kwargs`, `map/filter/reduce`, `with`, `zip`, `==` vs `is`, `__main__`, `__str__/__repr__`.
- **4 анти-примера** на типичные ошибки: KeyError vs None, `if` — не цикл, tuple не требует уникальности, `tuple.append()` → AttributeError.

**Поддерживаемые форматы** (`.json` и `.jsonl`):
- `{"text": "..."}`
- `{"instruction": "...", "output": "..."}`
- `{"prompt": "...", "completion": "..."}`
- `{"input": "...", "output": "..."}`

---

## Оценка качества

Тестовые вопросы:
1. Что такое переменная в Python?
2. Чем отличается список от кортежа (tuple)?
3. Что такое словарь (dict) и как получить значение по ключу?

| Конфигурация | Средняя оценка |
|---|---|
| До оптимизации (70 примеров, 1 эпоха, `max_length=64`) | **4.5/10** |
| После оптимизации (34 примера + анти-примеры, 5 эпох, `max_length=256`) | **6.8/10** |

**Что улучшилось:**
- Главное отличие list/tuple (mutable/immutable) — выучено.
- `KeyError` при отсутствии ключа — стабильно воспроизводится.
- Правила именования переменных (не с цифры, не ключевое слово) — выучены.

---

## Ограничения

- **0.5B — потолок ~7/10** на этом датасете. Дальнейшие итерации дают ±0.5, но не больше.
- Модель **нестабильна** в деталях: может путать `list`/`set`, выдумывать синтаксис (`my_dict[k1]` для «числового литерала»), обрываться на полуслове при малом `max_length`.
- Для **надёжного** чата рекомендуется модель **1.5B+** (Qwen2.5-1.5B-Instruct) — качество ~8.5–9/10 на CPU (~20 минут обучения).

---

## Полезные модели для экспериментов

| Модель | Параметры | Для чего |
|---|---|---|
| `Vikhrmodels/Vikhr-Qwen-2.5-0.5B-Instruct` | 0.5B | **Финальная** (русский, CPU) |
| `Qwen/Qwen2.5-1.5B-Instruct` | 1.5B | Следующий шаг (качество 8.5–9/10) |
| `sshleifer/tiny-gpt2` | 0.1B | Smoke-test (проверка, что скрипт работает) |
| `microsoft/DialoGPT-small` | 0.1B | Для экспериментов с диалогами (английский) |

---

## Лицензия

Модель Vikhr-Qwen-2.5-0.5B-Instruct распространяется по лицензии Apache 2.0 (см. карточку на Hugging Face).
