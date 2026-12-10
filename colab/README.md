# Dory Hopfield — стартовий комплект для Colab

## Готові файли

- ../DORY_COLAB_PREFLIGHT.ipynb — ноутбук для двоетапного preflight без ручного написання коду в Colab.
- config.json — ліміти бюджету (200 CCU, 40 резерв, 160 стеля) й початкові цілі.
- requirements-preflight.txt — залежності перевірки (`transformers>=5.24.0` для `dory`); PyTorch не перевстановлюється.
- dory_hopfield.py — винесена зі специфікації PyTorch-реалізація (`HopfieldResamplerProjector`, `hopfield_refine`, `assemble_dual_channel_batch`, `chunked_ce_and_kd_loss`).
- schemas/triplet.schema.json — JSON Schema для навчальних triplets.
- scripts/validate_triplets.py — локальна перевірка JSONL перед завантаженням на Drive.
- scripts/forecast_ccu.py — перевірка бюджету перед Phase 1 / Phase 2 за виміряним `tok/s` і ставкою CCU/год.
- tests/test_dory_hopfield.py — локальні CPU-тести без витрат CCU.
- ../DORY_HOPFIELD_ARCHITECTURE_SPEC.md — повна архітектурна специфікація.

## Підготовка

1. Відкрий сторінку моделі Dory на Hugging Face, прийми умови, якщо сайт цього вимагає, і створи access token.
2. У Colab додай token як Secret з назвою HF_TOKEN та дозволь ноутбуку його читати. Не вставляй token у клітинку.
3. Завантаж `DORY_COLAB_PREFLIGHT.ipynb` у Colab. Обери **CPU runtime**, запусти всі клітинки, введи `1`, поточний баланс і ставку з **Resources**. Checkpoint буде на Drive; потрібно щонайменше 10 GiB вільного місця.
4. Від'єднай runtime. Зміни тип на L4 або A100, знову відкрий ноутбук, запусти клітинки, введи 2, баланс і ставку. T4 не проходить BF16.
5. Переглянь MyDrive/DoryHopfield/preflight_report.json. Preflight має стелю 8 CCU, резерв — 40, загальні витрати — не більш як 160 із 200.

У Colab вводяться лише прості числа та номер етапу; код писати не потрібно. Ставки змінюються, а перевірка не може від'єднати runtime при зміні ставки. Стеж за Resources і від'єднай runtime після завершення.

## Результат перевірки

Етап 1 перевіряє місце на Drive, завантаження checkpoint, підтримку `dory` у `transformers` та українську токенізацію. Етап 2 перевіряє BF16 GPU з щонайменше 20 GiB, різницю logits для `input_ids` та `inputs_embeds` (Gate 1, поріг менше 1e-3), відхилення норми `embed_tokens` і коротку greedy генерацію.

Після preflight перед запуском навчання перерахуй ліміт через:
`python colab/scripts/forecast_ccu.py --available-ccu <баланс> --rate <CCU/год> --tok-per-sec <виміряні_tok_s>`

## Посилання

- Colab FAQ: https://research.google.com/colaboratory/faq.html
- Transformers Dory: https://huggingface.co/docs/transformers/main/model_doc/dory
- NeMo AutoModel Dory: https://docs.nvidia.com/nemo/automodel/model-coverage/large-language-models/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16
