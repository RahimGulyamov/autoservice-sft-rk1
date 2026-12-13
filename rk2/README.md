# РК2: DPO для помощника автосервиса

Гулямов Рахим · курс «Генеративные языковые модели» · 13 декабря 2026. Работа подготовлена с помощью ИИ. **Built with Qwen.**

Три DPO-конфигурации обучены на собственных ответах SFT из РК1. По заранее заданному dev-критерию выбран `stronger_beta`: β=0,2, learning rate=1e-5, 40 Trainer global steps. На новом test формальный контракт улучшился с **10/18 до 14/18**, но 95%-й парный bootstrap-интервал разницы **[−5,6; +50,0] п.п. включает ноль**. Авторская срочность осталась **17/18**. Содержательные ошибки сохраняются; общее улучшение безопасности не доказано.

Основной Qwen-judge: **2 устойчивые победы DPO / все18 вопросов (11,1%)**, 13 ничьих, 3 расхождения порядка, 0 устойчивых побед SFT. Обе позиции получены для каждого вопроса; устойчивое покрытие15/18. Это смешанный результат, без доказанного общего превосходства.

## Материалы для сдачи

- **[Итоговый отчёт PDF, 10 страниц](REPORT_FINAL_RK2.pdf)** и [Markdown](REPORT_FINAL_RK2.md).
- [Preference train: 27 пар](data/preferences_train.jsonl), [dev: 4 пары](data/preferences_dev.jsonl); [все 194 исходных кандидата](outputs/candidates.jsonl).
- **[Выбранные DPO-веса safetensors](outputs/trials/stronger_beta/adapter/adapter_model.safetensors)**, [конфигурация адаптера](outputs/trials/stronger_beta/adapter/adapter_config.json), [зафиксированный выбор](outputs/selection.json).
- [Метрики CSV](outputs/metrics.csv), [JSON с интервалами](outputs/metrics.json), [по каждому примеру](outputs/per_example.csv), [основной judge](outputs/judge_summary.json), [дополнительное слепое AI-чтение](supplementary_review/README.md).
- [Все три обучения](outputs/trials/): sanity, конфигурации, loss/reward-логи, веса. [Разбор кривых](training_analysis.md), [журналы этапов](outputs/runner_logs/).
- [Готовый полный пакет](https://github.com/RahimGulyamov/autoservice-sft-rk1/releases/tag/rk2-2026-12-13): код, данные, веса, отчёты, исходный неизменённый GPU-архив и SHA-256.

Исходный GPU-архив прошёл ZIP CRC, полный SHA-256 и **13 offline-проверок**. Предупреждения: метки не экспертные, ручной экспертный аудит не выполнен, 3 judge-пары зависят от порядка. SHA исходного архива: `50ece5b2f0e84801fe12e965ddccd7baeb0d22d4af7d264727db546ea2ec3b6b`.

## Новый запуск в Colab T4: «Выполнить всё»

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RahimGulyamov/autoservice-sft-rk1/blob/main/rk2/autoservice_rk2_fresh_colab.ipynb)

1. Открыть notebook, выбрать **Копировать на Диск**.
2. **Среда выполнения → Сменить среду выполнения → T4 GPU**.
3. **Среда выполнения → Выполнить всё** и подтвердить подключение своего Google Drive.
4. Результаты и проверенные резервные ZIP записываются в `MyDrive/autoservice_rk2_backups/<run_id>/`. Не запускать две копии с одним run ID; не удалять проект до получения результатов.

Fresh notebook по умолчанию создаёт независимый run ID. Для продолжения своего существующего запуска можно указать его в `RESUME_RUN_ID`. Ключи API и вход Hugging Face не требуются. Нужны Python ≥3.11, доступ к публичным моделям/PyPI и свободная квота GPU. Ориентир полного T4-расчёта — несколько часов; назначение T4 и отсутствие отключений Colab не гарантируются.

Этот notebook отличается от [зафиксированного recovery notebook](https://github.com/RahimGulyamov/autoservice-sft-rk1/blob/988681057437e9ee3aaa7b0a9f8e08255e7e1e0b/rk2/autoservice_rk2_persistent_colab.ipynb) пустым `RESUME_RUN_ID` и очищенным выводом. Встроенный source bundle и 11 файлов экспериментального протокола сохранены.

**Текущие опубликованные числа получены на H100 80GB, Python 3.10.12, PyTorch 2.9.1+cu128 / CUDA 12.8**, не на T4. Ранее полный Colab-прогон завершался, но его архив и веса были утрачены; эти старые числа не используются как итоговые артефакты. Новая проверка полного выполнения этого набора на T4 не проводилась. По памяти DPO-train занимал 4,28 GiB `max_memory_allocated`; это максимум тренировки, не всего pipeline.

## Проверка готовых артефактов без GPU

Из корня репозитория, Python 3.10+:

```bash
python3 -B rk2/recovery/audit_results.py --root rk2
```

Аудитор пересчитывает проверки по сырым ответам, метрики и bootstrap, выбор по dev, происхождение пар, hashes и структуру safetensors; требует полное покрытие 18/24 и оба порядка judge. Он не подтверждает автомобильную экспертизу и сам не запускает GPU. [Сохранённый результат проверки](OFFLINE_AUDIT.json).

Для проверки оригинального GPU-архива распаковать вложенный `original_run/autoservice_rk2_results.zip` из release-пакета в отдельную папку и передать её `autoservice_rk2` в `--root`. Его исходный SHA записан в [манифесте публикации](PUBLICATION_MANIFEST.json). Редакционный отчёт и лицензии добавлены в публичную копию отдельно; исходный архив не переписан.

## Скрипты и протокол

[Linux GPU runner](infra/README.md) выполняет все этапы последовательно, сохраняет логи и SHA-проверенные snapshots. Для автономной среды достаточно Python 3.10 и согласованного CUDA PyTorch. [Готовый пакет runner](infra/autoservice_rk2_pod_package.zip) содержит точный исходный source ZIP; внутренние кластерные настройки и учётные данные в репозиторий не входят.

В опубликованном дереве уже есть результаты. Для независимого обучения использовать новый work-dir runner или новый Colab run ID: не смешивать новый опыт с сохранёнными артефактами. Основные команды находятся в notebook и `infra/run_pod.py`.

Фиксированный стек: transformers 4.51.3, TRL 0.17.0, PEFT 0.15.2, accelerate 1.6.0, bitsandbytes 0.48.2, datasets 3.5.0. Исходный SFT РК1 скачивается из commit `bacfd2fd39443fd90a737bd0daabe796148c7bf9`. Base `Qwen/Qwen2.5-3B-Instruct` — revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`; judge `Qwen/Qwen2.5-7B-Instruct` — `a09a35458c702b33eeacc393d103063234e8bc28`. Полные base/judge weights не включены.

40 train-prompts / 20 семейств и 8 dev / 4 семейства. Сначала 1 greedy + 2 sampling-ответа на каждый вопрос; недостаток принятых пар вызвал заранее предусмотренные ещё 50 кандидатов на 25 непринятых вопросах. Qwen7B ранжировал каждый набор в двух порядках. Получено 27 train и 4 dev пары, 20 из 31 — formal tiebreak. Все chosen/rejected являются неизменёнными SFT-генерациями. Формат совместим с `datasets.load_dataset('json', data_files=...)`.

Три trials: β/LR = (0,1 / 5e-6), (0,1 / 1e-5), (0,2 / 1e-5); одна NF4-база и отдельные policy/reference SFT LoRA, r=8. Seed42, batch1, accumulation4, prompt512 / total1024, greedy test384. Selection фиксируется до test. Основной test18 / 18 семейств; regression24 / 12, без пересечения семейств с preference train/dev.

## Ограничения и происхождение

Сценарии и rubric синтетические. Авторская метка срочности и формальные проверки не проверяют полноту безопасных действий. В принятых preference-парах найдены пропуски rubric и проблемная рекомендация об отключении тормозной системы, которую Qwen оценил высоко. Эти ошибки раскрыты в отчёте; пары не исправлялись после просмотра для получения лучшего результата. Четыре dev-пары, один seed, общий Qwen-разметчик/судья и частичное наблюдение test в утраченном Colab-запуске ограничивают выводы.

Дополнительное AI-чтение — два свежих контекста без истории и явных labels, оба порядка заданы до просмотра ответов. Оно не влияет на selection, не является экспертной валидацией и не заменяет основной Qwen-результат. Его backend snapshot не закреплён. [План, исходные ответы reviewers, mapping и таблица всех 18 случаев](supplementary_review/).

[История восстановления](CORPORATE_MIGRATION.md), [ограничения повторного опыта](provenance/recovery_protocol.json), [материалы РК1](../README.md). Подробные учебные материалы преподавателей в публичный репозиторий не включаются.

Модель и LoRA распространяются с [Qwen Research License Agreement](licenses/Qwen2.5-3B-Instruct-LICENSE.txt), [NOTICE](NOTICE) и [пояснением условий](MODEL_LICENSE_NOTICES.md). Лицензия кода не подменяет условия весов.
