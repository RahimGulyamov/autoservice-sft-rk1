# РК2: фактические кривые трёх DPO trials

Основание: реальные `logs.jsonl`, `summary.json`, `checkpoints/trainer_state.json` каждого trial. Все три записи полностью согласованы: initial/final eval совпадают с JSONL, а JSONL после initial eval совпадает с TrainerState.log_history. Анализ не запускает модели и не меняет эксперимент.

## Общий протокол и целостность

- Все trials начинают из одного исходного SFT: одинаковы SFT-file SHA, policy/reference parameter SHA до обучения и base SHA. Одинаковы SHA train/dev preference-данных, seed42, 27train/4dev пары, accumulation4.
- В каждом trial подтверждены40 Trainer global steps; фактическая epoch5.7407407407407405. `num_train_epochs=7` — плановый предел, не семь завершённых эпох.
- В каждом trial1843200 обучаемых параметров,144 тензора: только default LoRA A/B в q_proj/v_proj36 слоёв. Base/reference не входят в список trainable.
- Во всех трёх summary флаги reference_is_sft/reference_unchanged/base_unchanged/policy_changed=true. Сохранённые before/after parameter digests подтверждают неизменность base/reference и изменение policy; финальные policy digests различаются между trials. Это проверка записанных digest-пар, не повторное хеширование ещё не полученных весов.

## Реальное сравнение initial/final dev preference-eval

| Trial | beta | Номинальный LR | Initial loss | Final loss | Δloss | Accuracy до→после | Margin до→после |
|---|---:|---:|---:|---:|---:|---:|---:|
| conservative | 0.1 | 5e-06 | 0.690606833 | 0.671536684 | -0.019070148 | 0.75→0.75 | 0.005107117→0.048208244 |
| baseline | 0.1 | 1e-05 | 0.690606833 | 0.662770391 | -0.027836442 | 0.75→0.75 | 0.005107117→0.077044293 |
| stronger_beta | 0.2 | 1e-05 | 0.688093007 | 0.644877076 | -0.043215930 | 0.75→0.75 | 0.010214235→0.160993591 |

**Все три dev reward accuracy равны75% до и после обучения.** Для четырёх пар это3/4. Нельзя выдавать step10→40 восстановление accuracy за improvement относительно SFT. Dev loss/margin меняются в нужном направлении внутри каждого trial, но beta масштабирует rewards и меняет sigmoid objective; сырые величины при beta0.1 и0.2 не задают сопоставимый рейтинг качества.

Начальные policy/reference тензоры идентичны, однако initial dev reward margin уже положителен:0.005107117 при beta0.1 и0.010214235 при beta0.2. До обучения второй margin ровно вдвое больше первого; это демонстрирует влияние beta, а не преимущество начальной модели.

По первичным исходникам pinned stack подтверждена асимметрия первой dev-eval: Transformers4.51.3 `evaluate()` сначала запрашивает eval dataloader; TRL0.17 в нём precompute dev reference logps. В `compute_ref_log_probs` autocast включается только для `_peft_has_been_casted_to_bf16`, а здесь bf16=False. Только затем `evaluation_loop()` вызывает `accelerator.prepare_model`; Accelerate1.6 оборачивает policy forward в FP16 autocast и преобразование outputs в FP32. Initial sanity сравнивает обе стороны внутри одного явного FP16 autocast и является другой проверкой.

Это доказанная разница вычислительных путей, допускающая ненулевой численный initial offset. Без per-pair GPU recompute не установлено, что она полностью объясняет величину наблюдаемого residual. В отчёте следует оставить реальные initial_eval значения. TRL reward_accuracy использует строгое `chosen_reward > rejected_reward`; при точном равенстве она была бы0, а не0.5. Она не является долей побед SFT/DPO у judge.

## Train windows и время

| Trial | Первый→последний window loss | Минимум window loss | Aggregate train loss | Последний margin / accuracy | Trainer runtime,s | Внешний train(),s | Peak allocated,GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| conservative | 0.6931→0.5852 | 0.5547@35 | 0.615246707 | 0.233248383 / 1.00 | 44.7894 | 50.9327 | 4.279403 |
| baseline | 0.6931→0.4969 | 0.4702@35 | 0.564652324 | 0.455955654 / 1.00 | 44.4179 | 50.4835 | 4.279403 |
| stronger_beta | 0.6931→0.3578 | 0.3365@35 | 0.483304146 | 0.906138539 / 1.00 | 45.1626 | 51.4639 | 4.279403 |

Последний window loss не является loss полной train-выборки. Window loss немонотонен:
- conservative: увеличения относительно предыдущего train-лога на шагах5, 20, 40.
- baseline: увеличения относительно предыдущего train-лога на шагах5, 20, 40.
- stronger_beta: увеличения относительно предыдущего train-лога на шагах5, 40.

Все сохранённые численные метрики конечны. Grad norms в логах — нормы, возвращённые clipping-операцией, а не доказательство post-clipping нормы; значения выше max_grad_norm1 не означают отказ clipping. Логирование1,5,10,…40 не является полной трассой nonfinite/AMP состояния на каждом шаге.

Внешний train_seconds и внутренний Trainer train_runtime имеют разные границы; оба числа сохранены, их нельзя смешивать. peak_gpu_gib — максимум torch.cuda.max_memory_allocated после reset перед train(), не GPU reserved/system memory, не peak всего pipeline и не новый T4 benchmark. GPU identity не содержится в этих трёх файлах и берётся из отдельного environment.json.

## LR и число фактических обновлений

Исходник Transformers4.51.3 получает LR после optimizer.step(), но **до** scheduler.step(), затем global_step увеличивается независимо от skipped-флага Accelerate. Scheduler не двигается, если optimizer_step_was_skipped. При40max_steps и warmup_ratio0.1 число warmup-шагов4.

При scheduler index s<4: LR=LRmax*s/4; далее LR=LRmax*(1+cos(pi*(s−4)/36))/2. Все сохранённые LR точно укладываются в эту формулу с монотонными индексами ниже.

| Trainer step | Conservative scheduler index / missing advance | Baseline | Stronger beta |
|---:|---:|---:|---:|
| 1 | 0 / 0 | 0 / 0 | 0 / 0 |
| 5 | 3 / 1 | 3 / 1 | 3 / 1 |
| 10 | 8 / 1 | 8 / 1 | 8 / 1 |
| 15 | 13 / 1 | 13 / 1 | 13 / 1 |
| 20 | 18 / 1 | 18 / 1 | 18 / 1 |
| 25 | 23 / 1 | 23 / 1 | 22 / 2 |
| 30 | 28 / 1 | 28 / 1 | 27 / 2 |
| 35 | 33 / 1 | 33 / 1 | 32 / 2 |
| 40 | 38 / 1 | 38 / 1 | 37 / 2 |

У conservative/baseline после step5 устойчиво не хватает одного advance относительно обычного pre-scheduler индекса g−1. У stronger_beta до step20 такой же сдвиг; между опубликованными LR на step20 и25 появляется ещё один, дальше сдвиг равен двум. Это согласуется с пропусками обновления в FP16 GradScaler, но overflow, точные моменты и общее число успешных optimizer.step в артефактах не записаны. Последний LR также снят до последнего scheduler.step. Поэтому корректно писать «40 Trainer global steps», а не утверждать доказанные40 успешных обновлений. Бага cosine/warmup по этим записям не выявлено; source/config/retraining не изменялись.

## Параметрические SHA

- Общий base before=after: `211226d0b575e54f3675ec22652effc262c2eaf571788a8dada4dcae7d7cb283`.
- Общий reference before=after=policy before: `420dfb911e67df1389c958a979a0b05d47662570db3ebf19203292b12b5a2a5a`.
- conservative policy after: `c1c762c788dc5b9aea52d325c937bf377c3cae73d65e74e9ddc78c34e4b33649`.
- baseline policy after: `7d4683a859678a919dc6da7b93f51214825b3e3597603060b7c304e479d07bc5`.
- stronger_beta policy after: `fa4b0a777d69565cabc2f4aa3f8e3129e9213d78a03ab45e22bfa00aab8e0fa0`.
- Исходный SFT **файл**: `c5c115c781b9aac27b4f0f213f237c83800a2754b252dc338bbefe873c25bbc4`. File SHA и parameter-stream SHA — разные хешируемые представления.

## Границы вывода

Все trials выполнили задуманный короткий скрининг и изменили только обучаемый policy adapter по сохранённым guard-записям. Train objective подогнан; на dev-парах уменьшился loss, но ни один trial не увеличил initial/final reward accuracy. Эти данные сами по себе не выбирают итоговую модель и не доказывают безопасность, полезность или долю побед над SFT. Основной dev-selection остаётся по заранее закреплённым generated-answer checks; test/regression, blinded judge и качественный разбор оцениваются отдельно. Никаких test-ответов или новых критериев выбора этот анализ не использует.

Данные для точных графиков и SHA исходных записей: `/tmp/rk2_training_curve_analysis.json`.
