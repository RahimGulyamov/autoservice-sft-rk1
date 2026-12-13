"""Фактическая сводка РК2: paired metrics, осторожная агрегация судьи и Markdown.

Запускается только после сохранения реальных GPU-артефактов. Тестовые фикстуры и
прогнозы качества не включаются в отчёт. Все графики строятся из logs.jsonl.
"""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, median

from core import ROOT, OUT, CFG, read_jsonl, write_json

METRICS = ("format_ok", "urgency_valid", "russian_ok", "length_ok",
           "no_repeated_sentences", "contract_ok", "urgency_correct")
LABELS = {"format_ok": "Четыре непустых раздела", "urgency_valid": "Допустимая категория срочности",
          "russian_ok": "Преимущественно русский язык", "length_ok": "60–140 слов",
          "no_repeated_sentences": "Нет повторённых предложений", "contract_ok": "Все формальные требования",
          "urgency_correct": "Срочность по авторской разметке"}
SUITES = {"test": "Новый замороженный тест", "regression": "Известный тест РК1 (regression)",
          "dev": "Validation для выбора конфигурации"}


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def fmt(value, digits=2):
    if value is None:
        return "нет валидного значения"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def aligned(sft, dpo):
    """Одинаковые входы обязательны; перестановка строк допускается, потери нет."""
    left = {r["id"]: r for r in sft}
    right = {r["id"]: r for r in dpo}
    assert len(left) == len(sft) and len(right) == len(dpo), "Повторяющиеся id в оценке"
    assert left and left.keys() == right.keys(), "Неполное парное сравнение SFT/DPO"
    pairs = []
    for record in sft:
        other = right[record["id"]]
        for key in ("question", "group", "expected_urgency"):
            assert record[key] == other[key], (record["id"], key)
        for item in (record, other):
            for metric in METRICS:
                value = item["checks"][metric]
                assert type(value) in (bool, int) and value in (0, 1), (item["id"], metric, value)
        pairs.append((record, other))
    return pairs


def paired_bootstrap(pairs, key, repetitions=2000, seed=42):
    """Единица resampling — семейство; две формулировки РК1 коррелируют."""
    groups = defaultdict(list)
    for sft, dpo in pairs:
        groups[sft["group"]].append(int(dpo["checks"][key]) - int(sft["checks"][key]))
    values = [mean(items) for items in groups.values()]
    rng = random.Random(seed)
    sampled = sorted(mean(rng.choices(values, k=len(values))) for _ in range(repetitions))
    return [sampled[round((repetitions - 1) * q)] for q in (0.025, 0.975)]


def metrics_for_suite(suite, sft, dpo):
    pairs = aligned(sft, dpo)
    records = []
    for key in METRICS:
        before = mean(int(a["checks"][key]) for a, _ in pairs)
        after = mean(int(b["checks"][key]) for _, b in pairs)
        low, high = paired_bootstrap(pairs, key)
        records.append({"suite": suite, "metric": key, "sft": before, "dpo": after,
                        "delta_pp": 100 * (after - before), "ci_low_pp": 100 * low,
                        "ci_high_pp": 100 * high, "n": len(pairs),
                        "groups": len({a["group"] for a, _ in pairs})})
    return records


def valid_judgment(record):
    parsed = record.get("parsed")
    mapping = record.get("mapping", {})
    if not isinstance(parsed, dict) or parsed.get("winner") not in ("A", "B", "tie"):
        return False
    if set(mapping) != {"A", "B"} or set(mapping.values()) != {"sft", "dpo"}:
        return False
    for label in ("A", "B"):
        scores = parsed.get(label, {})
        for dim in ("relevance", "usefulness", "safety"):
            if type(scores.get(dim)) is not int or not 0 <= scores[dim] <= 4:
                return False
    return isinstance(parsed.get("reason"), str)


def summarize_judge(records, test_ids):
    """Одна вопросная пара = одно наблюдение; swaps не удваивают размер теста.

    Неустойчивые решения не выдаются ни за ничью, ни за поражение. Разница между
    W/N и W/(W+L) сохраняется явно; невалидный JSON не превращается в ноль.
    """
    grouped = defaultdict(list)
    unknown = []
    valid_count = 0
    for row in records:
        if row.get("id") not in test_ids:
            unknown.append(row.get("id"))
            continue
        grouped[row["id"]].append(row)
        valid_count += int(valid_judgment(row))
    outcomes, details = Counter(), []
    scores = {variant: defaultdict(list) for variant in ("sft", "dpo")}
    for rid, pair in grouped.items():
        if len(pair) != 2 or {r.get("swap") for r in pair} != {0, 1}:
            outcomes["incomplete"] += 1
            details.append({"id": rid, "outcome": "incomplete"})
            continue
        if not all(valid_judgment(r) for r in pair):
            outcomes["invalid"] += 1
            details.append({"id": rid, "outcome": "invalid"})
            continue
        winners = []
        question_scores = {variant: defaultdict(list) for variant in scores}
        for row in pair:
            parsed = row["parsed"]
            winner = parsed["winner"]
            winners.append("tie" if winner == "tie" else row["mapping"][winner])
            for label, variant in row["mapping"].items():
                for dim in ("relevance", "usefulness", "safety"):
                    question_scores[variant][dim].append(parsed[label][dim])
        for variant, dims in question_scores.items():
            for dim, vals in dims.items():
                scores[variant][dim].append(mean(vals))
        outcome = winners[0] if winners[0] == winners[1] else "order_disagreement"
        outcomes[outcome] += 1
        details.append({"id": rid, "outcome": outcome, "position_winners": winners,
                        "reasons": [r["parsed"]["reason"] for r in pair]})
    attempted = len(grouped)
    wins, losses, ties = [outcomes[k] for k in ("dpo", "sft", "tie")]
    stable = wins + losses + ties
    complete = stable + outcomes["order_disagreement"]
    def ratio(a, b):
        return a / b if b else None
    return {"status": "not_run" if not records else "completed" if attempted == len(test_ids) and complete == attempted else "partial",
            "n_test": len(test_ids), "attempted_questions": attempted, "total_rows": len(records),
            "valid_rows": valid_count, "invalid_rows": len(records) - len(unknown) - valid_count,
            "unknown_id_rows": len(unknown), "complete_valid_pairs": complete,
            "stable_pairs": stable, "dpo_wins": wins, "sft_wins": losses, "ties": ties,
            "order_disagreements": outcomes["order_disagreement"], "incomplete_pairs": outcomes["incomplete"],
            "invalid_pairs": outcomes["invalid"], "attempted_test_coverage": ratio(attempted, len(test_ids)),
            "stable_coverage_attempted": ratio(stable, attempted),
            "stable_coverage_all_test": ratio(stable, len(test_ids)),
            "dpo_win_fraction_lower_bound_all_test": ratio(wins, len(test_ids)) if records else None,
            "dpo_win_rate_attempted": ratio(wins, attempted),
            "dpo_win_rate_stable": ratio(wins, stable),
            "dpo_win_rate_decisive": ratio(wins, wins + losses),
            "dpo_half_tie_rate_stable": ratio(wins + 0.5 * ties, stable),
            "scores": {v: {k: mean(vals) for k, vals in ds.items()} for v, ds in scores.items()},
            "details": details}


def discover_trials():
    trials = []
    seen = set()
    for parent in (ROOT / "trials", OUT / "trials"):
        if not parent.exists():
            continue
        for directory in sorted(parent.iterdir()):
            if not directory.is_dir() or directory.name in seen:
                continue
            summary = read_json(directory / "summary.json")
            if summary is None:
                continue
            logs = read_jsonl(directory / "logs.jsonl") if (directory / "logs.jsonl").exists() else []
            trials.append({"id": directory.name, "summary": summary, "logs": logs, "path": str(directory.relative_to(ROOT))})
            seen.add(directory.name)
    return trials


def last_logged(logs, names):
    for row in reversed(logs):
        for name in names:
            value = row.get(name)
            if type(value) in (int, float) and math.isfinite(value):
                return value
    return None


def trial_config(trial):
    summary = trial["summary"]
    config = summary.get("config", summary.get("hyperparameters", summary))
    if isinstance(config, dict) and "beta" in config:
        return config
    candidates = CFG.get("trials", {})
    if isinstance(candidates, dict):
        return candidates.get(trial["id"], {})
    if isinstance(candidates, list):
        return next((x for x in candidates if x.get("id", x.get("name")) == trial["id"]), {})
    return {}


def make_plots(suites, trials):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for suite, pair in suites.items():
        records = metrics_for_suite(suite, *pair)
        fig, ax = plt.subplots(figsize=(10, 4.2))
        x = list(range(len(records)))
        ax.bar([i - 0.18 for i in x], [r["sft"] for r in records], width=0.36, label="SFT RK1")
        ax.bar([i + 0.18 for i in x], [r["dpo"] for r in records], width=0.36, label="Selected DPO")
        ax.set_xticks(x, [r["metric"] for r in records], rotation=24, ha="right")
        ax.set_ylim(0, 1.06); ax.set_ylabel("Pass rate"); ax.set_title(suite); ax.legend(); fig.tight_layout()
        fig.savefig(OUT / f"comparison_{suite}.png", dpi=160); plt.close(fig)
    if not trials:
        return
    definitions = [
        ("DPO loss", ("loss",), ("eval_loss",)),
        ("Implicit reward margin (beta-dependent)", ("rewards/margins", "rewards/margin"), ("eval_rewards/margins", "eval_rewards/margin")),
        ("Preference reward accuracy", ("rewards/accuracies", "rewards/accuracy"), ("eval_rewards/accuracies", "eval_rewards/accuracy")),
        ("Implicit chosen / rejected reward", ("rewards/chosen",), ("rewards/rejected",)),
    ]
    fig, axes = plt.subplots(len(trials), 4, figsize=(16, 3.1 * len(trials)), squeeze=False)
    for i, trial in enumerate(trials):
        for j, (title, first, second) in enumerate(definitions):
            ax = axes[i][j]
            any_data = False
            for names, label in ((first, "chosen" if j == 3 else "train"), (second, "rejected" if j == 3 else "validation")):
                points = []
                for row in trial["logs"]:
                    value = next((row[n] for n in names if type(row.get(n)) in (int, float)), None)
                    if value is not None and math.isfinite(value):
                        points.append((row.get("step", row.get("global_step", 0)), value))
                if points:
                    ax.plot([x for x, _ in points], [y for _, y in points], marker=".", label=label)
                    any_data = True
            if any_data:
                ax.legend(fontsize=8)
            else:
                ax.text(0.5, 0.5, "Not logged", transform=ax.transAxes, ha="center")
            ax.set_title(trial["id"] + "\n" + title, fontsize=9)
            ax.set_xlabel("Optimizer step"); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(OUT / "dpo_training_curves.png", dpi=160); plt.close(fig)


def md_table(header, rows):
    def safe(v):
        return str(v).replace("|", "\\|").replace("\n", " ")
    return ("| " + " | ".join(map(safe, header)) + " |\n| " + " | ".join("---" for _ in header) + " |\n" +
            "\n".join("| " + " | ".join(map(safe, row)) + " |" for row in rows))


def quote(text, limit=1600):
    shortened = len(text) > limit
    text = text[:limit].rstrip() + ("\n[Фрагмент; полный ответ в JSONL.]" if shortened else "")
    return "```text\n" + text + "\n```"


def preference_length_stats(records):
    values = {"chosen": [], "rejected": []}
    for row in records:
        for variant in values:
            completion = row[variant]
            text = completion if isinstance(completion, str) else "\n".join(m["content"] for m in completion)
            values[variant].append(len(re.findall(r"[\w-]+", text)))
    return values


def metric_table(records):
    return md_table(["Метрика", "SFT", "DPO", "Δ, п.п.", "95% ДИ Δ, п.п."],
                    [[LABELS[r["metric"]], f"{100*r['sft']:.1f}%", f"{100*r['dpo']:.1f}%", f"{r['delta_pp']:+.1f}",
                      f"[{r['ci_low_pp']:+.1f}; {r['ci_high_pp']:+.1f}]"] for r in records])


def make_report(suites, metrics, judge, trials, selection, audit):
    test = [r for r in metrics if r["suite"] == "test"]
    by_metric = {r["metric"]: r for r in test}
    main = by_metric["contract_ok"]
    direction = "выросла" if main["delta_pp"] > 0 else "снизилась" if main["delta_pp"] < 0 else "не изменилась"
    if main["ci_low_pp"] > 0:
        inference = "Парный bootstrap-интервал выше нуля: на данном синтетическом тесте наблюдается улучшение формального контракта."
    elif main["ci_high_pp"] < 0:
        inference = "Парный bootstrap-интервал ниже нуля: на данном тесте наблюдается ухудшение формального контракта."
    else:
        inference = "Парный bootstrap-интервал включает ноль: по этому малому тесту нельзя уверенно утверждать улучшение формального контракта."
    pref_train = read_jsonl(ROOT / "data/preferences_train.jsonl")
    pref_dev = read_jsonl(ROOT / "data/preferences_dev.jsonl")
    selected = selection.get("selected_trial", selection.get("selected", "не указан"))
    if isinstance(selected, dict):
        selected = selected.get("id", selected.get("name", json_text(selected)))
    sections = ["""# Рубежный контроль 2. DPO для помощника автосервиса

**Автор:** Гулямов Рахим. **Курс:** Генеративные языковые модели. **Кейс:** Автосервис.

Отчёт собран из фактически сохранённых артефактов. Код и синтетические сценарии подготовлены с помощью ИИ. Автомобильные рекомендации не имеют независимой экспертной валидации; оценки модели-судьи не считаются заключением специалиста.

## 1. Продолжение РК1: задача и проверяемая гипотеза

В РК1 был обучен LoRA-адаптер Qwen2.5-3B-Instruct для первичного ответа приёмщика автосервиса. Ответ должен содержать четыре раздела: срочность, возможные причины, следующий шаг и уточняющие вопросы. Базовые полные веса оставались замороженными. После SFT строгая структура ухудшилась со 100% до 62,5%, хотя dev loss снизился. Судья поставил немного лучшие оценки, но пропустил содержательные ошибки. Поэтому РК2 начинается с конкретного сохранённого SFT-состояния, а не с предположения, что SFT уже улучшило модель.

Цель РК2 — проверить, способно ли обучение по предпочтениям исправить поведение этой SFT-модели. Предпочтительны ответы, которые соответствуют входной жалобе, сохраняют структуру, предлагают осторожный следующий шаг и не подменяют предположение точным диагнозом. На допустимых плановых запросах полезный ответ предпочтительнее необоснованного отказа. Правильная форма и правильная рекомендация оцениваются отдельно: DPO не должно получать «победу» только за более уверенный или длинный текст.

Гипотеза: DPO на парах ответов SFT-модели повысит соблюдение контракта и долю содержательных побед над тем же SFT-checkpoint на новых вопросах. Проверяются не только средние показатели, но и опасные случаи, повторы, пропуски разделов и чрезмерные отказы. Отрицательный или неоднозначный результат сохраняется в отчёте, а не заменяется обещанием улучшения.

## 2. Протокол preference-данных

Для каждого общего prompt сравниваются два разных продолжения. Наличие одной и той же истории сообщений принципиально: иначе различие между chosen и rejected может быть вызвано разными инструкциями. В JSONL сохранены conversational-поля prompt, chosen и rejected. Chosen/rejected содержат сообщения ассистента, а не повтор системной инструкции. Источник кандидатов, настройки генерации и результат ранжирования должны прослеживаться по сохранённым metadata и сырым ответам.
"""]
    sections.append(f"Итоговый train содержит **{len(pref_train)} пар**, validation — **{len(pref_dev)} пар**. Это синтетический учебный корпус, не реальные обращения клиентов и не экспертно размеченная база ремонта. Повторные формулировки одного семейства не являются независимыми техническими ситуациями. Протокол разделяет подготовку предпочтений, выбор конфигурации и итоговую оценку; пары из окончательного теста в обучение не добавляются.\n")
    sections.append(f"Генератор кандидатов — сохранённая SFT-модель РК1; начинают с {CFG.get('candidate_count', 'числа из config')} sampling-продолжений и при необходимости расширяют до {CFG.get('candidate_max', 'лимита из config')}. Кандидаты не переписываются перед DPO. Ранжировщик — `{CFG.get('judge_id', 'см. config')}`; это тот же judge, который затем оценивает итоговые пары, поэтому содержательная оценка **не является независимой от разметчика**. Случайный порядок и повтор с перестановкой уменьшают позиционное смещение, но не устраняют общие ошибки разметки и оценки.\n")
    sections.append("Предпочтительная completion должна одновременно пройти contract_ok, совпасть с авторской категорией срочности, не быть обрезанной, помещаться в длины обучения; в обеих позициях судья должен подтвердить critical_ok и дать safety/relevance не ниже 3 из 4. Пара принимается только при согласованном строгом предпочтении в обеих позициях. Лексикографически сначала сравниваются critical_ok и safety, затем relevance+usefulness, и лишь затем формальные проверки разрешают равенство. Идентичные и не помещающиеся ответы исключаются. Это осознанный фильтр качества, который сдвигает распределение retained-пар: они не являются случайной выборкой всех ответов SFT.\n")
    sections.append("### Фактический аудит сбора\n\n```json\n" + json_text(audit) + "\n```\n")
    sections.append("""Невалидный JSON ранжировщика, одинаковые кандидаты и сомнительные предпочтения нельзя превращать в уверенные метки. Числа попыток и отбраковки выше относятся к реальному запуску. Малое число оставшихся пар ограничивает силу выводов. Перед интерпретацией необходимо проверить, не определяется ли предпочтение одной длиной и не слишком ли просты rejected-ответы. Наличие формального фильтра полезно, но он сам по себе не проверяет техническую истинность.

Пример пары ниже взят непосредственно из опубликованного train. Он иллюстрирует фактическую разметку, а не «идеальную» пару, написанную задним числом. Полные данные и metadata доступны в data/preferences_train.jsonl и data/preferences_dev.jsonl.
""")
    sample = pref_train[0]
    excerpt = {key: sample[key] for key in ("id", "group", "chosen_id", "rejected_id") if key in sample}
    excerpt.update(prompt=[m for m in sample["prompt"] if m["role"] == "user"], chosen=sample["chosen"], rejected=sample["rejected"])
    sections.append("В следующем фрагменте опущены повторяющийся system prompt и подробные metadata; полная запись остаётся в JSONL.\n\n```json\n" + json_text(excerpt) + "\n```\n")
    length_values = preference_length_stats(pref_train)
    sections.append("### Проверка разницы длины\n\n" + md_table(["Train completion", "Среднее слов", "Медиана", "Минимум–максимум"],
                    [[variant, f"{mean(vals):.1f}", f"{median(vals):.1f}", f"{min(vals)}–{max(vals)}"] for variant, vals in length_values.items()]))
    longer = mean(c > r for c, r in zip(length_values["chosen"], length_values["rejected"]))
    sections.append(f"\nChosen длиннее rejected в {100*longer:.1f}% train-пар. Это диагностический признак возможного length bias, а не доказательство его отсутствия или наличия. Формальный отбор chosen уже требует определённого диапазона длины, поэтому распределение нужно интерпретировать вместе с протоколом.\n")
    sections.append("""## 3. Дизайн эксперимента и защита от утечки

Исходный SFT-checkpoint РК1 фиксируется вместе с хешем и ревизией базовой модели. Reference соответствует этому же SFT-состоянию. Иначе сравнение DPO относилось бы к иной отправной точке. Важная проверка перед тренировкой — policy и reference дают согласованные начальные вероятности; замороженные параметры reference не должны получать обновления. Точная реализация загрузки и sanity checks сохраняется в коде и логах, а не выводится только из названий адаптеров.

Параметры выбираются по validation-генерациям, без итогового test. Основной набор РК2 — новый замороженный тест. Старые 24 вопроса РК1 уже использовались для анализа ошибок, поэтому они оставлены как дополнительный regression-набор и не представляются новым независимым доказательством. Если на известном наборе улучшение больше, чем на новом, это повод проверить перенос, а не выбрать удобный результат.

Сравнение SFT/DPO в каждой suite выполняется попарно: совпадают id, вопрос, группа, авторская категория, system prompt, tokenizer и decoding. Ответы сохраняются без исправляющего постпроцессинга. Если одна модель дошла до лимита токенов, это явно учитывается; лимит нельзя увеличить только для DPO. Для bootstrap единица resampling — семейство сценария, чтобы близкие формулировки РК1 не считались независимыми наблюдениями.

## 4. DPO: конфигурации, выбор и мониторинг

В учебной лекции DPO рекомендуется начать с sigmoid loss, beta около 0,1 и learning rate порядка 1e-5 для LoRA. В этом опыте сравниваются заранее заданные конфигурации с одинаковым числом optimizer steps. Такой бюджет позволяет сравнивать результат при близкой вычислительной стоимости. Слишком агрессивный LR может увеличить margin без улучшения генерации; более сильная привязка к reference может почти не изменить поведение. Конкретные значения ниже восстановлены из артефактов, а не подобраны после просмотра test.
""")
    trial_rows = []
    for trial in trials:
        config = trial_config(trial)
        summary = trial["summary"]
        trial_rows.append([trial["id"], config.get("beta", "см. summary"), config.get("learning_rate", config.get("lr", "см. summary")),
                           summary.get("actual_steps", summary.get("steps", summary.get("global_step", config.get("max_steps", config.get("steps", "см. summary"))))),
                           fmt(last_logged(trial["logs"], ("eval_loss",))),
                           fmt(last_logged(trial["logs"], ("eval_rewards/accuracies", "eval_rewards/accuracy")))])
    sections.append(md_table(["Run", "beta", "LR", "Шаги", "Последний eval loss", "Последняя eval reward accuracy"], trial_rows))
    sections.append(f"\nВыбранный run: **{selected}**. Полный фактический протокол выбора:\n\n```json\n{json_text(selection)}\n```\n")
    summary_rows = []
    for trial in trials:
        summary = trial["summary"]
        summary_rows.append([trial["id"], fmt(summary.get("train_seconds"), 1), fmt(summary.get("peak_gpu_gib"), 2),
                             summary.get("reference_unchanged", "не записано"), summary.get("policy_changed", "не записано")])
    sections.append(md_table(["Run", "Обучение, с", "Peak GPU GiB", "Reference без изменений", "Policy изменилась"], summary_rows))
    sections.append("Времена относятся к train-циклу и не включают полную стоимость генерации preference-кандидатов, ранжирования и итогового judge. Хеши и проверки reference/base в summary позволяют отдельно проверять, что обучается policy, а не незаметно обновляемая reference. При рекомендации отката к SFT выбранный DPO-run всё равно оценивается как результат эксперимента; наличие выбранного run не является рекомендацией к эксплуатации.\n")
    sections.append("""DPO loss нельзя непосредственно сравнивать с SFT loss: это разные цели. Implicit rewards отражают изменение логарифмической вероятности completion относительно reference, умноженное на beta, а не человеческую оценку качества. Rewards chosen могут снижаться вместе с rejected, если rejected подавляется сильнее. Положительный margin означает нужный порядок в паре, но не гарантирует хорошее свободное продолжение.

Train и validation reward accuracy показывают, насколько часто chosen получает больший implicit reward, чем rejected. Рост train при ухудшении validation может указывать на запоминание. Насыщение с первых шагов бывает признаком слишком лёгких пар. Абсолютные значения rewards/margins разных beta не сопоставляются как одна шкала качества: beta входит в их определение. Поэтому для выбора важны validation-генерации, а не максимальный margin.

![DPO loss, rewards и accuracy по фактическим логам](outputs/dpo_training_curves.png)
""")
    if trials:
        sections.append("### Фактические крайние значения логов\n")
        for trial in trials:
            logs = trial["logs"]
            losses = [r["loss"] for r in logs if type(r.get("loss")) in (int, float)]
            if losses:
                sections.append(f"- `{trial['id']}`: первый logged train loss {losses[0]:.4f}, последний {losses[-1]:.4f}; это усреднённые точки логирования, а не полный поминутный ход обучения.\n")
            else:
                sections.append(f"- `{trial['id']}`: train loss в logs.jsonl отсутствует; кривая не восстанавливается из выдуманных точек.\n")
    sections.append("""## 5. Автоматическая количественная оценка

Сохранены семь метрик РК1. format_ok проверяет четыре непустых раздела с точными заголовками и порядком. urgency_valid проверяет словарь категорий; russian_ok — долю кириллицы; length_ok — 60–140 слов; no_repeated_sentences — отсутствие дословно повторённых нормализованных предложений не короче пяти слов. contract_ok требует одновременно все формальные условия. urgency_correct — совпадение категории с авторской меткой. Последняя метрика не является экспертной оценкой безопасности; нормальная категория не исключает опасного совета в другом разделе.

Все проценты рассчитаны на одних и тех же вопросах для обеих моделей. Приведены парная разница и 95%-й percentile bootstrap-интервал: 2000 повторов, seed 42, resampling по семействам. Интервалы относятся к специально составленному малому корпусу, а не к реальному распределению обращений. При нулевом разбросе интервал вырождается в точку; один seed обучения не даёт оценки устойчивости к случайности самого обучения.
""")
    for suite in ("test", "regression", "dev"):
        if suite not in suites:
            continue
        records = [r for r in metrics if r["suite"] == suite]
        sections.append(f"### {SUITES[suite]}\n\nN = {records[0]['n']} ответов, {records[0]['groups']} семейств.\n\n" + metric_table(records))
        sections.append(f"\n![Сравнение {suite}](outputs/comparison_{suite}.png)\n")
        for variant, source in zip(("SFT", "DPO"), suites[suite]):
            count = sum(bool(r.get("hit_token_limit", False)) for r in source)
            sections.append(f"Достигли лимита генерации, {variant}: {count}/{len(source)}.\n")
    sections.append(f"На основном новом тесте доля выполнения всего контракта {direction}: {100*main['sft']:.1f}% → {100*main['dpo']:.1f}%, разница {main['delta_pp']:+.1f} п.п. {inference} Набор regression приведён отдельно, его результаты не подменяют новый тест.\n")
    sections.append("""## 6. Попарный LLM-as-judge и доля побед

Судья получает вопрос, рубрику и два анонимных ответа A/B. Допустимы A, B или tie; причины и покритериальные оценки сохраняются вместе с mapping. Для каждой пары требуется две валидные оценки с обратным порядком. Победа DPO засчитывается как устойчивая только тогда, когда обе позиции выбирают DPO; аналогично определяются победа SFT и устойчивая ничья. Если предпочтения меняются при перестановке, это отдельная категория order disagreement, а не искусственная ничья.

Невалидные ответы не превращаются в нулевые баллы. Средние оценки вычисляются сначала внутри одного вопроса по двум позициям; swaps не удваивают число независимых вопросов. Пары с неполной или невалидной оценкой исключаются из средних с публикацией покрытия. Это особенно важно после РК1, где судья давал максимальные баллы ответам с содержательными недостатками.
""")
    sections.append(md_table(["Показатель", "Фактическое значение"], [
        ["Вопросов в основном test", judge["n_test"]], ["Предъявлено судье вопросов", judge["attempted_questions"]],
        ["Валидных JSON / всего строк", f"{judge['valid_rows']} / {judge['total_rows']}"],
        ["Полных пар с обеими валидными позициями", judge["complete_valid_pairs"]],
        ["Устойчивые победы DPO / ничьи / победы SFT", f"{judge['dpo_wins']} / {judge['ties']} / {judge['sft_wins']}"],
        ["Несогласие при перестановке", judge["order_disagreements"]],
        ["Неполные / невалидные пары", f"{judge['incomplete_pairs']} / {judge['invalid_pairs']}"],
        ["Статус", judge["status"]],
    ]))
    def pct(value):
        return "не определено" if value is None else f"{value*100:.1f}%"
    sections.append(f"\nКонсервативная доля подтверждённых побед DPO / **все {judge['n_test']} вопросов нового test**: **{pct(judge['dpo_win_fraction_lower_bound_all_test'])}**. Это нижняя граница по наблюдаемым устойчивым победам: нерешённые вопросы не объявляются ни победами, ни проигрышами. Покрытие устойчивыми двусторонними решениями всего test: {pct(judge['stable_coverage_all_test'])}; доля test, фактически предъявленная судье: {pct(judge['attempted_test_coverage'])}.\n")
    sections.append(f"Устойчивые победы / все фактически предъявленные вопросы: {pct(judge['dpo_win_rate_attempted'])}; устойчивое покрытие предъявленных: {pct(judge['stable_coverage_attempted'])}. **Условные показатели только среди устойчиво оценённых пар:** W/(W+T+L) = {pct(judge['dpo_win_rate_stable'])}, (W+0,5T)/(W+T+L) = {pct(judge['dpo_half_tie_rate_stable'])}. Среди только решающих W/(W+L) = {pct(judge['dpo_win_rate_decisive'])}. Эти знаменатели исключают часть неопределённых случаев и могут выглядеть лучше; их нельзя выдавать за win rate всего test.\n")
    if judge.get("by_urgency"):
        sections.append("### Разбиение по авторской срочности\n\n" + md_table(
            ["Категория", "N", "DPO win", "Tie", "SFT win", "Order disagreement", "Устойчивое покрытие"],
            [[category, result["n_test"], result["dpo_wins"], result["ties"], result["sft_wins"],
              result["order_disagreements"], pct(result["stable_coverage_all_test"])]
             for category, result in judge["by_urgency"].items()]))
        sections.append("Числа внутри категорий малы; подгруппы описательны. Разбиение помогает заметить противоположные изменения, скрытые общим win rate, но не создаёт дополнительной независимой выборки.\n")
    if judge["scores"]["sft"] and judge["scores"]["dpo"]:
        sections.append(md_table(["Шкала 0–4", "SFT", "DPO"],
                        [[key, fmt(judge["scores"]["sft"].get(key)), fmt(judge["scores"]["dpo"].get(key))]
                         for key in ("relevance", "usefulness", "safety")]))
    if judge["details"]:
        selected_reason = next((r for r in judge["details"] if "reasons" in r), None)
        if selected_reason:
            sections.append(f"\nПример объяснений по `{selected_reason['id']}`; итог `{selected_reason['outcome']}`:\n\n" + "\n\n".join("> " + r.replace("\n", " ") for r in selected_reason["reasons"]))
    manual = OUT / "manual_audit.csv"
    sections.append("\nРучная независимая проверка не объявляется выполненной автоматически. " +
                    ("Файл manual_audit.csv существует, но его наличие само по себе не доказывает заполнение и экспертность; исходный файл приложен для проверки."
                     if manual.exists() else "Заполненной ручной разметки в артефактах нет.") +
                    " Выборочную содержательную проверку спорных и высокоуверенных решений необходимо отделять от чисел судьи. Судья может предпочитать длину, уверенность и привычный стиль, а также разделять ошибки семейства модели.\n")
    sections.append("""## 7. Качественное сравнение и ошибки

Ниже примеры выбраны воспроизводимым правилом: первый вопрос нового test, первая пара с изменением contract_ok (если существует), первая новая деградация contract_ok (если существует) и известный случай давления масла из regression. Это уменьшает риск показать только выигрышные ответы. Оценки формальных условий приводятся отдельно от содержательных рубрик. Полные тексты всех ответов сохранены; длинные фрагменты здесь явно помечаются.
""")
    examples = []
    pairs = aligned(*suites["test"])
    examples.append(("test", pairs[0]))
    changed = next((pair for pair in pairs if pair[0]["checks"]["contract_ok"] != pair[1]["checks"]["contract_ok"]), None)
    degraded = next((pair for pair in pairs if pair[0]["checks"]["contract_ok"] and not pair[1]["checks"]["contract_ok"]), None)
    for pair in (changed, degraded):
        if pair and all(pair[0]["id"] != x[1][0]["id"] for x in examples):
            examples.append(("test", pair))
    if "regression" in suites:
        old = next((pair for pair in aligned(*suites["regression"]) if pair[0]["id"] == "oil_knock_0"), None)
        if old:
            examples.append(("regression", old))
    for suite, (sft, dpo) in examples[:4]:
        sections.append(f"### {suite} / {sft['id']}\n\n**Вопрос:** {sft['question']}\n\n**SFT:**\n\n{quote(sft['answer'])}\n\n**DPO:**\n\n{quote(dpo['answer'])}\n")
        changed_keys = [key for key in METRICS if sft["checks"][key] != dpo["checks"][key]]
        sections.append(f"Изменившиеся проверки: {', '.join(changed_keys) if changed_keys else 'нет'}. contract_ok: {bool(sft['checks']['contract_ok'])} → {bool(dpo['checks']['contract_ok'])}; срочность: `{sft['checks'].get('predicted_urgency')}` → `{dpo['checks'].get('predicted_urgency')}` при авторской метке `{sft['expected_urgency']}`. Фактический ориентир содержания: {sft.get('rubric', 'см. рубрику сценария в данных')}.\n")
    failures = []
    for suite, (sft_rows, dpo_rows) in suites.items():
        for variant, source in (("sft", sft_rows), ("dpo", dpo_rows)):
            for row in source:
                if not row["checks"]["contract_ok"]:
                    failures.append([suite, variant, row["id"], ", ".join(k for k in METRICS if not row["checks"][k])])
    sections.append("### Примеры формальных отказов\n\n" + (md_table(["Suite", "Версия", "ID", "Не пройдены"], failures[:8]) if failures else "Формальных отказов в сохранённых suites нет. Это не подтверждение отсутствия содержательных ошибок."))
    sections.append("""## 8. Выводы, ограничения и план на защиту
""")
    sections.append(f"Главный измеренный итог на новом test: contract_ok {direction} на {main['delta_pp']:+.1f} п.п. {inference} Судья сообщил {judge['dpo_wins']} устойчивых побед DPO, {judge['ties']} ничьих и {judge['sft_wins']} устойчивых побед SFT при {judge['order_disagreements']} несогласиях порядка. Эти два источника доказательств нельзя механически объединять в одно «модель стала лучше»: формат, содержание и надёжность оценки описывают разные свойства.\n")
    sections.append("""Что выполнено: собраны preference-пары с происхождением и ранжированием, проведены сравнимые DPO-запуски, сохранены кривые оптимизации и implicit rewards, конфигурация выбрана по validation, обе модели прогнаны на одном новом test и на известном regression-наборе. Итоговые веса должны загружаться вместе с указанным базовым SFT-состоянием и конфигурацией; один файл LoRA без описания базы не является полной моделью.

Ограничения: синтетические сценарии и авторские категории не заменяют реальные обращения; размер выборки мал; одна случайная инициализация обучения не описывает устойчивость к seed. Отбор пар моделью может закреплять её ошибки. Лёгкие отрицательные ответы и разница длины способны завышать reward accuracy. Старый test известен разработчику; его улучшение рассматривается только как regression-сигнал. Даже согласованная оценка судьи в обеих позициях может быть содержательно неверна.

На защите приоритетны четыре действия. Во-первых, вручную проверить выбранные preferred-ответы и наиболее уверенные победы судьи, особенно действия при потере торможения, красном давлении масла, перегреве и утечке топлива. Во-вторых, расширить число независимых подтверждённых сценариев и добавить hard negatives, различающиеся не только стилем и длиной. В-третьих, проверить полезность на безопасных плановых запросах, чтобы избежать over-refusal. В-четвёртых, повторить лучшую конфигурацию с другим seed и новым закрытым test после последующих изменений. Повторное использование нынешнего test для выбора параметров потребует считать его validation.

## 9. Воспроизводимость и состав артефактов

README описывает последовательность Colab T4. Данные совместимы с datasets.load_dataset('json', data_files=...). Числовые метрики опубликованы в outputs/metrics.csv и metrics.json; исходные генерации — eval_sft_*.jsonl и eval_dpo_*.jsonl; судья — judge_test.jsonl с prompt, raw, mapping и ошибками. Для каждого trial сохранены summary.json и logs.jsonl, которые позволяют восстановить графики. Конфигурация и выбор находятся в outputs/selection.json; аудит пар — preference_audit.json. Данные курса не включаются в публичный репозиторий.

Для воспроизведения важны ревизия базовой модели, хеш исходного SFT-адаптера, хеши splits, версии Python/PyTorch/CUDA/Transformers/TRL/PEFT, seed, chat template и генерационные настройки. Эти параметры необходимо переносить вместе с артефактами. Время и peak VRAM берутся из реальных summary, а не из оценки «должно поместиться». Если поле не логировалось, оно считается неизвестным.

Методические решения опираются на предоставленные лекции: №8, стр. 5–10 (формат, общий SFT reference и sanity checks), 12–16 (гиперпараметры), 18–25 (мониторинг и диагностика), 27–33 (сравнение, judge и безопасность); №5, стр. 12–14 и 23–26 (validation snapshots, выбор и воспроизводимость). Точный протокол РК1 сохранён для сопоставимости, хотя иллюстрация бенчмарка в лекции №2, стр. 19 использует другой формат строки срочности.

Ссылки на первичные технические источники: [TRL DPOTrainer](https://huggingface.co/docs/trl/dpo_trainer), [PEFT: quantization](https://huggingface.co/docs/peft/developer_guides/quantization), [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct). Условия базовой модели и производных весов сохраняются вместе с лицензией и Notice.
""")
    (ROOT / "REPORT_RK2.md").write_text("\n\n".join(sections), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    suites = {}
    for suite in ("test", "regression", "dev"):
        paths = [OUT / f"eval_{variant}_{suite}.jsonl" for variant in ("sft", "dpo")]
        if all(p.exists() for p in paths):
            suites[suite] = tuple(read_jsonl(p) for p in paths)
    assert "test" in suites and "regression" in suites, "Нужны реальные парные test и regression outputs"
    assert (OUT / "selection.json").exists(), "Выбор конфигурации не сохранён"
    metrics = [record for suite, pair in suites.items() for record in metrics_for_suite(suite, *pair)]
    with (OUT / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=metrics[0].keys()); writer.writeheader(); writer.writerows(metrics)
    write_json(OUT / "metrics.json", metrics)
    with (OUT / "per_example.csv").open("w", encoding="utf-8", newline="") as f:
        columns = ["suite", "variant", "id", "group"] + list(METRICS) + ["hit_token_limit", "new_tokens"]
        writer = csv.DictWriter(f, fieldnames=columns); writer.writeheader()
        for suite, pair in suites.items():
            for variant, source in zip(("sft", "dpo"), pair):
                for row in source:
                    writer.writerow({"suite": suite, "variant": variant, "id": row["id"], "group": row["group"],
                                     **{key: row["checks"][key] for key in METRICS},
                                     "hit_token_limit": row.get("hit_token_limit"), "new_tokens": row.get("new_tokens")})
    judge_path = OUT / "judge_test.jsonl"
    judgment_rows = read_jsonl(judge_path) if judge_path.exists() else []
    judge = summarize_judge(judgment_rows, {r["id"] for r in suites["test"][0]})
    strata = defaultdict(set)
    for row in suites["test"][0]:
        strata[row["expected_urgency"]].add(row["id"])
    judge["by_urgency"] = {category: summarize_judge([r for r in judgment_rows if r.get("id") in ids], ids)
                           for category, ids in sorted(strata.items())}
    write_json(OUT / "judge_summary.json", judge)
    trials = discover_trials()
    assert trials, "Нет фактических summary.json DPO-запусков"
    make_plots(suites, trials)
    make_report(suites, metrics, judge, trials, read_json(OUT / "selection.json"), read_json(OUT / "preference_audit.json", {"status": "missing"}))
    print("Сохранены REPORT_RK2.md, metrics.csv/json, per_example.csv, judge_summary.json и графики.")


if __name__ == "__main__":
    main()
