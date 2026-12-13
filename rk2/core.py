"""Единые настройки, точный SFT РК1, отдельные GPU-процессы и сохранение происхождения."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import urllib.request

from rk1_common import SYSTEM
from rk1_checks import check_answer

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("AUTOSERVICE_OUTPUT_DIR", str(ROOT / "outputs")))
SFT_DIR = ROOT / "inputs/sft_adapter"
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows), encoding="utf-8")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_inputs():
    src = json.loads((ROOT / "provenance/rk1_source.json").read_text())
    SFT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, expected in src["adapter_files"].items():
        target = SFT_DIR / filename
        if not target.exists():
            local = ROOT.parent / "outputs/adapter" / filename
            if local.exists() and digest(local) == expected:
                shutil.copy2(local, target)
            else:
                url = f"https://raw.githubusercontent.com/{src['repository']}/{src['commit']}/outputs/adapter/{filename}"
                print("Получение исходного SFT:", filename, flush=True)
                urllib.request.urlretrieve(url, target)
        if digest(target) != expected:
            raise ValueError(f"SFT hash mismatch: {target}. Исходник нельзя незаметно подменять.")
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "input_manifest.json", src)
    frozen = OUT / "config_used.json"
    if frozen.exists() and json.loads(frozen.read_text()) != CFG:
        raise ValueError("Конфигурация изменилась внутри опыта. Используйте новый AUTOSERVICE_OUTPUT_DIR.")
    write_json(frozen, CFG)


def setup(seed=None):
    import torch
    from transformers import set_seed
    ensure_inputs()
    if not torch.cuda.is_available():
        raise RuntimeError("Нужен NVIDIA GPU: Colab → Среда выполнения → Сменить среду выполнения → T4 GPU.")
    set_seed(CFG["seed"] if seed is None else seed)
    write_json(OUT / "environment.json", {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "packages": {p: importlib.metadata.version(p) for p in
        ("transformers", "trl", "peft", "accelerate", "bitsandbytes", "datasets")}})
    return torch


def load_base(judge=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    mid = CFG["judge_id"] if judge else CFG["model_id"]
    revision = CFG["judge_revision"] if judge else CFG["model_revision"]
    tok = AutoTokenizer.from_pretrained(mid, revision=revision)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(mid, revision=revision, torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16),
        device_map={"": 0}, attn_implementation="sdpa")
    return model, tok


def load_student(adapter_path=None, trainable=False):
    from peft import PeftModel, prepare_model_for_kbit_training
    model, tok = load_base()
    if trainable:
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(model, str(adapter_path or SFT_DIR), is_trainable=trainable)
    if not trainable: model.eval()
    return model, tok


def chat(question):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]


def generate(model, tokenizer, messages, seed=None, max_new_tokens=None):
    import torch
    if seed is not None:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(model.device)
    limit = max_new_tokens or CFG["max_new_tokens"]
    kwargs = {"do_sample": seed is not None}
    if seed is not None: kwargs.update(temperature=CFG["temperature"], top_p=CFG["top_p"])
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=limit, use_cache=True,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, **kwargs)
    torch.cuda.synchronize()
    tokens = outputs[0, inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(tokens, skip_special_tokens=True).strip(), {
        "new_tokens": len(tokens), "hit_token_limit": bool(len(tokens) >= limit and tokens[-1].item() != tokenizer.eos_token_id),
        "seconds": time.perf_counter() - started}


def assess(text, scenario):
    checks = check_answer(text)
    checks["urgency_correct"] = checks["predicted_urgency"] == scenario["expected_urgency"]
    return checks


def parse_judge(text):
    # Разрешаем JSON-fence и пояснение снаружи, но не чиним содержимое и не придумываем баллы.
    value, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    return value


def selection():
    return json.loads((OUT / "selection.json").read_text())


def adapter_for(variant):
    if variant == "sft": return SFT_DIR
    if variant == "dpo": return OUT / "trials" / selection()["selected_trial"] / "adapter"
    return OUT / "trials" / variant / "adapter"
