"""Проверить обязательные результаты и упаковать для переноса из Colab."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
from core import ROOT,OUT,read_jsonl,write_json


def pack(partial=False):
    required=[ROOT/"REPORT_RK2.md",ROOT/"data/preferences_train.jsonl",ROOT/"data/preferences_dev.jsonl",
              OUT/"selection.json",OUT/"metrics.csv",OUT/"judge_test.jsonl"]
    if not partial:
        for f in required: assert f.exists(),f"Отсутствует обязательный результат: {f}"
        selected=json.loads((OUT/"selection.json").read_text())["selected_trial"]
        assert (OUT/"trials"/selected/"adapter/adapter_model.safetensors").exists()
        for suite in ("test","regression"):
            expected=read_jsonl(ROOT/"data"/f"prompts_{suite}.jsonl")
            for variant in ("sft","dpo"):
                actual=read_jsonl(OUT/f"eval_{variant}_{suite}.jsonl")
                assert [r["id"] for r in actual]==[r["id"] for r in expected],(suite,variant,"неполная оценка")
    files=[]
    for f in sorted(ROOT.rglob("*")):
        if not f.is_file():continue
        rel=f.relative_to(ROOT)
        if any(part in {".git","__pycache__","tmp","checkpoints",".ipynb_checkpoints"} for part in rel.parts):continue
        if f.suffix in {".zip",".tmp"} or f.name=="artifact_hashes.json":continue
        files.append(f)
    write_json(OUT/"artifact_hashes.json",{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    target=ROOT.parent/("autoservice_rk2_PARTIAL.zip" if partial else "autoservice_rk2_results.zip")
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
        for f in files+[OUT/"artifact_hashes.json"]:z.write(f,"autoservice_rk2/"+str(f.relative_to(ROOT)))
    print("СОХРАНЕНО:",target,flush=True)
    return target


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");a=p.parse_args();pack(a.partial)
