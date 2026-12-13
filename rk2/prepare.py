"""Заморозить splits до генераций и проверить исходный SFT."""
from pathlib import Path
import json
from core import ROOT, OUT, CFG, ensure_inputs, digest, write_json, write_jsonl
from scenarios import build_scenarios


def main():
    splits = build_scenarios()
    all_questions = []
    groups = {}
    for split, records in splits.items():
        assert records and len({r["id"] for r in records}) == len(records)
        groups[split] = {r["group"] for r in records}
        if split != "regression": all_questions += [r["question"] for r in records]
    assert len(all_questions) == len(set(all_questions))
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"), ("train", "regression"), ("dev", "regression")):
        assert not groups[a] & groups[b], (a,b)
    manifest = {"split_protocol": "Фиксированные семейства до генерации; новый test только после dev-selection; regression РК1 отдельно.", "splits": {}}
    for split, records in splits.items():
        path = ROOT / "data" / f"prompts_{split}.jsonl"
        if path.exists(): assert path.read_text(encoding="utf-8") == "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records), "Замороженные prompts изменились"
        write_jsonl(path, records)
        manifest["splits"][split] = {"rows": len(records), "groups": len(groups[split]), "sha256": digest(path)}
    write_json(ROOT / "data/manifest.json", manifest)
    ensure_inputs()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
