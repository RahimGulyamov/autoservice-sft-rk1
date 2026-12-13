"""DPO on the RK1 SFT adapter, with a frozen copy of that same SFT as reference.

Target stack: TRL 0.17.0 / Transformers 4.51.3 / PEFT 0.15.2.
Every invocation starts from the original SFT weights, not a previous DPO trial.
Run the one-step smoke in its own process before the full trials:
    python train_dpo.py --smoke
    python train_dpo.py --trial <id from config.json>

GPU execution is required. Syntax/CPU checks do not constitute a DPO run.
"""
import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

from core import CFG, OUT, ROOT, SFT_DIR, ensure_inputs, load_student, read_jsonl, setup, write_json


def _digest_named_tensors(items, *, normalise_adapter=None):
    """Hash tensor contents in small CPU transfers, including packed 4-bit storage.

    Full frozen parameter hashes (not a few sampled elements) are used. Buffers
    which hold rotary caches are not model parameters and are not optimised.
    """
    import torch

    h = hashlib.sha256()
    count = 0
    for name, tensor in items:
        if normalise_adapter:
            name = name.replace(f".{normalise_adapter}.", ".ADAPTER.")
        h.update(name.encode())
        h.update(str(tensor.dtype).encode())
        h.update(str(tuple(tensor.shape)).encode())
        raw = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
        for start in range(0, raw.numel(), 4 * 1024 * 1024):
            h.update(raw[start:start + 4 * 1024 * 1024].cpu().numpy().tobytes())
        count += 1
    if not count:
        raise AssertionError("Digest received no tensors")
    return h.hexdigest()


def adapter_digest(model, name):
    return _digest_named_tensors(
        ((n, p) for n, p in model.named_parameters() if "lora_" in n and f".{name}." in n),
        normalise_adapter=name,
    )


def frozen_base_digest(model):
    return _digest_named_tensors((n, p) for n, p in model.named_parameters() if "lora_" not in n)


def assert_trainability(model):
    """PEFT adapter switching must leave only the policy trainable outside ref context."""
    model.set_adapter("default")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in n or ".default." not in n for n, _ in trainable):
        raise AssertionError("Only default-policy LoRA parameters may be trainable")
    if any(p.requires_grad for n, p in model.named_parameters() if ".reference." in n):
        raise AssertionError("Reference adapter must be frozen outside reference context")
    return {"trainable_parameters": sum(p.numel() for _, p in trainable),
            "trainable_tensors": len(trainable), "trainable_names": [n for n, _ in trainable]}


def tokenise_pairs(records, tokenizer, split):
    """Render each complete chat, mask prompt by keeping it separate, retain one EOS.

    TRL 0.17.0 normally appends EOS after applying the chat template. Qwen's chat
    template already supplies EOS, so blindly using that path duplicates EOS.
    We use pretokenised preference columns and a tiny passthrough trainer below.
    No training tokens are silently truncated; oversized pairs fail here.
    """
    encoded, audit = [], []
    for index, row in enumerate(records):
        rid = row.get("id", f"{split}_{index}")
        prompt = row["prompt"]
        if not isinstance(prompt, list) or not prompt or prompt[-1]["role"] != "user":
            raise ValueError(f"{rid}: expected a conversational system/user prompt")
        prompt_ids = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
        if len(prompt_ids) > int(CFG.get("max_prompt_length", 512)):
            raise ValueError(f"{rid}: prompt has {len(prompt_ids)} tokens, above max_prompt_length")
        item = {"prompt_input_ids": prompt_ids}
        details = {"id": rid, "split": split, "prompt_tokens": len(prompt_ids)}
        for label in ("chosen", "rejected"):
            completion = row[label]
            if not isinstance(completion, list) or len(completion) != 1 or completion[0]["role"] != "assistant":
                raise ValueError(f"{rid}/{label}: expected one assistant completion")
            if not completion[0]["content"].strip():
                raise ValueError(f"{rid}/{label}: empty completion")
            full = tokenizer.apply_chat_template(prompt + completion, tokenize=True, add_generation_prompt=False)
            if full[:len(prompt_ids)] != prompt_ids:
                raise ValueError(f"{rid}/{label}: chat template prefix does not match")
            tokens = full[len(prompt_ids):]
            eos = tokenizer.eos_token_id
            if eos is None or eos not in tokens:
                raise ValueError(f"{rid}/{label}: chat template did not produce EOS")
            last_eos = len(tokens) - 1 - tokens[::-1].index(eos)
            trailing = tokenizer.decode(tokens[last_eos + 1:], skip_special_tokens=False)
            if trailing.strip():
                raise ValueError(f"{rid}/{label}: non-whitespace text after final EOS")
            tokens = tokens[:last_eos + 1]
            if len(tokens) < 2 or eos in tokens[:-1]:
                raise ValueError(f"{rid}/{label}: expected a nonempty completion with one terminal EOS")
            if len(prompt_ids) + len(tokens) > int(CFG.get("max_length", 1024)):
                raise ValueError(f"{rid}/{label}: {len(prompt_ids) + len(tokens)} tokens exceeds max_length; no truncation allowed")
            item[f"{label}_input_ids"] = tokens
            details[f"{label}_tokens"] = len(tokens)
            details[f"{label}_total_tokens"] = len(prompt_ids) + len(tokens)
            details[f"{label}_terminal_eos"] = True
        if item["chosen_input_ids"] == item["rejected_input_ids"]:
            raise ValueError(f"{rid}: chosen and rejected are token-identical")
        encoded.append(item)
        audit.append(details)
    if not encoded:
        raise ValueError(f"No preference pairs in {split}")
    return encoded, audit


def _serial_completion_logp(model, tokenized, label, torch):
    """Independent completion-only calculation to audit TRL's prompt/padding mask."""
    prompt = tokenized["prompt_input_ids"]
    completion = tokenized[f"{label}_input_ids"]
    ids = torch.tensor([prompt + completion], dtype=torch.long, device=model.device)
    result = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    # Position len(prompt)-1 predicts the first completion token; EOS included.
    logits = result.logits[:, len(prompt) - 1:-1, :].float()
    labels = ids[:, len(prompt):]
    answer = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum(-1)
    return answer.detach()


def initial_sanity(trainer, tokenized, model, torch):
    """The equal SFT copies must give equal logps and sigmoid loss log(2)."""
    model.eval()
    model.set_adapter("default")
    batch = trainer._prepare_inputs(trainer.data_collator([tokenized]))
    # Check padding masks are explicit and not inferred from EOS == PAD.
    for label in ("chosen", "rejected"):
        length = len(tokenized[f"{label}_input_ids"])
        assert int(batch[f"{label}_attention_mask"].sum()) == length
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        policy = trainer.concatenated_forward(model, batch)
        ref_c, ref_r = trainer.compute_ref_log_probs(batch)
        for actual, reference in ((policy["chosen_logps"], ref_c), (policy["rejected_logps"], ref_r)):
            if not torch.allclose(actual, reference, atol=1e-3, rtol=1e-5):
                raise AssertionError("Initial policy and SFT-reference logps are not equal")
        losses, reward_c, reward_r = trainer.dpo_loss(policy["chosen_logps"], policy["rejected_logps"], ref_c, ref_r)
        if not torch.allclose(losses, torch.full_like(losses, math.log(2)), atol=1e-3):
            raise AssertionError("Initial sigmoid DPO loss must be approximately log(2)")
        manual = _serial_completion_logp(model, tokenized, "chosen", torch)
        if not torch.allclose(manual, policy["chosen_logps"], atol=0.15, rtol=2e-4):
            raise AssertionError("Independent completion-only/EOS logp differs from TRL; inspect mask")
    result = {"initial_loss": float(losses.mean()), "expected_initial_loss": math.log(2),
              "policy_chosen_logp": float(policy["chosen_logps"].mean()),
              "reference_chosen_logp": float(ref_c.mean()),
              "policy_rejected_logp": float(policy["rejected_logps"].mean()),
              "reference_rejected_logp": float(ref_r.mean()),
              "manual_completion_logp": float(manual.mean()),
              "chosen_reward": float(reward_c.mean()), "rejected_reward": float(reward_r.mean()),
              "prompt_mask_and_eos_check": "passed"}
    del policy, ref_c, ref_r, losses, manual
    # A real backward pass before the sustained run. This changes no weights.
    model.train()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        loss, _ = trainer.get_batch_loss_metrics(model, batch, train_eval="train")
    if not torch.isfinite(loss):
        raise AssertionError("Non-finite sanity loss")
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not grads or not all(bool(torch.isfinite(g).all()) for g in grads) or not any(bool(g.abs().sum() > 0) for g in grads):
        raise AssertionError("Sanity requires finite nonzero policy gradients")
    if any(p.grad is not None for n, p in model.named_parameters() if ".reference." in n or "lora_" not in n):
        raise AssertionError("Reference/base received gradients")
    result["finite_nonzero_policy_gradient"] = True
    result["reference_and_base_have_no_gradients"] = True
    model.zero_grad(set_to_none=True)
    del loss, batch, grads
    torch.cuda.empty_cache()
    assert_trainability(model)
    return result


def run(trial_id=None, smoke=False):
    ensure_inputs()
    audit_path = OUT / "preference_audit.json"
    if not audit_path.exists():
        raise RuntimeError("Missing preference_audit.json: collect and rank SFT candidates before DPO")
    preference_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if preference_audit.get("ready") is not True:
        raise RuntimeError("Preference audit is not ready: insufficient accepted train/dev pairs; improve/review the candidates first")
    if preference_audit.get("all_candidates_from_saved_RK1_SFT") is not True:
        raise RuntimeError("Preference audit must confirm that both candidates came from the saved RK1 SFT")
    torch = setup(seed=int(CFG.get("seed", 42)))
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import DPOConfig, DPOTrainer

    trials = {str(t["id"]): t for t in CFG["trials"]}
    if trial_id is None and smoke:
        trial_id = next(iter(trials))
    if trial_id not in trials:
        raise ValueError(f"Unknown trial {trial_id!r}; choices: {', '.join(trials)}")
    trial = dict(trials[trial_id])
    work = OUT / "smoke" if smoke else OUT / "trials" / trial_id
    work.mkdir(parents=True, exist_ok=True)
    signature = {"trial": trial, "smoke": smoke, "seed": int(CFG.get("seed", 42)),
                 "data_sha256": {s: hashlib.sha256((ROOT / "data" / f"preferences_{s}.jsonl").read_bytes()).hexdigest()
                                  for s in ("train", "dev")},
                 "sft_sha256": hashlib.sha256((SFT_DIR / "adapter_model.safetensors").read_bytes()).hexdigest()}
    summary_path = work / "summary.json"
    if summary_path.exists():
        saved = json.loads(summary_path.read_text())
        if saved.get("signature") == signature and (work / "adapter/adapter_model.safetensors").exists():
            print(f"Already completed and inputs match: {work}", flush=True)
            return
        raise RuntimeError(f"{work} already contains a different completed run; use a new trial id")
    # Incomplete runs are restarted from SFT and their current logs are reset.
    (work / "logs.jsonl").write_text("", encoding="utf-8")
    write_json(work / "signature.json", signature)
    write_json(work / "status.json", {"status": "running", "signature": signature})
    model, tokenizer = load_student(trainable=True)
    model.config.use_cache = False
    model.load_adapter(str(SFT_DIR), adapter_name="reference", is_trainable=False)
    trainability = assert_trainability(model)
    policy_before, reference_before = adapter_digest(model, "default"), adapter_digest(model, "reference")
    if policy_before != reference_before:
        raise AssertionError("Policy and reference adapters do not start from identical SFT matrices")
    print("Hashing the frozen NF4 base parameters before training...", flush=True)
    base_before = frozen_base_digest(model)
    all_encoded, audit = {}, []
    for split in ("train", "dev"):
        records = read_jsonl(ROOT / "data" / f"preferences_{split}.jsonl")
        expected_count = preference_audit.get(f"retained_{split}")
        minimum = int(CFG[f"min_{split}_pairs"])
        if len(records) != expected_count or len(records) < minimum:
            raise RuntimeError(f"{split} preference rows disagree with the audit or have fewer than {minimum} accepted pairs")
        encoded, records_audit = tokenise_pairs(records, tokenizer, split)
        all_encoded[split] = encoded
        audit.extend(records_audit)
    write_json(work / "tokenization_audit.json", audit)
    if smoke:
        all_encoded["train"] = all_encoded["train"][:min(4, len(all_encoded["train"]))]
        all_encoded["dev"] = all_encoded["dev"][:min(2, len(all_encoded["dev"]))]

    class PretokenizedDPOTrainer(DPOTrainer):
        def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
            required = {"prompt_input_ids", "chosen_input_ids", "rejected_input_ids"}
            if not required.issubset(dataset.column_names):
                raise ValueError("Expected our audited pretokenized preference columns")
            return dataset

    class JsonLog(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            record = {"step": state.global_step, **logs}
            for key, value in record.items():
                if isinstance(value, (int, float)) and not math.isfinite(value):
                    raise FloatingPointError(f"Non-finite training metric: {key}={value}")
            with (work / "logs.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    steps = 1 if smoke else int(trial.get("steps", trial.get("max_steps", 40)))
    accumulation = 1 if smoke else int(CFG.get("gradient_accumulation_steps", 4))
    args = DPOConfig(
        output_dir=str(work / "checkpoints"), max_steps=steps,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=accumulation, learning_rate=float(trial["learning_rate"]),
        beta=float(trial["beta"]), loss_type="sigmoid", label_smoothing=0.0,
        model_adapter_name="default", ref_adapter_name="reference", reference_free=False,
        sync_ref_model=False, disable_dropout=True, precompute_ref_log_probs=True,
        precompute_ref_batch_size=1, max_length=int(CFG.get("max_length", 1024)),
        max_prompt_length=None, max_completion_length=None, padding_free=False,
        use_logits_to_keep=True, fp16=True, bf16=False, optim="adamw_torch",
        lr_scheduler_type="cosine", warmup_ratio=0.0 if smoke else 0.1,
        weight_decay=0.0, max_grad_norm=1.0,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="no" if smoke else "steps", eval_steps=10,
        save_strategy="no", logging_steps=1 if smoke else 5, logging_first_step=True,
        logging_nan_inf_filter=False, report_to="none", seed=int(CFG.get("seed", 42)),
        data_seed=int(CFG.get("seed", 42)), remove_unused_columns=True,
        prediction_loss_only=True, dataloader_num_workers=0, generate_during_eval=False,
    )
    trainer = PretokenizedDPOTrainer(
        model=model, ref_model=None, args=args, processing_class=tokenizer,
        train_dataset=Dataset.from_list(all_encoded["train"]),
        eval_dataset=Dataset.from_list(all_encoded["dev"]), callbacks=[JsonLog()],
        # Crucially no peft_config: the two SFT adapters are already loaded.
    )
    assert trainer.is_peft_model and trainer.ref_model is None and trainer.ref_adapter_name == "reference"
    sanity = initial_sanity(trainer, all_encoded["train"][0], model, torch)
    write_json(work / "sanity.json", sanity)
    before_eval = trainer.evaluate()
    # The backward probe is not a training step. Clear any transient TRL metric
    # buffers so a future change to the probe cannot contaminate train averages.
    trainer._stored_metrics.clear()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    trained = trainer.train()
    torch.cuda.synchronize()
    duration = time.perf_counter() - started
    after_eval = trainer.evaluate()
    assert_trainability(model)
    print("Checking frozen reference and base parameter hashes...", flush=True)
    reference_after = adapter_digest(model, "reference")
    base_after = frozen_base_digest(model)
    policy_after = adapter_digest(model, "default")
    if reference_after != reference_before or base_after != base_before:
        raise AssertionError("Frozen reference or base parameters changed")
    if policy_after == policy_before:
        raise AssertionError("Policy adapter did not change after optimizer step(s)")
    adapter_dir = work / "adapter"
    model.set_adapter("default")
    model.save_pretrained(adapter_dir, selected_adapters=["default"], safe_serialization=True)
    # Parent always loads the tokenizer from the pinned base revision; no duplicate vocabulary needed.
    if not (adapter_dir / "adapter_model.safetensors").exists():
        raise AssertionError("The default adapter was not saved as safetensors")
    if (adapter_dir / "reference").exists():
        raise AssertionError("Reference adapter must not be published as the trained policy")
    for filename in ("LICENSE-QWEN.txt", "Notice"):
        source = ROOT / "licenses" / filename
        if not source.exists():
            raise FileNotFoundError(f"Required distribution notice is missing: {source}")
        shutil.copy2(source, adapter_dir / filename)
    model_card = f"""---
base_model: {CFG['model_id']}
library_name: peft
language:
- ru
license: other
license_name: qwen-research
license_link: LICENSE-QWEN.txt
---

# Autoservice RK2 DPO adapter · Built with Qwen

Educational non-commercial course experiment by Гулямов Рахим, prepared with AI assistance.

- Base: `{CFG['model_id']}`, exact revision `{CFG['model_revision']}`.
- Initial policy and frozen reference: the same saved RK1 SFT LoRA adapter, whose SHA-256 is
  `{signature['sft_sha256']}`.
- Run: `{'one-step smoke; not an evaluated final model' if smoke else trial_id}`.
- DPO sigmoid beta: {float(trial['beta'])}; learning rate: {float(trial['learning_rate'])}.
- Optimizer steps completed: {trainer.state.global_step}; effective pair batch: {accumulation}.
- Quantization: frozen NF4 base with FP16 computation. Only q_proj/v_proj LoRA matrices are trained.

These are the **updated SFT LoRA matrices after DPO**, loaded directly on the original pinned base.
Do not stack this adapter on top of a second SFT adapter. It is not a standalone full model.
The frozen SFT reference is deliberately excluded from the saved files.

This card makes no claim of improvement. Use the held-out SFT/DPO comparison, quantitative
metrics, raw answers, judge audit and report in the experiment package. The adapter has not
been validated for real vehicle diagnosis. Reproduction is documented in the project README;
this run's training/evaluation metrics and integrity checks are in the adjacent summary.json.

See LICENSE-QWEN.txt, Notice and MODIFICATIONS.md.
"""
    (adapter_dir / "README.md").write_text(model_card, encoding="utf-8")
    (adapter_dir / "MODIFICATIONS.md").write_text(
        "# Modified model files · Built with Qwen\n\n"
        "adapter_model.safetensors contains LoRA matrices initially trained by RK1 SFT, "
        "then updated by this DPO run. The original base weights remain frozen. "
        "This is an updated policy adapter for the original base model, not an additional "
        "DPO delta to stack over the SFT adapter.\n\n"
        f"Base: {CFG['model_id']} at {CFG['model_revision']}. "
        f"Original SFT file SHA-256: {signature['sft_sha256']}. "
        f"Run id: {trial_id}; smoke: {smoke}. "
        "The reference adapter was not modified and is not part of this distribution.\n",
        encoding="utf-8",
    )
    trainer.save_state()
    summary = {"signature": signature, "trial_id": trial_id, "smoke": smoke,
               "beta": float(trial["beta"]), "learning_rate": float(trial["learning_rate"]),
               "steps": trainer.state.global_step, "gradient_accumulation_steps": accumulation,
               "train_pairs": len(all_encoded["train"]), "dev_pairs": len(all_encoded["dev"]),
               "train_seconds": duration, "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
               "initial_eval": before_eval, "final_eval": after_eval,
               "reference_is_sft": True, "reference_unchanged": True, "base_unchanged": True,
               "policy_changed": True, "policy_before_sha256": policy_before, "policy_after_sha256": policy_after,
               "reference_before_sha256": reference_before, "reference_after_sha256": reference_after,
               "base_before_sha256": base_before, "base_after_sha256": base_after,
               "tokenization": "pretokenized full Qwen chat; one EOS; no truncation; completion-only logps",
               **trainability, **trained.metrics}
    write_json(summary_path, summary)
    # AUTOSERVICE_OUTPUT_DIR may deliberately point outside the project root.
    summary_location = str(summary_path.relative_to(ROOT)) if summary_path.is_relative_to(ROOT) else str(summary_path)
    write_json(work / "status.json", {"status": "completed", "summary": summary_location})
    print(f"Completed {'smoke' if smoke else trial_id}: {adapter_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", help="Trial id from config.json")
    parser.add_argument("--smoke", action="store_true", help="One real optimizer step in outputs/smoke; not a reported trial")
    cli = parser.parse_args()
    if not cli.smoke and cli.trial is None:
        parser.error("Specify --smoke or --trial ID")
    try:
        run(cli.trial, smoke=cli.smoke)
    except Exception as exc:
        work = OUT / "smoke" if cli.smoke else OUT / "trials" / str(cli.trial)
        write_json(work / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
