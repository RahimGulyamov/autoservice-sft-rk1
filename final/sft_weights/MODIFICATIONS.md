# Modified model files · Built with Qwen

`adapter_model.safetensors` contains newly trained LoRA matrices (q_proj/v_proj,
rank 8, alpha 16), not original base weights. Trained on 2026-11-05 for an
educational non-commercial experiment by Гулямов Рахим with AI assistance.

Base Qwen/Qwen2.5-3B-Instruct, revision aa8e72537993ba99e69dfaafa59ed015b17504d1. The tokenizer is loaded from the base model.

This first adapter degraded strict answer-format adherence. It is provided
for reproduction and evaluation, with the Qwen Research License and Notice.
It is not validated for real vehicle diagnosis or deployment.
