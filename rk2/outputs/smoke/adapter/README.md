---
base_model: Qwen/Qwen2.5-3B-Instruct
library_name: peft
language:
- ru
license: other
license_name: qwen-research
license_link: LICENSE-QWEN.txt
---

# Autoservice RK2 DPO adapter · Built with Qwen

Educational non-commercial course experiment by Гулямов Рахим, prepared with AI assistance.

- Base: `Qwen/Qwen2.5-3B-Instruct`, exact revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`.
- Initial policy and frozen reference: the same saved RK1 SFT LoRA adapter, whose SHA-256 is
  `c5c115c781b9aac27b4f0f213f237c83800a2754b252dc338bbefe873c25bbc4`.
- Run: `one-step smoke; not an evaluated final model`.
- DPO sigmoid beta: 0.1; learning rate: 5e-06.
- Optimizer steps completed: 1; effective pair batch: 1.
- Quantization: frozen NF4 base with FP16 computation. Only q_proj/v_proj LoRA matrices are trained.

These are the **updated SFT LoRA matrices after DPO**, loaded directly on the original pinned base.
Do not stack this adapter on top of a second SFT adapter. It is not a standalone full model.
The frozen SFT reference is deliberately excluded from the saved files.

This card makes no claim of improvement. Use the held-out SFT/DPO comparison, quantitative
metrics, raw answers, judge audit and report in the experiment package. The adapter has not
been validated for real vehicle diagnosis. Reproduction is documented in the project README;
this run's training/evaluation metrics and integrity checks are in the adjacent summary.json.

See LICENSE-QWEN.txt, Notice and MODIFICATIONS.md.
