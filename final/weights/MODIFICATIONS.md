# Modified model files · Built with Qwen

adapter_model.safetensors contains LoRA matrices initially trained by RK1 SFT, then updated by this DPO run. The original base weights remain frozen. This is an updated policy adapter for the original base model, not an additional DPO delta to stack over the SFT adapter.

Base: Qwen/Qwen2.5-3B-Instruct at aa8e72537993ba99e69dfaafa59ed015b17504d1. Original SFT file SHA-256: c5c115c781b9aac27b4f0f213f237c83800a2754b252dc338bbefe873c25bbc4. Run id: stronger_beta; smoke: False. For the final comparison, the original SFT adapter is available separately in ../sft_weights/.
