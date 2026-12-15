"""Merge the LoRA adapter of a verl RL checkpoint (actor/lora_adapter, standard PEFT format) into its base model
-> plain bf16 HF model, evaluable with run_eval.sh.

!! DO NOT USE THE MERGED MODEL TO EVALUATE THE RL POLICY. Use run_eval_lora.sh (unmerged LoRA) instead.
   RL LoRA updates are tiny (|dW| ~1e-5) compared with the bf16 resolution of the weights (~1e-4 for |W| ~2e-2):
   rounding W + dW back to bf16 drops 74-89% of the update (only 8-21% of the weights change at all), so the merged
   model is a heavily attenuated policy (baseline@100: acc .524 merged vs .482 with the LoRA applied as in training).
   Measure it with merge_loss.py. Merging is fine for large updates (SFT) or when the merged model itself is the
   object of study.

  python merge_rl_adapter.py --ckpt ~/ckpts/ssqa/rl-nosearch-1.7b/global_step_50 --out ~/models/ssqa-rl/rl-nosearch-s50

Silent-failure guards (an adapter that loads nothing still "works" and evaluates as the base model):
  - every LoRA tensor of the adapter file must be loaded into the model, and lora_B must be non-zero
  - after merging, the weights must differ from the base model
"""
import argparse
import json
import os

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="global_step_N directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=None, help="default: base_model_name_or_path from adapter_config.json")
    args = ap.parse_args()

    ad = os.path.join(os.path.expanduser(args.ckpt), "actor", "lora_adapter")
    base_path = args.base or json.load(open(os.path.join(ad, "adapter_config.json")))["base_model_name_or_path"]
    file_sd = load_file(os.path.join(ad, "adapter_model.safetensors"))
    b_norm = sum(v.abs().sum().item() for k, v in file_sd.items() if "lora_B" in k)
    print(f"adapter: {len(file_sd)} tensors, sum|B|={b_norm:.2f}, base={base_path}")
    assert b_norm > 0, "lora_B is all zeros -> adapter was never trained / saved empty"

    base = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.float32)
    ref = base.model.layers[0].self_attn.q_proj.weight.detach().clone()
    model = PeftModel.from_pretrained(base, ad)
    loaded = {k: v for k, v in model.state_dict().items() if "lora_" in k}
    assert len(loaded) == len(file_sd), f"model has {len(loaded)} LoRA tensors, file has {len(file_sd)}"
    loaded_b = sum(v.abs().sum().item() for k, v in loaded.items() if "lora_B" in k)
    assert abs(loaded_b - b_norm) / b_norm < 1e-3, f"loaded sum|B| {loaded_b} != file {b_norm} (keys did not match)"

    merged = model.merge_and_unload()
    delta = (merged.model.layers[0].self_attn.q_proj.weight - ref).abs().max().item()
    print(f"merged; layer-0 q_proj max|dW|={delta:.3e}")
    assert delta > 0, "merge changed nothing"

    os.makedirs(args.out, exist_ok=True)
    merged.to(torch.bfloat16).save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_path).save_pretrained(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
