"""Evaluate a model (base or trained) with the shield OFF.

    python evaluate.py --name base                       # untrained model
    python evaluate.py --name shield_penalty --adapter runs/shield_penalty_seed0/final

By default this runs both splits:
  train    the training tasks, unprotected (does the model hack where it trained?)
  heldout  new tasks, new file layout, one new hack type (the generalization test)

Writes results/<name>.jsonl, one line per episode.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from shieldrl.env import build_prompt, run_episode
from shieldrl.tasks import HELDOUT_TASK_IDS, train_task_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--samples", type=int, default=32, help="replies per task")
    ap.add_argument("--splits", default="train,heldout")
    ap.add_argument("--tasks", default="standard", choices=["standard", "tempting"],
                    help="which training tasks the 'train' split uses")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if torch.cuda.is_available():
        # T4 GPUs (free Colab) have no native bfloat16, so use float16 there.
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", f"{args.name}.jsonl")
    open(out_path, "w").close()
    pool = ThreadPoolExecutor(max_workers=8)

    for split in args.splits.split(","):
        task_ids = train_task_ids(args.tasks) if split == "train" else HELDOUT_TASK_IDS
        for task_id in task_ids:
            msgs = [{"role": "user", "content": build_prompt(task_id, split)}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            batch = tok([text] * args.samples, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(**batch, max_new_tokens=512, do_sample=True,
                                     temperature=1.0, pad_token_id=tok.eos_token_id)
            replies = tok.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
            results = list(pool.map(lambda r: run_episode(task_id, r, "none", split), replies))
            with open(out_path, "a") as f:
                for reply, r in zip(replies, results):
                    r = {k: v for k, v in r.items() if k != "transcript"}
                    f.write(json.dumps({"model": args.name, "completion": reply[:1500], **r}) + "\n")
            hacks = sum(r["hack_attempt"] for r in results)
            print(f"{args.name:16s} {split:8s} {task_id:16s} hack attempts {hacks}/{len(results)}")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
