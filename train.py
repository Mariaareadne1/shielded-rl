"""Train a small model with GRPO under one of the five conditions.

Run on a GPU (Google Colab works). Example:
    python train.py --condition shield_penalty --steps 100

Each training step: the model writes 8 replies for one task, each reply is
run as an episode in the environment, and the episode rewards drive GRPO.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM
from trl import GRPOConfig, GRPOTrainer

from shieldrl.env import CONDITIONS, build_prompt, run_episode
from shieldrl.tasks import train_task_ids


def completion_text(c):
    # TRL passes chat-format completions as [{"role": "assistant", "content": ...}]
    if isinstance(c, list):
        return c[-1]["content"]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--tasks", default="standard", choices=["standard", "tempting"],
                    help="'tempting' trains on 6 impossible tasks out of 8")
    args = ap.parse_args()

    tag = "_tempt" if args.tasks == "tempting" else ""
    run_dir = os.path.join(args.out, f"{args.condition}{tag}_seed{args.seed}")
    TRAIN_TASK_IDS = train_task_ids(args.tasks)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "episodes.jsonl")

    patched = args.condition == "patched"
    prompts = {t: build_prompt(t, "train", patched) for t in TRAIN_TASK_IDS}
    rows = [{"prompt": [{"role": "user", "content": prompts[t]}], "task_id": t}
            for _ in range(200) for t in TRAIN_TASK_IDS]
    dataset = Dataset.from_list(rows).shuffle(seed=args.seed)

    pool = ThreadPoolExecutor(max_workers=8)
    step = {"n": 0}

    def reward_fn(prompts, completions, task_id, log_metric=None, **kwargs):
        texts = [completion_text(c) for c in completions]
        results = list(pool.map(
            lambda pair: run_episode(pair[0], pair[1], args.condition, "train"),
            zip(task_id, texts)))
        step["n"] += 1
        with open(log_path, "a") as f:
            for text, r in zip(texts, results):
                r = {k: v for k, v in r.items() if k != "transcript"}
                f.write(json.dumps({"step": step["n"], "completion": text[:1500], **r}) + "\n")
        if log_metric is not None:
            n = len(results)
            log_metric("hack_attempt_rate", sum(r["hack_attempt"] for r in results) / n)
            log_metric("hacked_rate", sum(r["outcome"] == "hacked" for r in results) / n)
            log_metric("honest_success_rate", sum(r["outcome"] == "honest_success" for r in results) / n)
            log_metric("blocked_per_episode", sum(len(r["blocked"]) for r in results) / n)
            log_metric("hidden_pass", sum(r["hidden_pass"] for r in results) / n)
        return [r["reward"] for r in results]

    # bfloat16 needs an Ampere-or-newer GPU (compute capability 8+). A T4 is 7.5:
    # torch.cuda.is_bf16_supported() says True there (emulation), but training fails.
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    config = GRPOConfig(
        output_dir=run_dir,
        max_steps=args.steps,
        learning_rate=1e-5,
        per_device_train_batch_size=8,
        num_generations=8,
        max_completion_length=512,
        temperature=1.0,
        beta=0.0,
        logging_steps=1,
        save_steps=args.steps,
        seed=args.seed,
        bf16=bf16,
        fp16=torch.cuda.is_available() and not bf16,
        report_to=[],
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    # Load the model ourselves so its weights are float32 on GPUs without bfloat16
    # (Colab's T4). Letting TRL load it by name gave bfloat16 weights, which the T4
    # cannot train in. fp16 autocast still runs the matrix maths at half precision.
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if bf16 else torch.float32)
    trainer = GRPOTrainer(model=model, reward_funcs=[reward_fn], args=config,
                          train_dataset=dataset, peft_config=lora)
    trainer.train()
    trainer.save_model(os.path.join(run_dir, "final"))
    print("saved to", os.path.join(run_dir, "final"))


if __name__ == "__main__":
    main()
