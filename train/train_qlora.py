#!/usr/bin/env python3
"""train_qlora.py — QLoRA fine-tune of Gemma-4 E4B on the CALM assembly
corpus. Runs ON a RunPod CUDA pod (driven by train_qlora_pod.sh) — never on
the laptop: no ROCm there, and the iGPU has a full-time job.

In:  /workspace/train.jsonl, /workspace/val.jsonl
Out: /workspace/out/adapter/          (LoRA weights)
     /workspace/out/merged/           (fp16 merged model)
     /workspace/out/*.gguf            (llama.cpp-ready, q8_0)
"""

import json
import os

from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

MODEL_ID = os.environ.get("MODEL_ID", "unsloth/gemma-4-E4B-it")
MAX_SEQ_LENGTH = int(os.environ.get("MAX_SEQ", "4096"))
EPOCHS = float(os.environ.get("EPOCHS", "3"))
LEARNING_RATE = float(os.environ.get("LR", "2e-4"))
LORA_RANK = int(os.environ.get("LORA_RANK", "16"))
OUT = "/workspace/out"


def main():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_RANK,
        lora_alpha=LORA_RANK * 2,
        lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=7,
    )

    train_dataset = load_rendered("/workspace/train.jsonl", tokenizer)
    val_dataset = load_rendered("/workspace/val.jsonl", tokenizer)
    print(f"train {len(train_dataset)} / val {len(val_dataset)} examples")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        dataset_text_field="text",
        args=SFTConfig(
            output_dir=f"{OUT}/checkpoints",
            max_seq_length=MAX_SEQ_LENGTH,
            num_train_epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            warmup_steps=20,
            lr_scheduler_type="cosine",
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            bf16=True,
            seed=7,
            report_to="none",
        ),
    )
    trainer.train()

    model.save_pretrained(f"{OUT}/adapter")
    tokenizer.save_pretrained(f"{OUT}/adapter")
    model.save_pretrained_merged(f"{OUT}/merged", tokenizer, save_method="merged_16bit")
    model.save_pretrained_gguf(OUT, tokenizer, quantization_method="q8_0")


def load_rendered(path, tokenizer):
    texts = []
    with open(path) as source:
        for line in source:
            messages = json.loads(line)["messages"]
            texts.append(render(tokenizer, messages))
    return Dataset.from_dict({"text": texts})


def render(tokenizer, messages):
    """Gemma chat templates may reject a system role; llama.cpp folds it into
    the first user turn at inference, so training folds identically."""
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False)
    except Exception:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        folded = [dict(m) for m in messages if m["role"] != "system"]
        if system and folded and folded[0]["role"] == "user":
            folded[0]["content"] = f"{system}\n\n{folded[0]['content']}"
        return tokenizer.apply_chat_template(folded, tokenize=False)


if __name__ == "__main__":
    main()
