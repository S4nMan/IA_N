from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset
from peft import PeftModel

max_seq_length = 2048

# 1. Load the base model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-8B-bnb-4bit",
    max_seq_length=max_seq_length,
    load_in_4bit=True,
)

tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

# 2. Attach a new LoRA, then load your personality adapter on top
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    use_gradient_checkpointing="unsloth",
)

print("Loading personality adapter...")
model = PeftModel.from_pretrained(model, "lora_personality", is_trainable=True)

# 3. Load the new memory data
dataset = load_dataset("json", data_files="final_data.jsonl", split="train")

def format_func(examples):
    texts = [tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
             for msgs in examples["messages"]]
    return {"text": texts}

dataset = dataset.map(format_func, batched=True)

# 4. Train (Lower LR, only 2 epochs!)
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        num_train_epochs=2,          # Keep it low to avoid overfitting
        learning_rate=1e-4,          # Lower learning rate to protect the persona
        bf16=True,
        logging_steps=5,
        output_dir="outputs_memory",
        optim="adamw_8bit",
        report_to="none",
    ),
)
trainer.train()

# 5. Save the final merged GGUF and the new combined adapter
model.save_pretrained("lora_memory")
tokenizer.save_pretrained("lora_memory")
model.save_pretrained_gguf("my_companion_v2", tokenizer, quantization_method="q4_k_m")
