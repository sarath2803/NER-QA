import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType

def train():
    os.makedirs("models", exist_ok=True)
    
    # Load tokenizers and models
    model_id = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q", "v"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Load data
    data_files = {"train": "data/train.json", "validation": "data/val.json"}
    dataset = load_dataset("json", data_files=data_files)
    
    # Tokenize
    def preprocess_function(examples):
        inputs = examples["instruction"]
        targets = examples["completion"]
        model_inputs = tokenizer(inputs, max_length=512, truncation=True)
        # Setup the tokenizer for targets
        labels = tokenizer(targets, max_length=256, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_datasets = dataset.map(preprocess_function, batched=True, remove_columns=["instruction", "completion"])
    
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    
    training_args = Seq2SeqTrainingArguments(
        output_dir="models/flan-t5-small-lora-cord",
        eval_strategy="epoch",  # using eval_strategy to avoid deprecation warnings
        learning_rate=1e-3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        weight_decay=0.01,
        save_total_limit=2,
        num_train_epochs=3, # low count for demo
        predict_with_generate=True,
        fp16=False, # to avoid autocast issues on CPU or missing cuda
        logging_steps=10
    )
    
    # adjust for cuda
    if torch.cuda.is_available():
        training_args.fp16 = True
        training_args.per_device_train_batch_size = 16
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
    )
    
    trainer.train()
    
    # Save model and tokenizer
    trainer.model.save_pretrained("models/flan-t5-small-lora-cord/final")
    tokenizer.save_pretrained("models/flan-t5-small-lora-cord/final")
    print("Training complete and model saved at models/flan-t5-small-lora-cord/final")

if __name__ == "__main__":
    train()
