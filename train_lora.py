import os
import sys
import torch
import argparse
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)

def train_lora(args):
    print("=" * 60)
    print("QISKIT METAL ARCHITECT - LORA FINE-TUNING PIPELINE")
    print("=" * 60)
    
    # 1. Device and CUDA Verification
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device.upper()}")
    if device == "cuda":
        print(f"Active GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    else:
        print("WARNING: CUDA is not available. Fine-tuning on CPU will be extremely slow!")

    # 2. Check Dataset
    if not os.path.exists(args.dataset_path):
        print(f"Error: Dataset not found at {args.dataset_path}. Please run dataset_generator.py first.")
        sys.exit(1)
        
    print(f"Loading dataset from: {args.dataset_path}")
    dataset = load_dataset("json", data_files=args.dataset_path, split="train")
    print(f"Loaded {len(dataset)} training rows.")

    # 3. Model & Tokenizer Initialization
    print(f"Initializing base model and tokenizer: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Quantization Config (QLoRA)
    bnb_config = None
    if args.use_qlora and device == "cuda":
        print("Configuring QLoRA 4-bit Quantization...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )

    # Load Causal LM Model
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True
    )
    
    if device == "cpu":
        model.to(torch.float32)

    # 4. LoRA / PEFT Integration
    try:
        from peft import LoraConfig, get_peft_model, TaskType
        print("Integrating PEFT LoRA Adapter configuration...")
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()
    except ImportError:
        print("peft library not installed. Continuing with full fine-tuning (not recommended without large GPU).")

    # 5. Tokenize Dataset
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=args.max_length)

    print("Tokenizing training text columns...")
    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=dataset.column_names)

    # Split into train/validation
    split_dataset = tokenized_dataset.train_test_split(test_size=0.1)
    train_data = split_dataset["train"]
    val_data = split_dataset["test"]
    print(f"Training split: {len(train_data)} | Validation split: {len(val_data)}")

    # 6. Training Arguments Configuration
    print("Setting up Trainer training arguments...")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=20,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        fp16=(device == "cuda" and not args.use_qlora),
        bf16=False,
        report_to="none"
    )

    # 7. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
    )

    # 8. Start Fine-Tuning
    print("Starting LoRA Fine-Tuning Loop...")
    trainer.train()

    # Save Fine-Tuned Adapter
    print(f"Fine-tuning complete! Saving adapter weights to: {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("=" * 60)
    print("TRAINING PROCESS COMPLETED SUCCESSFULLY")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA Fine-Tuning script for Stage 1 Architect Agent")
    parser.add_argument("--dataset_path", type=str, default="data/dataset_1000_architect.jsonl", help="Path to JSONL dataset")
    parser.add_argument("--base_model", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0", help="HuggingFace base model name")
    parser.add_argument("--output_dir", type=str, default="model/lora-architect", help="Directory to save fine-tuned model")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per GPU device")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank parameter")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha parameter")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout rate")
    parser.add_argument("--use_qlora", action="store_true", default=True, help="Use 4-bit QLoRA quantization")
    parser.add_argument("--max_length", type=int, default=512, help="Max context token length")
    
    # In practice we parse command line arguments
    args = parser.parse_args(args=[] if 'ipykernel' in sys.modules else None)
    train_lora(args)
