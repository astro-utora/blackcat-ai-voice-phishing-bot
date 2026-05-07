"""Fine-tuning script for LLM models."""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Any
import yaml
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
from loguru import logger

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from app.core.config import settings


def load_training_data(yaml_path: str) -> Dict[str, Any]:
    """Load training data from YAML file."""
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    return data


def prepare_dataset(data: Dict[str, Any], tokenizer) -> Dataset:
    """Prepare dataset for fine-tuning."""
    conversations = []
    
    # Extract conversations from different sections
    if 'conversations' in data:
        for conv in data['conversations']:
            # Format conversation for training
            messages = []
            
            # Add system prompt if available
            if 'system' in conv:
                messages.append({"role": "system", "content": conv['system']})
            elif 'persona' in data:
                # Use persona as system prompt
                system_prompt = f"You are {data['persona']['name']}. {data['persona']['description']}"
                messages.append({"role": "system", "content": system_prompt})
            
            # Add conversation turns
            for turn in conv.get('turns', []):
                messages.append({"role": "user", "content": turn['user']})
                messages.append({"role": "assistant", "content": turn['assistant']})
            
            conversations.append(messages)
    
    # Tokenize conversations
    def tokenize_conversation(messages):
        # Format based on model type
        if "mistral" in settings.llm_model.lower():
            text = format_mistral_conversation(messages)
        elif "llama" in settings.llm_model.lower():
            text = format_llama_conversation(messages)
        else:
            text = format_default_conversation(messages)
        
        return tokenizer(
            text,
            truncation=True,
            max_length=2048,
            padding="max_length"
        )
    
    # Create dataset
    texts = [tokenize_conversation(conv) for conv in conversations]
    
    dataset_dict = {
        'input_ids': [t['input_ids'] for t in texts],
        'attention_mask': [t['attention_mask'] for t in texts]
    }
    
    return Dataset.from_dict(dataset_dict)


def format_mistral_conversation(messages: List[Dict]) -> str:
    """Format conversation for Mistral models."""
    text = ""
    for msg in messages:
        if msg["role"] == "system":
            text += f"<s>[INST] {msg['content']} [/INST]"
        elif msg["role"] == "user":
            text += f"[INST] {msg['content']} [/INST]"
        else:  # assistant
            text += f"{msg['content']}</s>"
    return text


def format_llama_conversation(messages: List[Dict]) -> str:
    """Format conversation for Llama models."""
    text = "<|begin_of_text|>"
    for msg in messages:
        text += f"<|start_header_id|>{msg['role']}<|end_header_id|>\n\n"
        text += f"{msg['content']}<|eot_id|>"
    return text


def format_default_conversation(messages: List[Dict]) -> str:
    """Default conversation formatting."""
    text = ""
    for msg in messages:
        text += f"{msg['role'].upper()}: {msg['content']}\n"
    return text


def fine_tune_model(
    model_name: str,
    training_data_path: str,
    output_dir: str,
    num_epochs: int = 3,
    learning_rate: float = 2e-5,
    batch_size: int = 4,
    use_lora: bool = True
):
    """Fine-tune the language model."""
    logger.info(f"Starting fine-tuning of {model_name}")
    
    # Load training data
    data = load_training_data(training_data_path)
    logger.info(f"Loaded training data from {training_data_path}")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # Configure LoRA if enabled
    if use_lora:
        logger.info("Configuring LoRA for efficient fine-tuning")
        
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,  # LoRA rank
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            bias="none"
        )
        
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    
    # Prepare dataset
    dataset = prepare_dataset(data, tokenizer)
    logger.info(f"Prepared dataset with {len(dataset)} examples")
    
    # Split dataset
    train_test_split = dataset.train_test_split(test_size=0.1)
    train_dataset = train_test_split['train']
    eval_dataset = train_test_split['test']
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=100,
        learning_rate=learning_rate,
        logging_dir=f"{output_dir}/logs",
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        gradient_checkpointing=True,
        gradient_accumulation_steps=4,
        report_to=["tensorboard"],
        push_to_hub=False,
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    # Train
    logger.info("Starting training...")
    trainer.train()
    
    # Save model
    logger.info(f"Saving fine-tuned model to {output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    # Save training info
    training_info = {
        'base_model': model_name,
        'training_data': training_data_path,
        'num_epochs': num_epochs,
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'use_lora': use_lora,
        'final_loss': trainer.state.log_history[-1].get('loss', 'N/A')
    }
    
    with open(f"{output_dir}/training_info.yaml", 'w') as f:
        yaml.dump(training_info, f)
    
    logger.info("Fine-tuning completed successfully!")
    
    return output_dir


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Fine-tune LLM for voice agent")
    parser.add_argument(
        "training_data",
        type=str,
        help="Path to YAML file containing training data"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=settings.llm_model,
        help="Base model to fine-tune"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/fine_tuned",
        help="Directory to save fine-tuned model"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Training batch size"
    )
    parser.add_argument(
        "--no-lora",
        action="store_true",
        help="Disable LoRA and fine-tune full model"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Run fine-tuning
    fine_tune_model(
        model_name=args.model,
        training_data_path=args.training_data,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        use_lora=not args.no_lora
    )


if __name__ == "__main__":
    main() 