import torch
import pandas as pd
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
import yaml
from pathlib import Path
from datetime import datetime
import os

class PriceDataset(torch.utils.data.Dataset):
    def __init__(self, texts, prices, tokenizer, max_length):
        self.texts = texts
        self.prices = prices
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        price = float(self.prices[idx])
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(price, dtype=torch.float32)
        }

class PriceRegressionModel(torch.nn.Module):
    def __init__(self, base_model, hidden_size):
        super().__init__()
        self.base_model = base_model
        self.regressor = torch.nn.Linear(hidden_size, 1)
    
    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        hidden_states = outputs.hidden_states[-1]
        pooled = hidden_states[:, -1, :]
        predictions = self.regressor(pooled).squeeze(-1)
        
        loss = None
        if labels is not None:
            numerator = torch.abs(predictions - labels)
            denominator = (torch.abs(labels) + torch.abs(predictions)) / 2
            loss = torch.mean(numerator / (denominator + 1e-8))
        
        return {'loss': loss, 'logits': predictions} if loss is not None else {'logits': predictions}

def train_qlora(config):
    train_df = pd.read_csv('dataset/train_preprocessed.csv')
    train_df = train_df.sample(frac=0.15, random_state=42)
    
    texts = train_df[config['data']['text_col']].tolist()
    prices = train_df[config['data']['target_col']].tolist()
    
    split_idx = int(0.8 * len(texts))
    train_texts, val_texts = texts[:split_idx], texts[split_idx:]
    train_prices, val_prices = prices[:split_idx], prices[split_idx:]
    
    tokenizer = AutoTokenizer.from_pretrained(config['model']['name'], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        config['model']['name'],
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
    
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model)
    
    lora_config = LoraConfig(
        r=config['model']['lora_r'],
        lora_alpha=config['model']['lora_alpha'],
        target_modules=config['model']['target_modules'],
        lora_dropout=config['model']['lora_dropout'],
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    base_model = get_peft_model(base_model, lora_config)
    
    model = PriceRegressionModel(base_model, base_model.config.hidden_size)
    
    train_dataset = PriceDataset(train_texts, train_prices, tokenizer, config['data']['max_text_length'])
    val_dataset = PriceDataset(val_texts, val_prices, tokenizer, config['data']['max_text_length'])
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config['training']['output_dir']) / f"qlora_{timestamp}"
    
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config['training']['num_epochs'],
        per_device_train_batch_size=config['training']['per_device_batch_size'],
        per_device_eval_batch_size=config['training']['per_device_batch_size'],
        gradient_accumulation_steps=config['training']['gradient_accumulation_steps'],
        learning_rate=config['training']['learning_rate'],
        warmup_ratio=config['training']['warmup_ratio'],
        fp16=config['training']['fp16'],
        max_grad_norm=config['training']['max_grad_norm'],
        logging_steps=config['training']['logging_steps'],
        save_steps=config['training']['save_steps'],
        eval_steps=config['training']['eval_steps'],
        evaluation_strategy="steps",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        gradient_checkpointing=True,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    
    trainer.train()
    
    trainer.save_model(output_dir / "final_model")
    tokenizer.save_pretrained(output_dir / "final_model")
    
    print(f"Model saved to {output_dir}")
    return str(output_dir)

def predict_qlora(model_path, output_path, config):
    test_df = pd.read_csv('dataset/test_preprocessed.csv')
    texts = test_df[config['data']['text_col']].tolist()
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
    
    model = PriceRegressionModel(base_model, base_model.config.hidden_size)
    model.eval()
    
    predictions = []
    batch_size = 4
    
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            encodings = tokenizer(
                batch_texts,
                max_length=config['data']['max_text_length'],
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encodings['input_ids'].to(model.base_model.device)
            attention_mask = encodings['attention_mask'].to(model.base_model.device)
            
            outputs = model(input_ids, attention_mask)
            batch_predictions = outputs['logits'].cpu().numpy()
            predictions.extend(batch_predictions)
    
    predictions = np.array(predictions)
    predictions = np.maximum(predictions, 0)
    
    output_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': predictions
    })
    output_df.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")
    return predictions

if __name__ == "__main__":
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    model_dir = train_qlora(config)
    model_path = Path(model_dir) / 'final_model'
    predict_qlora(model_path, Path(model_dir) / 'predictions.csv', config)