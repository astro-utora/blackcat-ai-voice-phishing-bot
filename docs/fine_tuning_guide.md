# Fine-Tuning Guide for AI Voice Agent

This guide explains how to fine-tune the LLM component of your voice agent and integrate custom models.

## Overview

The AI Voice Agent supports fine-tuning the language model to better match your specific use cases, personas, and conversation styles. You can either use LoRA (Low-Rank Adaptation) for efficient fine-tuning or full model fine-tuning.

## Prerequisites

- GPU with sufficient memory (16GB+ recommended)
- Training data in YAML format
- Base model downloaded or accessible

## Step 1: Prepare Training Data

Create a YAML file with your training conversations:

```yaml
persona:
  name: "Your Agent Name"
  description: "Agent description"

conversations:
  - system: "System prompt for this conversation"
    turns:
      - user: "User message"
        assistant: "Agent response"
      - user: "Follow-up question"
        assistant: "Follow-up response"
```

See `data/training_example.yaml` for a complete example.

## Step 2: Fine-Tune the Model

### Option A: LoRA Fine-Tuning (Recommended)

```bash
# Fine-tune with LoRA (efficient, requires less memory)
python scripts/fine_tune_llm.py data/training_example.yaml \
    --model mistralai/Mistral-7B-Instruct-v0.2 \
    --output-dir models/fine_tuned_lora \
    --epochs 3 \
    --batch-size 4
```

### Option B: Full Model Fine-Tuning

```bash
# Full fine-tuning (requires more memory)
python scripts/fine_tune_llm.py data/training_example.yaml \
    --model mistralai/Mistral-7B-Instruct-v0.2 \
    --output-dir models/fine_tuned_full \
    --epochs 3 \
    --batch-size 2 \
    --no-lora
```

## Step 3: Prepare Model for vLLM

Since vLLM doesn't natively support LoRA adapters, you need to merge LoRA adapters with the base model:

```bash
# Merge LoRA adapter with base model
python scripts/merge_lora_adapter.py models/fine_tuned_lora \
    --base-model mistralai/Mistral-7B-Instruct-v0.2 \
    --output-path models/fine_tuned_merged
```

## Step 4: Configure the Voice Agent

Update your `.env` file to use the fine-tuned model:

```bash
# Enable fine-tuned model
USE_FINE_TUNED_LLM=true
FINE_TUNED_LLM_PATH=models/fine_tuned_merged

# Or use absolute path
FINE_TUNED_LLM_PATH=/path/to/your/fine_tuned_model
```

## Step 5: Test the Fine-Tuned Model

```bash
# Start the voice agent with fine-tuned model
python -m uvicorn app.main:app --reload

# Test with API
python scripts/test_api.py
```

## Training Tips

### 1. Data Quality
- Include diverse conversation examples
- Cover edge cases and error scenarios
- Maintain consistent persona traits
- Include appropriate responses to sensitive topics

### 2. Training Parameters
- **Learning Rate**: Start with 2e-5, reduce if loss spikes
- **Batch Size**: Larger = more stable, but requires more memory
- **Epochs**: 3-5 usually sufficient for conversation data
- **LoRA Rank**: 16-32 for most use cases

### 3. Monitoring Training
```bash
# View training logs
tensorboard --logdir models/fine_tuned/logs
```

## Advanced: Custom Personas

You can fine-tune different models for different personas:

```bash
# Tech support persona
python scripts/fine_tune_llm.py data/tech_support_training.yaml \
    --output-dir models/tech_support_model

# Sales persona  
python scripts/fine_tune_llm.py data/sales_training.yaml \
    --output-dir models/sales_model
```

Then dynamically load based on the persona:

```python
# In your custom code
if persona == "tech_support":
    model_path = "models/tech_support_model"
elif persona == "sales":
    model_path = "models/sales_model"
```

## Troubleshooting

### Out of Memory
- Reduce batch size
- Use LoRA instead of full fine-tuning
- Enable gradient checkpointing
- Use 8-bit or 4-bit quantization

### Poor Quality Results
- Add more training examples
- Adjust learning rate
- Check for overfitting (high train loss, low eval loss)
- Ensure training data matches intended use case

### Model Not Loading
- Verify model path is correct
- Check file permissions
- Ensure all model files are present
- Confirm tokenizer files are included

## Best Practices

1. **Version Control**: Keep track of training data and model versions
2. **Testing**: Always test fine-tuned models thoroughly before deployment
3. **Backup**: Keep the base model as fallback
4. **Documentation**: Document what each model was trained for
5. **Ethical Review**: Ensure fine-tuning doesn't bypass safety features

## Example Workflow

```bash
# 1. Create training data
nano data/custom_training.yaml

# 2. Fine-tune with LoRA
python scripts/fine_tune_llm.py data/custom_training.yaml \
    --output-dir models/custom_lora

# 3. Merge adapter
python scripts/merge_lora_adapter.py models/custom_lora \
    --base-model mistralai/Mistral-7B-Instruct-v0.2 \
    --output-path models/custom_merged

# 4. Update configuration
echo "USE_FINE_TUNED_LLM=true" >> .env
echo "FINE_TUNED_LLM_PATH=models/custom_merged" >> .env

# 5. Restart service
python -m uvicorn app.main:app --reload
``` 