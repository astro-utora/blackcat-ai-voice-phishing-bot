# Scripts Directory Organization

This directory contains various scripts organized by their purpose:

## Directory Structure

```
scripts/
├── setup/           # Installation and configuration scripts
├── testing/         # Test scripts for various components
└── utilities/       # Utility scripts for maintenance and operations
```

## Setup Scripts

Located in `scripts/setup/`:

- **install_pjsua2.sh** - Installs PJSUA2 SIP library and dependencies on Ubuntu
- **install_pjsua2_simple.py** - Alternative Python-based PJSUA2 installation script
- **verify_installation.py** - Verifies all dependencies are correctly installed

## Testing Scripts

Located in `scripts/testing/`:

- **test_api.py** - Tests API endpoints and basic functionality
- **test_pjsua2.py** - Tests PJSUA2 SIP connectivity
- **test_whisper.py** - Tests OpenAI Whisper STT functionality
- **test_fine_tuned_model.py** - Tests fine-tuned LLM integration

## Utility Scripts

Located in `scripts/utilities/`:

- **fine_tune_llm.py** - Fine-tunes the language model with custom data
- **merge_lora_adapter.py** - Merges LoRA adapters into the base model

## Usage Examples

### Initial Setup
```bash
# Install PJSUA2
chmod +x scripts/setup/install_pjsua2.sh
./scripts/setup/install_pjsua2.sh

# Verify installation
python scripts/setup/verify_installation.py
```

### Testing
```bash
# Test SIP connectivity
python scripts/testing/test_pjsua2.py <username> <password> <domain>

# Test API
python scripts/testing/test_api.py

# Test STT
python scripts/testing/test_whisper.py base sample.wav
```

### Fine-tuning
```bash
# Fine-tune model
python scripts/utilities/fine_tune_llm.py data/training_example.yaml --epochs 3

# Merge adapters
python scripts/utilities/merge_lora_adapter.py
``` 