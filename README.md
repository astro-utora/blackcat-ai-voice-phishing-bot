# AI Voice Agent - Vishing Bot for DEFCON 33

An AI-powered voice phishing bot with low-latency, full-duplex communication capabilities for the SEC competition.

## Key Features

- **Real-time AI Processing**: OpenAI Whisper (STT), Mistral/Llama 3 (LLM), coqui-tts XTTS v2 (TTS)
- **Production-Grade Telephony**: PJSUA2 SIP stack supporting any SIP-compliant PBX server
- **Policy Guard**: Real-time PII redaction and fear phrase blocking
- **Performance Optimized**: p95 latency ≤ 700ms, barge-in ≤ 300ms
- **Hot-reload Configuration**: Dynamic loading of personas and pretexts

## Requirements

| Component | Specification |
|-----------|--------------|
| Hardware | Dual RTX 5090 (32GB VRAM) |
| OS | Ubuntu 22.04 |
| Python | 3.11 |
| CUDA | 12.8.1 |

## Quick Start

### 1. Clone & Setup Environment

```bash
git clone <repository-url>
cd voice-phishing-bot-Defcon33

# Create virtual environment
python3.11 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install PJSUA2 (required for SIP/VoIP)
chmod +x scripts/setup/install_pjsua2.sh
./scripts/setup/install_pjsua2.sh

# Install Python dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your SIP credentials
```

### 2. Setup SIP Server

The AI Voice Agent requires a SIP server for telephony. You can use:

#### Option A: Built-in Asterisk (Ubuntu/Linux)
```bash
# Install Asterisk (automatically done by run.sh on EC2)
sudo apt update
sudo apt install -y asterisk

# Copy provided configuration
sudo cp config/sip.conf /etc/asterisk/
sudo cp config/extensions.conf /etc/asterisk/

# Restart Asterisk
sudo systemctl restart asterisk

# Verify Asterisk is running
sudo systemctl status asterisk
```

#### Option B: Use Existing PBX
Configure your `.env` file with your PBX credentials:
```bash
SIP_USERNAME=your-extension
SIP_PASSWORD=your-password
SIP_DOMAIN=your-pbx-domain.com
SIP_PROXY=your-pbx-proxy.com  # Optional, defaults to SIP_DOMAIN
SIP_PORT=5060  # Standard SIP port
```

### 3. Configure Data Files

Add configuration files to the `data/` directory:
- `personas.yaml` - AI personality definitions
- `pretexts.yaml` - Conversation objectives
- `phone_numbers.xlsx` - Target phone numbers
- `spoof_numbers.xlsx` - Caller ID numbers
- `pii_keywords.txt` - Blocked PII terms
- `fear_phrases.txt` - Prohibited phrases

### 4. Run the Application

```bash
# Use the provided run script (handles environment setup)
./run.sh

# Or manually start the AI Voice Agent
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

# Optional: Start monitoring services
prometheus --config.file=config/prometheus.yml
grafana-server
```

#### Connecting SIP Clients

Configure your SIP phone/softphone with:
- **Server**: Your server's IP address or domain
- **Username**: As configured in `sip.conf` or your PBX
- **Password**: As configured in `sip.conf` or your PBX
- **Port**: 5060 (standard SIP port)

For testing with Bria or other SIP clients:
1. Create an account with the credentials from your SIP configuration
2. Register to the SIP server
3. The AI agent will handle incoming calls automatically

## Testing

```bash
# Verify installation
python scripts/setup/verify_installation.py

# Test PJSUA2 connection
python scripts/testing/test_pjsua2.py <sip_user> <sip_pass> <sip_domain> [sip_proxy]

# Test API endpoints
python scripts/testing/test_api.py

# Test STT functionality
python scripts/testing/test_whisper.py [model_name] [audio_file]
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/health` | GET | Health check |
| `/api/v1/calls/place` | POST | Place outbound call |
| `/api/v1/calls` | GET | List active calls |
| `/api/v1/calls/{call_id}` | GET | Get call details |
| `/api/v1/calls/{call_id}` | DELETE | End a call |
| `/api/v1/metrics/system` | GET | System metrics |
| `/metrics` | GET | Prometheus metrics |

## Project Structure

```
voice-phishing-bot-Defcon33/
├── app/                    # Main application code
│   ├── api/               # API endpoints
│   ├── core/              # Core configuration
│   ├── middleware/        # Policy guard middleware
│   ├── models/            # Data models
│   ├── services/          # AI services (STT, LLM, TTS, SIP)
│   └── main.py            # FastAPI application
├── data/                  # Configuration files (hot-reloaded)
├── docs/                  # Documentation
├── scripts/               # Utility scripts
│   ├── setup/             # Installation scripts
│   ├── testing/           # Test scripts
│   └── utilities/         # Utility scripts
├── tests/                 # Unit tests
└── config/                # Configuration files
```

## Performance Monitoring

Access Grafana dashboard at `http://localhost:3000` and import `config/grafana_dashboard.json`.

Key metrics tracked:
- Round-trip latency (p95)
- Component latencies (STT, LLM, TTS)
- Active calls and success rate
- GPU utilization
- Barge-in events

## Fine-tuning

```bash
# Fine-tune with LoRA
python scripts/utilities/fine_tune_llm.py data/training_example.yaml --epochs 3

# Use fine-tuned model
echo "USE_FINE_TUNED_LLM=true" >> .env
echo "FINE_TUNED_LLM_PATH=models/fine_tuned_merged" >> .env
```

## PBX Configuration Examples

The system works with any SIP-compliant PBX server:

```bash
# Asterisk
SIP_USERNAME=1001
SIP_PASSWORD=secret
SIP_DOMAIN=pbx.example.com

# FreeSWITCH
SIP_USERNAME=user@domain.com
SIP_PASSWORD=password
SIP_DOMAIN=domain.com

# Generic SIP Provider
SIP_USERNAME=yourusername
SIP_PASSWORD=yourpassword
SIP_DOMAIN=sip.provider.com
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| GPU Memory Issues | Ensure models are split across GPUs as configured |
| High Latency | Check GPU utilization and network connectivity |
| SIP Connection Failed | Verify credentials with `test_pjsua2.py`, check firewall rules |
| Models Not Loading | Ensure sufficient GPU memory and correct model names |
| PJSUA2 Installation | Check system dependencies, see installation script output |
| Asterisk Not Starting | Check logs with `sudo journalctl -u asterisk`, verify config syntax |
| No Audio | Check NAT settings, enable STUN server in `.env` |
| Registration Failed | Verify SIP credentials match between `.env` and `sip.conf` |

## Ethical Safeguards

The system includes multiple ethical safeguards:
- Real-time PII detection and redaction
- Fear phrase blocking
- Audit trail of all policy violations
- Clear identification when asked
- No manipulation or coercion tactics

## Documentation

- [Architecture & Design](docs/vishing_plan_v0.1.md)
- [Fine-Tuning Guide](docs/fine_tuning_guide.md)
- [Voice Cloning Guide](docs/voice_cloning_guide.md)
- [WhisperX to Whisper Migration](docs/whisperx_to_whisper_migration.md)

## License

This project is for educational and competition purposes only. 