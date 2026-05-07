# Voice Cloning Guide

This guide explains how to use voice cloning with the AI Voice Agent to create more realistic and personalized interactions.

## Overview

The AI Voice Agent uses Coqui TTS XTTS v2, which supports zero-shot voice cloning. This means you can clone a voice using just a short audio sample (typically 10-30 seconds) without training a new model.

## Requirements

### Audio File Requirements

For best results, your voice samples should meet these criteria:

- **Format**: WAV file (16-bit PCM)
- **Sample Rate**: 22050 Hz or higher (will be resampled automatically)
- **Duration**: 10-30 seconds of clear speech
- **Quality**: 
  - Clean recording without background noise
  - Single speaker only
  - No music or effects
  - Consistent volume level

### Preparing Voice Samples

1. **Recording Tips**:
   - Use a good quality microphone
   - Record in a quiet environment
   - Maintain consistent distance from microphone
   - Speak naturally with varied intonation
   - Include different phonemes and speaking styles

2. **Sample Content**:
   - Include various emotions (neutral, happy, questioning)
   - Use sentences with different lengths
   - Cover common phonemes in your language
   - Avoid whispering or shouting

3. **Processing Audio** (if needed):
   ```bash
   # Convert to WAV format
   ffmpeg -i input.mp3 -ar 22050 -ac 1 -c:a pcm_s16le output.wav
   
   # Trim audio to specific duration
   ffmpeg -i input.wav -ss 00:00:05 -t 00:00:20 -c copy output.wav
   
   # Normalize volume
   ffmpeg -i input.wav -af loudnorm output.wav
   
   # Remove background noise (using sox)
   sox input.wav output.wav noisered noise.prof 0.3
   ```

## Setup Instructions

### 1. Directory Structure

Create the voices directory in your data folder:

```bash
mkdir -p data/voices
```

Your directory structure should look like:
```
data/
├── voices/
│   ├── alex_voice.wav
│   ├── sarah_voice.wav
│   └── michael_voice.wav
├── personas.yaml
├── pretexts.yaml
└── ...
```

### 2. Add Voice Files

Place your WAV files in the `data/voices/` directory. The filename (without extension) will be used as the `voice_id`.

Example:
- `alex_voice.wav` → voice_id: `alex_voice`
- `sarah_professional.wav` → voice_id: `sarah_professional`

### 3. Configure Personas

Update your `personas.yaml` file to include the `voice_id` for each persona:

```yaml
personas:
  tech_support:
    name: "Alex Johnson"
    description: "Friendly technical support representative"
    voice_id: "alex_voice"  # References data/voices/alex_voice.wav
    voice_characteristics:
      pace: "moderate"
      tone: "helpful and patient"
    # ... other configuration
```

### 4. Hot Reload

The system automatically detects new voice files. Simply:
1. Add new WAV files to `data/voices/`
2. Update `personas.yaml` with the voice_id
3. The system will reload within seconds

## Advanced Configuration

### Multiple Voices per Persona

You can create persona variants with different voices:

```yaml
personas:
  sales_rep_male:
    name: "John Smith"
    voice_id: "john_voice"
    # ... configuration
    
  sales_rep_female:
    name: "Jane Smith"
    voice_id: "jane_voice"
    # ... configuration
```

### Fallback Behavior

If a voice file is not found or fails to load:
1. System logs a warning
2. Falls back to the default TTS voice
3. Call continues without interruption

### Performance Considerations

1. **First-Time Loading**: 
   - Initial voice cloning may take 2-3 seconds
   - Subsequent uses are faster (cached)

2. **Memory Usage**:
   - Each voice sample uses ~50-100MB GPU memory
   - Plan accordingly for multiple voices

3. **Quality vs Speed Trade-off**:
   - Longer samples (20-30s) = better quality
   - Shorter samples (10-15s) = faster processing

## Testing Voice Cloning

### 1. Test Script

Create `test_voice_cloning.py`:

```python
import asyncio
from app.services.tts_service import TTSService
import soundfile as sf

async def test_voice():
    # Initialize TTS
    tts = TTSService()
    await tts.initialize()
    
    # Set voice
    tts.set_speaker_voice("data/voices/alex_voice.wav")
    
    # Test synthesis
    text = "Hello, this is a test of voice cloning. How does my voice sound?"
    audio = await tts.synthesize_text(text, "test_session")
    
    # Save output
    sf.write("test_output.wav", audio, 16000)
    print("Saved to test_output.wav")

asyncio.run(test_voice())
```

### 2. API Testing

Test via API call:

```bash
curl -X POST http://localhost:8000/api/v1/calls/place \
  -H "Content-Type: application/json" \
  -d '{
    "phone_number": "1234567890",
    "persona_id": "tech_support",
    "pretext_id": "customer_survey"
  }'
```

## Troubleshooting

### Common Issues

1. **"Voice file not found"**
   - Check file exists in `data/voices/`
   - Verify filename matches voice_id exactly
   - Ensure .wav extension

2. **"Poor voice quality"**
   - Use longer, clearer samples
   - Remove background noise
   - Ensure single speaker only

3. **"Synthesis too slow"**
   - Reduce sample length to 15-20 seconds
   - Check GPU memory usage
   - Consider using smaller TTS model

### Debug Logging

Enable debug logging to troubleshoot:

```python
# In .env file
LOG_LEVEL=DEBUG
```

Check logs for:
- Voice file loading confirmations
- Synthesis timing information
- Fallback notifications

## Best Practices

1. **Voice Selection**:
   - Match voice to persona character
   - Consider target demographic
   - Test with actual phone calls

2. **Legal Compliance**:
   - Only use voices with proper consent
   - Document voice ownership
   - Follow local regulations

3. **Quality Assurance**:
   - Test each voice thoroughly
   - Get feedback from test calls
   - Monitor synthesis latency

4. **Maintenance**:
   - Regularly review voice quality
   - Update samples as needed
   - Keep backups of voice files

## Example Voices Library

Consider creating a voice library structure:

```
data/
└── voices/
    ├── professional/
    │   ├── male_professional_1.wav
    │   ├── female_professional_1.wav
    │   └── neutral_professional.wav
    ├── casual/
    │   ├── friendly_male.wav
    │   ├── friendly_female.wav
    │   └── youth_voice.wav
    └── regional/
        ├── southern_accent.wav
        ├── midwest_accent.wav
        └── neutral_accent.wav
```

## Integration with Personas

The voice cloning integrates seamlessly with the persona system:

1. **Automatic Loading**: Voices are loaded when personas are selected
2. **Hot Swapping**: Change voices mid-conversation if needed
3. **Fallback Safety**: System continues even if voice fails

## Next Steps

1. Collect high-quality voice samples
2. Create personas with matching voices
3. Test with real phone calls
4. Monitor performance metrics
5. Iterate based on feedback

Remember: Good voice cloning enhances realism but should always be used ethically and with proper consent. 