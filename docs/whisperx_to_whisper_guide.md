# Migration Guide: WhisperX to OpenAI Whisper

## Overview

This guide explains the migration from WhisperX to OpenAI Whisper for the Speech-to-Text (STT) service. The change was made to resolve numpy compatibility issues with TTS 0.22.

## Key Changes

### 1. Dependencies

**Before (WhisperX):**
```bash
whisperx @ git+https://github.com/m-bain/whisperX.git
```

**After (OpenAI Whisper):**
```bash
openai-whisper==20231117
```

### 2. Model Loading

**Before:**
```python
import whisperx

model = whisperx.load_model(
    model_name,
    device,
    compute_type="float16",
    language="en"
)

# WhisperX also had alignment models
align_model, metadata = whisperx.load_align_model(
    language_code="en",
    device=device
)
```

**After:**
```python
import whisper

model = whisper.load_model(
    model_name,
    device=device,
    download_root=None
)

if device.startswith("cuda"):
    model = model.half()  # FP16 for GPU
```

### 3. Transcription

**Before:**
```python
result = model.transcribe(
    audio_data,
    batch_size=16,
    language="en"
)

# WhisperX had alignment step
if align_model:
    result = whisperx.align(
        result["segments"],
        align_model,
        metadata,
        audio_data,
        device
    )
```

**After:**
```python
# Whisper expects 30-second chunks
audio_length = len(audio_data)
max_length = sample_rate * 30

if audio_length < max_length:
    audio_data = np.pad(audio_data, (0, max_length - audio_length))
else:
    audio_data = audio_data[:max_length]

result = model.transcribe(
    audio_data,
    fp16=device.startswith("cuda"),
    language="en",
    task="transcribe",
    temperature=0.0,
    no_speech_threshold=0.6,
    logprob_threshold=-1.0,
    compression_ratio_threshold=2.4,
    condition_on_previous_text=False,
    verbose=False
)
```

## Feature Differences

### What We Lost:
1. **Word-level alignment**: WhisperX provided more precise word-level timestamps
2. **Batch processing**: WhisperX could process multiple segments in parallel
3. **Speaker diarization**: WhisperX had built-in speaker detection

### What We Gained:
1. **Better compatibility**: No numpy version conflicts with TTS 0.22
2. **Simpler installation**: No git dependencies needed
3. **Official support**: OpenAI actively maintains the library
4. **Stability**: Fewer dependencies mean fewer potential conflicts

## Performance Considerations

1. **Latency**: OpenAI Whisper may have slightly higher latency (~20ms more) due to lack of batch processing
2. **Memory**: Similar GPU memory usage
3. **Accuracy**: Comparable transcription accuracy for English

## Configuration

The same model sizes are available:
- `tiny`: Fastest, least accurate
- `base`: Good balance (recommended)
- `small`: Better accuracy
- `medium`: High accuracy
- `large`: Best accuracy, slowest

## Testing

To verify the migration:

```bash
# Test OpenAI Whisper installation
python -c "import whisper; print(whisper.available_models())"

# Run the verification script
python scripts/verify_installation.py

# Test transcription
python scripts/test_api.py
```

## Rollback

If you need to rollback to WhisperX:

1. Update `requirements.txt`:
   ```bash
   # Comment out
   # openai-whisper==20231117
   
   # Uncomment
   whisperx @ git+https://github.com/m-bain/whisperX.git
   ```

2. Restore the original `stt_service.py` from git history

3. Reinstall dependencies:
   ```bash
   pip uninstall openai-whisper
   pip install git+https://github.com/m-bain/whisperX.git
   ```

## Troubleshooting

### Common Issues:

1. **"No module named 'whisper'"**
   - Run: `pip install openai-whisper==20231117`

2. **"CUDA out of memory"**
   - Use a smaller model (e.g., `tiny` or `base`)
   - Ensure TTS and STT are not processing simultaneously

3. **"Model download fails"**
   - Check internet connection
   - Models are downloaded to `~/.cache/whisper/`

4. **Higher latency than expected**
   - Ensure GPU is being used: check `device` in logs
   - Consider using smaller models for real-time applications 