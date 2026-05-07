"""Test script for OpenAI Whisper STT functionality."""

import sys
import time
import numpy as np
import torch
import whisper
from loguru import logger


def test_whisper_installation():
    """Test if OpenAI Whisper is properly installed."""
    logger.info("Testing OpenAI Whisper installation...")
    
    try:
        # Check available models
        models = whisper.available_models()
        logger.success(f"Available models: {', '.join(models)}")
        return True
    except Exception as e:
        logger.error(f"Failed to check available models: {e}")
        return False


def test_model_loading(model_name="base"):
    """Test loading a Whisper model."""
    logger.info(f"Loading Whisper model '{model_name}'...")
    
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")
        
        start_time = time.time()
        model = whisper.load_model(model_name, device=device)
        load_time = time.time() - start_time
        
        logger.success(f"Model loaded successfully in {load_time:.2f} seconds")
        
        # Check if we can use FP16
        if device == "cuda":
            model = model.half()
            logger.info("Model converted to FP16 for GPU")
        
        return model
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return None


def test_transcription(model, sample_rate=16000, duration=3):
    """Test transcription with synthetic audio."""
    logger.info("Testing transcription with synthetic audio...")
    
    try:
        # Generate synthetic audio (silence with some noise)
        audio_length = sample_rate * duration
        audio_data = np.random.normal(0, 0.01, audio_length).astype(np.float32)
        
        # Add a simple tone
        t = np.linspace(0, duration, audio_length)
        frequency = 440  # A4 note
        audio_data += 0.1 * np.sin(2 * np.pi * frequency * t)
        
        # Normalize
        audio_data = audio_data / np.abs(audio_data).max()
        
        # Pad to 30 seconds as Whisper expects
        max_length = sample_rate * 30
        if len(audio_data) < max_length:
            audio_data = np.pad(audio_data, (0, max_length - len(audio_data)))
        
        logger.info(f"Audio shape: {audio_data.shape}")
        
        # Transcribe
        start_time = time.time()
        
        device = next(model.parameters()).device
        fp16 = str(device).startswith("cuda")
        
        result = model.transcribe(
            audio_data,
            fp16=fp16,
            language="en",
            task="transcribe",
            temperature=0.0,
            verbose=False
        )
        
        transcribe_time = time.time() - start_time
        
        logger.success(f"Transcription completed in {transcribe_time:.2f} seconds")
        logger.info(f"Detected language: {result.get('language', 'unknown')}")
        logger.info(f"Text: '{result['text'].strip()}'")
        
        if result.get("segments"):
            logger.info(f"Number of segments: {len(result['segments'])}")
            for i, seg in enumerate(result['segments'][:3]):  # Show first 3 segments
                logger.info(f"  Segment {i}: [{seg['start']:.2f}s - {seg['end']:.2f}s] '{seg['text'].strip()}'")
        
        return True
    except Exception as e:
        logger.error(f"Failed to transcribe: {e}")
        return False


def test_real_audio_file(model, audio_file=None):
    """Test transcription with a real audio file if provided."""
    if not audio_file:
        logger.info("No audio file provided, skipping real audio test")
        return True
    
    logger.info(f"Testing transcription with audio file: {audio_file}")
    
    try:
        import soundfile as sf
        
        # Load audio file
        audio_data, sample_rate = sf.read(audio_file)
        logger.info(f"Loaded audio: {sample_rate}Hz, {len(audio_data)/sample_rate:.2f} seconds")
        
        # Convert to mono if stereo
        if len(audio_data.shape) > 1:
            audio_data = audio_data.mean(axis=1)
        
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            import librosa
            audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=16000)
            sample_rate = 16000
            logger.info("Resampled to 16kHz")
        
        # Ensure float32
        audio_data = audio_data.astype(np.float32)
        
        # Transcribe
        start_time = time.time()
        
        device = next(model.parameters()).device
        fp16 = str(device).startswith("cuda")
        
        result = model.transcribe(
            audio_data,
            fp16=fp16,
            language="en",
            verbose=False
        )
        
        transcribe_time = time.time() - start_time
        
        logger.success(f"Transcription completed in {transcribe_time:.2f} seconds")
        logger.info(f"Text: '{result['text'].strip()}'")
        
        return True
    except Exception as e:
        logger.error(f"Failed to transcribe audio file: {e}")
        return False


def test_memory_usage(model):
    """Test GPU memory usage."""
    if not torch.cuda.is_available():
        logger.info("CUDA not available, skipping memory test")
        return True
    
    logger.info("Testing GPU memory usage...")
    
    try:
        # Get current memory usage
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3  # GB
        
        logger.info(f"GPU memory allocated: {allocated:.2f} GB")
        logger.info(f"GPU memory reserved: {reserved:.2f} GB")
        
        # Simulate multiple transcriptions
        logger.info("Simulating 5 consecutive transcriptions...")
        
        for i in range(5):
            # Generate random audio
            audio_data = np.random.randn(16000 * 30).astype(np.float32)
            
            result = model.transcribe(
                audio_data,
                fp16=True,
                language="en",
                verbose=False
            )
            
            allocated = torch.cuda.memory_allocated() / 1024**3
            logger.info(f"  After transcription {i+1}: {allocated:.2f} GB allocated")
        
        torch.cuda.empty_cache()
        final_allocated = torch.cuda.memory_allocated() / 1024**3
        logger.success(f"Final GPU memory allocated: {final_allocated:.2f} GB")
        
        return True
    except Exception as e:
        logger.error(f"Memory test failed: {e}")
        return False


def main():
    """Main test function."""
    logger.info("OpenAI Whisper Test Suite")
    logger.info("=" * 50)
    
    # Parse arguments
    model_name = sys.argv[1] if len(sys.argv) > 1 else "base"
    audio_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    # Run tests
    tests_passed = 0
    tests_total = 0
    
    # Test 1: Installation
    tests_total += 1
    if test_whisper_installation():
        tests_passed += 1
    
    # Test 2: Model loading
    tests_total += 1
    model = test_model_loading(model_name)
    if model:
        tests_passed += 1
        
        # Test 3: Synthetic transcription
        tests_total += 1
        if test_transcription(model):
            tests_passed += 1
        
        # Test 4: Real audio file (optional)
        if audio_file:
            tests_total += 1
            if test_real_audio_file(model, audio_file):
                tests_passed += 1
        
        # Test 5: Memory usage
        tests_total += 1
        if test_memory_usage(model):
            tests_passed += 1
    
    # Summary
    logger.info("=" * 50)
    logger.info(f"Tests passed: {tests_passed}/{tests_total}")
    
    if tests_passed == tests_total:
        logger.success("All tests passed! OpenAI Whisper is ready to use.")
        return 0
    else:
        logger.error("Some tests failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main()) 