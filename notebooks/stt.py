#!/usr/bin/env python3
"""
Realistic Speech-to-Text Testing Notebook
Convert to Jupyter notebook using: jupytext --to notebook test_stt_realistic.py

This script tests the STT components in a realistic way, simulating actual voice call scenarios.
"""

# %% [markdown]
# # Speech-to-Text Testing Notebook
# 
# This notebook provides a realistic testing environment for the speech-to-text components
# of the voice agent system. It simulates real-world scenarios including:
# - Live microphone input
# - VAD (Voice Activity Detection) processing
# - Whisper transcription with timing analysis
# - Simulated phone call audio processing

# %% imports
import asyncio
import time
import numpy as np
import sounddevice as sd
import whisper
import webrtcvad
from collections import deque
import matplotlib.pyplot as plt
from IPython.display import Audio, display
import torch
import warnings
warnings.filterwarnings('ignore')

# %% [markdown]
# ## Configuration

# %% config
# Audio settings (matching app configuration)
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_DURATION_MS = 30
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)

# VAD settings
VAD_AGGRESSIVENESS = 2  # 0-3, higher = more aggressive
SPEECH_TIMEOUT_MS = 500
MIN_SPEECH_DURATION_MS = 200

# STT settings
WHISPER_MODEL = "base"  # Options: tiny, base, small, medium, large
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Configuration:")
print(f"  Sample rate: {SAMPLE_RATE} Hz")
print(f"  Chunk size: {CHUNK_SIZE} samples ({CHUNK_DURATION_MS} ms)")
print(f"  Device: {DEVICE}")
print(f"  Whisper model: {WHISPER_MODEL}")

# %% [markdown]
# ## Helper Classes

# %% vad_processor
class VADProcessor:
    """Simplified VAD processor for testing."""
    
    def __init__(self, aggressiveness=2):
        self.vad = webrtcvad.Vad(aggressiveness)
        self.speech_buffer = deque()
        self.is_speech_active = False
        self.speech_start_time = None
        self.last_speech_time = None
        
    def process_frame(self, frame_bytes, timestamp):
        """Process a single audio frame."""
        is_speech = self.vad.is_speech(frame_bytes, SAMPLE_RATE)
        
        if is_speech:
            if not self.is_speech_active:
                self.is_speech_active = True
                self.speech_start_time = timestamp
                self.speech_buffer.clear()
                print(f"[VAD] Speech started at {timestamp:.2f}s")
            
            self.speech_buffer.append(frame_bytes)
            self.last_speech_time = timestamp
            
        elif self.is_speech_active:
            # Check for end of speech
            silence_duration = (timestamp - self.last_speech_time) * 1000
            if silence_duration >= SPEECH_TIMEOUT_MS:
                # Speech ended
                duration = timestamp - self.speech_start_time
                if duration * 1000 >= MIN_SPEECH_DURATION_MS:
                    print(f"[VAD] Speech ended at {timestamp:.2f}s (duration: {duration:.2f}s)")
                    return self._get_speech_audio()
                else:
                    print(f"[VAD] Speech too short ({duration*1000:.0f}ms), ignoring")
                
                self.is_speech_active = False
                self.speech_buffer.clear()
        
        return None
    
    def _get_speech_audio(self):
        """Get the complete speech audio."""
        if not self.speech_buffer:
            return None
        
        # Concatenate all frames
        audio_bytes = b''.join(self.speech_buffer)
        audio_array = np.frombuffer(audio_bytes, dtype=np.int16)
        
        # Convert to float32 for Whisper
        audio_float = audio_array.astype(np.float32) / 32768.0
        
        return audio_float

# %% stt_processor
class STTProcessor:
    """Whisper-based STT processor."""
    
    def __init__(self, model_name="base"):
        print(f"Loading Whisper model '{model_name}'...")
        self.model = whisper.load_model(model_name, device=DEVICE)
        print(f"Model loaded on {DEVICE}")
        
    def transcribe(self, audio_data):
        """Transcribe audio data."""
        start_time = time.time()
        
        # Ensure proper format
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)
        
        # Normalize if needed
        if np.abs(audio_data).max() > 1.0:
            audio_data = audio_data / np.abs(audio_data).max()
        
        # Transcribe
        result = self.model.transcribe(
            audio_data,
            fp16=(DEVICE == "cuda"),
            language="en",
            task="transcribe",
            temperature=0.0,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
            condition_on_previous_text=False,
            word_timestamps=True
        )
        
        transcription_time = (time.time() - start_time) * 1000
        
        return {
            'text': result['text'].strip(),
            'segments': result.get('segments', []),
            'language': result.get('language', 'en'),
            'transcription_time_ms': transcription_time
        }

# %% [markdown]
# ## Test Functions

# %% test_synthetic
def test_synthetic_speech():
    """Test with synthetic speech patterns."""
    print("\n=== Testing with Synthetic Speech ===")
    
    # Generate synthetic speech-like signal
    duration = 3.0
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration))
    
    # Create a modulated signal that resembles speech
    carrier = 200 + 50 * np.sin(2 * np.pi * 3 * t)  # Varying pitch
    modulation = 0.5 + 0.5 * np.sin(2 * np.pi * 5 * t)  # Amplitude modulation
    
    audio = modulation * np.sin(2 * np.pi * carrier * t)
    
    # Add some noise
    noise = np.random.normal(0, 0.05, audio.shape)
    audio = audio + noise
    
    # Normalize
    audio = audio / np.abs(audio).max()
    
    # Convert to int16 for VAD
    audio_int16 = (audio * 32767).astype(np.int16)
    
    print(f"Generated {duration}s of synthetic audio")
    
    # Process through VAD
    vad = VADProcessor(VAD_AGGRESSIVENESS)
    
    frame_count = 0
    for i in range(0, len(audio_int16), CHUNK_SIZE):
        frame = audio_int16[i:i + CHUNK_SIZE]
        if len(frame) < CHUNK_SIZE:
            frame = np.pad(frame, (0, CHUNK_SIZE - len(frame)))
        
        timestamp = i / SAMPLE_RATE
        speech_audio = vad.process_frame(frame.tobytes(), timestamp)
        
        if speech_audio is not None:
            print(f"VAD detected speech segment with {len(speech_audio)} samples")
        
        frame_count += 1
    
    print(f"Processed {frame_count} frames")
    
    # Display audio
    display(Audio(audio, rate=SAMPLE_RATE))
    
    # Plot waveform
    plt.figure(figsize=(12, 4))
    plt.plot(t[:1000], audio[:1000])
    plt.title("Synthetic Speech Signal (first 1000 samples)")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.show()

# %% test_microphone
async def test_microphone_input(duration=10):
    """Test with live microphone input."""
    print(f"\n=== Testing with Microphone Input ({duration}s) ===")
    print("Speak into your microphone...")
    
    # Initialize processors
    vad = VADProcessor(VAD_AGGRESSIVENESS)
    stt = STTProcessor(WHISPER_MODEL)
    
    # Audio buffer
    audio_buffer = []
    transcriptions = []
    
    def audio_callback(indata, frames, time_info, status):
        """Callback for audio stream."""
        if status:
            print(f"Audio callback status: {status}")
        
        # Convert to int16
        audio_int16 = (indata[:, 0] * 32767).astype(np.int16)
        audio_buffer.extend(audio_int16.tolist())
    
    # Start audio stream
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        callback=audio_callback,
        blocksize=CHUNK_SIZE
    ):
        start_time = time.time()
        
        while (time.time() - start_time) < duration:
            await asyncio.sleep(0.1)
            
            # Process accumulated audio
            if len(audio_buffer) >= CHUNK_SIZE:
                # Get chunk
                chunk = np.array(audio_buffer[:CHUNK_SIZE], dtype=np.int16)
                audio_buffer[:CHUNK_SIZE] = []
                
                # Process with VAD
                timestamp = time.time() - start_time
                speech_audio = vad.process_frame(chunk.tobytes(), timestamp)
                
                if speech_audio is not None:
                    # Transcribe
                    print("\nTranscribing speech segment...")
                    result = stt.transcribe(speech_audio)
                    
                    if result['text']:
                        print(f"Transcription: '{result['text']}'")
                        print(f"Transcription time: {result['transcription_time_ms']:.0f}ms")
                        transcriptions.append(result)
    
    print(f"\nRecording complete. Captured {len(transcriptions)} speech segments.")
    return transcriptions

# %% test_pipeline
def test_full_pipeline():
    """Test the complete STT pipeline with timing analysis."""
    print("\n=== Testing Full STT Pipeline ===")
    
    # Initialize components
    vad = VADProcessor(VAD_AGGRESSIVENESS)
    stt = STTProcessor(WHISPER_MODEL)
    
    # Generate test audio with speech-like characteristics
    duration = 5.0
    sample_count = int(SAMPLE_RATE * duration)
    
    # Create segments of "speech" and silence
    audio = np.zeros(sample_count)
    
    # Speech segment 1 (0.5s - 2s)
    t1 = np.arange(int(0.5 * SAMPLE_RATE), int(2.0 * SAMPLE_RATE)) / SAMPLE_RATE
    audio[int(0.5 * SAMPLE_RATE):int(2.0 * SAMPLE_RATE)] = (
        0.3 * np.sin(2 * np.pi * 200 * t1) * (1 + 0.5 * np.sin(2 * np.pi * 5 * (t1 - 0.5)))
    )
    
    # Speech segment 2 (2.5s - 4s)
    t2 = np.arange(int(2.5 * SAMPLE_RATE), int(4.0 * SAMPLE_RATE)) / SAMPLE_RATE
    audio[int(2.5 * SAMPLE_RATE):int(4.0 * SAMPLE_RATE)] = (
        0.3 * np.sin(2 * np.pi * 250 * t2) * (1 + 0.3 * np.sin(2 * np.pi * 7 * (t2 - 2.5)))
    )
    
    # Add noise
    audio += np.random.normal(0, 0.02, audio.shape)
    
    # Convert to int16
    audio_int16 = (audio * 32767).astype(np.int16)
    
    # Process through pipeline
    print("Processing audio through VAD...")
    
    speech_segments = []
    frame_times = []
    
    for i in range(0, len(audio_int16), CHUNK_SIZE):
        frame_start = time.time()
        
        frame = audio_int16[i:i + CHUNK_SIZE]
        if len(frame) < CHUNK_SIZE:
            frame = np.pad(frame, (0, CHUNK_SIZE - len(frame)))
        
        timestamp = i / SAMPLE_RATE
        speech_audio = vad.process_frame(frame.tobytes(), timestamp)
        
        frame_time = (time.time() - frame_start) * 1000
        frame_times.append(frame_time)
        
        if speech_audio is not None:
            print(f"\nVAD detected speech at {timestamp:.2f}s")
            
            # Transcribe
            trans_start = time.time()
            result = stt.transcribe(speech_audio)
            trans_time = (time.time() - trans_start) * 1000
            
            speech_segments.append({
                'timestamp': timestamp,
                'audio': speech_audio,
                'transcription': result,
                'vad_latency_ms': np.mean(frame_times),
                'stt_latency_ms': trans_time
            })
            
            print(f"STT latency: {trans_time:.0f}ms")
    
    # Display results
    print(f"\n=== Pipeline Results ===")
    print(f"Total frames processed: {len(frame_times)}")
    print(f"Average VAD latency: {np.mean(frame_times):.2f}ms")
    print(f"Speech segments detected: {len(speech_segments)}")
    
    # Plot audio with detected segments
    plt.figure(figsize=(12, 6))
    
    plt.subplot(2, 1, 1)
    t = np.arange(len(audio)) / SAMPLE_RATE
    plt.plot(t, audio)
    plt.title("Test Audio Signal")
    plt.ylabel("Amplitude")
    plt.grid(True)
    
    # Mark speech segments
    for i, seg in enumerate(speech_segments):
        plt.axvline(x=seg['timestamp'], color='red', linestyle='--', alpha=0.7, label=f'Speech {i+1}')
    
    plt.subplot(2, 1, 2)
    plt.plot(frame_times)
    plt.title("VAD Processing Latency")
    plt.xlabel("Frame Number")
    plt.ylabel("Latency (ms)")
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    return speech_segments

# %% test_realistic_scenario
async def test_realistic_phone_scenario():
    """Simulate a realistic phone call scenario."""
    print("\n=== Realistic Phone Call Simulation ===")
    
    # Initialize components
    vad = VADProcessor(VAD_AGGRESSIVENESS)
    stt = STTProcessor(WHISPER_MODEL)
    
    # Simulate conversation flow
    conversation = []
    
    print("Simulating phone call conversation...")
    
    # Test phrases that might be spoken
    test_phrases = [
        "Hello, this is John from customer service",
        "I'm calling about your account",
        "Can you please verify your account number",
        "Thank you for that information",
        "Is there anything else I can help you with today"
    ]
    
    # Generate simple audio for each phrase (in real scenario, use TTS or recordings)
    for phrase in test_phrases:
        print(f"\nSimulating: '{phrase}'")
        
        # Simulate speech duration based on phrase length
        speech_duration = len(phrase) * 0.05  # Rough estimate
        
        # Generate mock audio
        samples = int(SAMPLE_RATE * speech_duration)
        t = np.linspace(0, speech_duration, samples)
        
        # Simple modulated tone
        audio = 0.3 * np.sin(2 * np.pi * 200 * t) * (1 + 0.3 * np.sin(2 * np.pi * 5 * t))
        audio += np.random.normal(0, 0.02, audio.shape)
        
        # Add silence padding
        silence_before = np.zeros(int(SAMPLE_RATE * 0.5))
        silence_after = np.zeros(int(SAMPLE_RATE * 0.5))
        full_audio = np.concatenate([silence_before, audio, silence_after])
        
        # Convert to int16
        audio_int16 = (full_audio * 32767).astype(np.int16)
        
        # Process
        segment_start = time.time()
        
        for i in range(0, len(audio_int16), CHUNK_SIZE):
            frame = audio_int16[i:i + CHUNK_SIZE]
            if len(frame) < CHUNK_SIZE:
                frame = np.pad(frame, (0, CHUNK_SIZE - len(frame)))
            
            timestamp = i / SAMPLE_RATE
            speech_audio = vad.process_frame(frame.tobytes(), timestamp)
            
            if speech_audio is not None:
                # Transcribe
                result = stt.transcribe(speech_audio)
                
                conversation.append({
                    'intended': phrase,
                    'transcribed': result['text'],
                    'latency_ms': result['transcription_time_ms'],
                    'timestamp': time.time() - segment_start
                })
                
                print(f"Transcribed: '{result['text']}'")
                print(f"Latency: {result['transcription_time_ms']:.0f}ms")
        
        # Simulate pause between utterances
        await asyncio.sleep(0.5)
    
    # Summary
    print("\n=== Conversation Summary ===")
    total_latency = sum(turn['latency_ms'] for turn in conversation)
    avg_latency = total_latency / len(conversation) if conversation else 0
    
    print(f"Total turns: {len(conversation)}")
    print(f"Average STT latency: {avg_latency:.0f}ms")
    print(f"Target latency: 700ms (from config)")
    print(f"Performance: {'✓ PASS' if avg_latency < 700 else '✗ FAIL'}")
    
    return conversation

# %% main
async def main():
    """Run all tests."""
    print("Starting Speech-to-Text Testing Suite")
    print("=" * 50)
    
    # 1. Test synthetic speech
    test_synthetic_speech()
    
    # 2. Test full pipeline
    pipeline_results = test_full_pipeline()
    
    # 3. Test realistic scenario
    conversation_results = await test_realistic_phone_scenario()
    
    # 4. Optional: Test with microphone
    user_input = input("\nTest with microphone? (y/n): ")
    if user_input.lower() == 'y':
        mic_results = await test_microphone_input(duration=10)
    
    print("\n=== Testing Complete ===")

# %% run
if __name__ == "__main__":
    # Run async main
    asyncio.run(main())