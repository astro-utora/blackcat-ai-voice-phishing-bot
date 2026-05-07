#!/usr/bin/env python3
"""
Realistic Text-to-Speech Testing Notebook
Convert to Jupyter notebook using: jupytext --to notebook tts.py

This script tests the TTS components in a realistic way, including voice cloning and streaming.
"""

# %% [markdown]
# # Text-to-Speech Testing Notebook
# 
# This notebook provides a comprehensive testing environment for the text-to-speech components
# of the voice agent system. It includes:
# - XTTS v2 model testing with voice cloning
# - Streaming audio generation
# - Latency analysis
# - Voice quality assessment
# - Real-time performance metrics

# %% imports
import asyncio
import time
import numpy as np
import torch
from TTS.api import TTS
import sounddevice as sd
import soundfile as sf
import matplotlib.pyplot as plt
from IPython.display import Audio, display
import librosa
import librosa.display
from scipy import signal
import os
import warnings
warnings.filterwarnings('ignore')

# %% [markdown]
# ## Configuration

# %% config
# Audio settings (matching app configuration)
SAMPLE_RATE = 22050  # XTTS v2 default sample rate
TTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LANGUAGE = "en"

# Performance targets
TARGET_FIRST_CHUNK_LATENCY_MS = 300
TARGET_TOTAL_LATENCY_MS = 700

print(f"Configuration:")
print(f"  TTS Model: {TTS_MODEL}")
print(f"  Device: {DEVICE}")
print(f"  Sample rate: {SAMPLE_RATE} Hz")
print(f"  Language: {LANGUAGE}")
print(f"  Target first chunk latency: {TARGET_FIRST_CHUNK_LATENCY_MS}ms")
print(f"  Target total latency: {TARGET_TOTAL_LATENCY_MS}ms")

# %% [markdown]
# ## Helper Classes

# %% tts_processor
class TTSProcessor:
    """XTTS v2 based TTS processor for testing."""
    
    def __init__(self, model_name=TTS_MODEL):
        print(f"Loading TTS model '{model_name}'...")
        self.tts = TTS(model_name, progress_bar=False).to(DEVICE)
        self.sample_rate = self.tts.synthesizer.output_sample_rate if hasattr(self.tts, 'synthesizer') else SAMPLE_RATE
        print(f"Model loaded on {DEVICE}")
        print(f"Output sample rate: {self.sample_rate} Hz")
        
    def synthesize(self, text, speaker_wav=None, language="en"):
        """Synthesize text to speech."""
        start_time = time.time()
        
        try:
            if speaker_wav and os.path.exists(speaker_wav):
                # Voice cloning with reference audio
                audio = self.tts.tts(
                    text=text,
                    speaker_wav=speaker_wav,
                    language=language,
                    split_sentences=False
                )
            else:
                # Default voice
                audio = self.tts.tts(
                    text=text,
                    language=language,
                    split_sentences=False
                )
            
            # Convert to numpy array
            if isinstance(audio, list):
                audio = np.array(audio, dtype=np.float32)
            
            # Normalize
            if np.abs(audio).max() > 1.0:
                audio = audio / np.abs(audio).max()
            
            synthesis_time = (time.time() - start_time) * 1000
            
            return {
                'audio': audio,
                'synthesis_time_ms': synthesis_time,
                'sample_rate': self.sample_rate
            }
            
        except Exception as e:
            print(f"Error in synthesis: {e}")
            return None
    
    def synthesize_streaming(self, text, chunk_size_words=5):
        """Simulate streaming synthesis by chunking text."""
        # Split text into chunks
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size_words):
            chunk = ' '.join(words[i:i + chunk_size_words])
            if chunk:
                chunks.append(chunk)
        
        return chunks

# %% audio_analyzer
class AudioAnalyzer:
    """Audio quality analysis tools."""
    
    @staticmethod
    def analyze_quality(audio, sample_rate):
        """Analyze audio quality metrics."""
        # Calculate RMS energy
        rms = np.sqrt(np.mean(audio**2))
        
        # Calculate spectral centroid
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate)[0]
        
        # Calculate zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        
        # Calculate MFCC
        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
        
        return {
            'rms_energy': float(rms),
            'spectral_centroid_mean': float(np.mean(spectral_centroid)),
            'spectral_centroid_std': float(np.std(spectral_centroid)),
            'zero_crossing_rate_mean': float(np.mean(zcr)),
            'zero_crossing_rate_std': float(np.std(zcr)),
            'duration_seconds': len(audio) / sample_rate,
            'mfcc_mean': mfcc.mean(axis=1).tolist()
        }
    
    @staticmethod
    def plot_waveform_and_spectrogram(audio, sample_rate, title="Audio Analysis"):
        """Plot waveform and spectrogram."""
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Waveform
        time_axis = np.arange(len(audio)) / sample_rate
        axes[0].plot(time_axis, audio)
        axes[0].set_title(f"{title} - Waveform")
        axes[0].set_xlabel("Time (s)")
        axes[0].set_ylabel("Amplitude")
        axes[0].grid(True)
        
        # Spectrogram
        D = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
        img = librosa.display.specshow(D, sr=sample_rate, x_axis='time', y_axis='hz', ax=axes[1])
        axes[1].set_title(f"{title} - Spectrogram")
        fig.colorbar(img, ax=axes[1], format='%+2.0f dB')
        
        plt.tight_layout()
        plt.show()

# %% [markdown]
# ## Test Functions

# %% test_basic_synthesis
def test_basic_synthesis():
    """Test basic TTS synthesis."""
    print("\n=== Testing Basic TTS Synthesis ===")
    
    # Initialize TTS
    tts = TTSProcessor()
    
    # Test texts
    test_texts = [
        "Hello, this is a test of the text to speech system.",
        "The quick brown fox jumps over the lazy dog.",
        "Can you please verify your account number?",
        "Thank you for calling customer service today."
    ]
    
    results = []
    
    for text in test_texts:
        print(f"\nSynthesizing: '{text}'")
        
        result = tts.synthesize(text)
        
        if result:
            audio = result['audio']
            latency = result['synthesis_time_ms']
            
            print(f"  Synthesis time: {latency:.0f}ms")
            print(f"  Audio length: {len(audio)} samples ({len(audio)/result['sample_rate']:.2f}s)")
            print(f"  Performance: {'✓ PASS' if latency < TARGET_TOTAL_LATENCY_MS else '✗ FAIL'}")
            
            # Analyze audio quality
            quality = AudioAnalyzer.analyze_quality(audio, result['sample_rate'])
            print(f"  RMS energy: {quality['rms_energy']:.3f}")
            print(f"  Duration: {quality['duration_seconds']:.2f}s")
            
            results.append({
                'text': text,
                'latency_ms': latency,
                'duration_s': quality['duration_seconds'],
                'quality': quality,
                'audio': audio
            })
            
            # Play audio
            display(Audio(audio, rate=result['sample_rate']))
    
    # Summary statistics
    avg_latency = np.mean([r['latency_ms'] for r in results])
    print(f"\n=== Summary ===")
    print(f"Average synthesis latency: {avg_latency:.0f}ms")
    print(f"Target latency: {TARGET_TOTAL_LATENCY_MS}ms")
    print(f"Overall performance: {'✓ PASS' if avg_latency < TARGET_TOTAL_LATENCY_MS else '✗ FAIL'}")
    
    return results

# %% test_streaming_synthesis
async def test_streaming_synthesis():
    """Test streaming TTS synthesis."""
    print("\n=== Testing Streaming TTS Synthesis ===")
    
    # Initialize TTS
    tts = TTSProcessor()
    
    # Long text for streaming
    long_text = """
    Good morning, and thank you for calling our customer service department. 
    My name is Sarah, and I'll be happy to assist you today with any questions 
    or concerns you might have about your account. Before we begin, may I have 
    your account number for verification purposes? I want to ensure that I'm 
    looking at the correct information to provide you with the best possible service.
    """
    
    # Get text chunks
    chunks = tts.synthesize_streaming(long_text.strip(), chunk_size_words=10)
    
    print(f"Text split into {len(chunks)} chunks")
    
    # Process chunks
    chunk_results = []
    all_audio = []
    first_chunk_time = None
    start_time = time.time()
    
    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i+1}/{len(chunks)}: '{chunk[:30]}...'")
        
        # Synthesize chunk
        result = tts.synthesize(chunk)
        
        if result:
            if first_chunk_time is None:
                first_chunk_time = (time.time() - start_time) * 1000
                print(f"  First chunk latency: {first_chunk_time:.0f}ms")
                print(f"  First chunk performance: {'✓ PASS' if first_chunk_time < TARGET_FIRST_CHUNK_LATENCY_MS else '✗ FAIL'}")
            
            chunk_results.append(result)
            all_audio.append(result['audio'])
            
            # Simulate streaming delay
            await asyncio.sleep(0.1)
    
    # Concatenate all audio
    if all_audio:
        full_audio = np.concatenate(all_audio)
        total_time = (time.time() - start_time) * 1000
        
        print(f"\n=== Streaming Results ===")
        print(f"Total chunks: {len(chunks)}")
        print(f"First chunk latency: {first_chunk_time:.0f}ms (target: {TARGET_FIRST_CHUNK_LATENCY_MS}ms)")
        print(f"Total time: {total_time:.0f}ms")
        print(f"Audio duration: {len(full_audio)/tts.sample_rate:.2f}s")
        
        # Play complete audio
        display(Audio(full_audio, rate=tts.sample_rate))
        
        # Analyze quality
        AudioAnalyzer.plot_waveform_and_spectrogram(
            full_audio[:int(5*tts.sample_rate)],  # First 5 seconds
            tts.sample_rate,
            "Streaming TTS Output"
        )
    
    return chunk_results

# %% test_voice_cloning
def test_voice_cloning():
    """Test voice cloning capabilities."""
    print("\n=== Testing Voice Cloning ===")
    
    # Check if we have reference voices
    voice_dir = "data/voices"
    reference_voices = []
    
    if os.path.exists(voice_dir):
        reference_voices = [f for f in os.listdir(voice_dir) if f.endswith(('.wav', '.mp3'))]
    
    if not reference_voices:
        print("No reference voices found. Creating synthetic reference...")
        
        # Create a synthetic reference voice
        tts = TTSProcessor()
        reference_text = "This is my voice. I speak clearly and naturally."
        result = tts.synthesize(reference_text)
        
        if result:
            # Save as reference
            os.makedirs(voice_dir, exist_ok=True)
            reference_path = os.path.join(voice_dir, "synthetic_reference.wav")
            sf.write(reference_path, result['audio'], result['sample_rate'])
            reference_voices = ["synthetic_reference.wav"]
            print(f"Created synthetic reference: {reference_path}")
    
    # Test with each reference voice
    test_text = "Hello, this is a test of the voice cloning system. Can you hear the difference?"
    
    for voice_file in reference_voices[:3]:  # Test up to 3 voices
        voice_path = os.path.join(voice_dir, voice_file)
        print(f"\nTesting with voice: {voice_file}")
        
        tts = TTSProcessor()
        
        # Synthesize with cloned voice
        result = tts.synthesize(test_text, speaker_wav=voice_path)
        
        if result:
            print(f"  Synthesis time: {result['synthesis_time_ms']:.0f}ms")
            print(f"  Audio length: {len(result['audio'])/result['sample_rate']:.2f}s")
            
            # Display audio
            display(Audio(result['audio'], rate=result['sample_rate']))
            
            # Analyze voice characteristics
            quality = AudioAnalyzer.analyze_quality(result['audio'], result['sample_rate'])
            print(f"  Spectral centroid: {quality['spectral_centroid_mean']:.0f} Hz")
            print(f"  RMS energy: {quality['rms_energy']:.3f}")

# %% test_prosody_control
def test_prosody_and_emotion():
    """Test prosody and emotion control in speech synthesis."""
    print("\n=== Testing Prosody and Emotion Control ===")
    
    tts = TTSProcessor()
    
    # Test different speaking styles
    test_cases = [
        {
            'text': "I'm really excited to help you today!",
            'description': "Excited/Happy"
        },
        {
            'text': "I understand your frustration, and I apologize for the inconvenience.",
            'description': "Empathetic/Apologetic"
        },
        {
            'text': "Could you please speak a bit louder? I'm having trouble hearing you.",
            'description': "Questioning/Concerned"
        },
        {
            'text': "Your account has been successfully updated. Is there anything else?",
            'description': "Professional/Neutral"
        }
    ]
    
    results = []
    
    for case in test_cases:
        print(f"\n{case['description']}: '{case['text']}'")
        
        result = tts.synthesize(case['text'])
        
        if result:
            audio = result['audio']
            
            # Analyze prosody features
            # Pitch analysis
            f0, voiced_flag, voiced_probs = librosa.pyin(
                audio,
                fmin=librosa.note_to_hz('C2'),
                fmax=librosa.note_to_hz('C7'),
                sr=result['sample_rate']
            )
            
            # Remove NaN values
            f0_clean = f0[~np.isnan(f0)]
            
            if len(f0_clean) > 0:
                pitch_mean = np.mean(f0_clean)
                pitch_std = np.std(f0_clean)
                pitch_range = np.max(f0_clean) - np.min(f0_clean)
            else:
                pitch_mean = pitch_std = pitch_range = 0
            
            # Speech rate (rough estimate based on zero crossings)
            zcr = librosa.feature.zero_crossing_rate(audio)[0]
            speech_rate_estimate = np.mean(zcr) * result['sample_rate']
            
            print(f"  Pitch mean: {pitch_mean:.1f} Hz")
            print(f"  Pitch variation: {pitch_std:.1f} Hz")
            print(f"  Pitch range: {pitch_range:.1f} Hz")
            print(f"  Speech rate estimate: {speech_rate_estimate:.0f}")
            
            results.append({
                'case': case,
                'audio': audio,
                'pitch_mean': pitch_mean,
                'pitch_std': pitch_std,
                'pitch_range': pitch_range
            })
            
            # Display audio
            display(Audio(audio, rate=result['sample_rate']))
    
    # Plot pitch variations
    if results:
        plt.figure(figsize=(10, 6))
        emotions = [r['case']['description'] for r in results]
        pitch_means = [r['pitch_mean'] for r in results]
        pitch_stds = [r['pitch_std'] for r in results]
        
        x = np.arange(len(emotions))
        width = 0.35
        
        plt.bar(x - width/2, pitch_means, width, label='Mean Pitch', alpha=0.8)
        plt.bar(x + width/2, pitch_stds, width, label='Pitch Variation', alpha=0.8)
        
        plt.xlabel('Emotion/Style')
        plt.ylabel('Frequency (Hz)')
        plt.title('Pitch Analysis Across Different Speaking Styles')
        plt.xticks(x, emotions, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    return results

# %% test_realtime_conversation
async def test_realtime_conversation():
    """Test real-time conversation flow with TTS."""
    print("\n=== Testing Real-time Conversation Flow ===")
    
    # Initialize TTS
    tts = TTSProcessor()
    
    # Simulate a conversation
    conversation = [
        {"role": "agent", "text": "Hello, thank you for calling. How can I help you today?"},
        {"role": "user", "text": "I need help with my account."},
        {"role": "agent", "text": "I'd be happy to help you with your account. Can you please provide your account number?"},
        {"role": "user", "text": "Sure, it's 12345."},
        {"role": "agent", "text": "Thank you. Let me look that up for you. One moment please."},
        {"role": "agent", "text": "I found your account. What specific help do you need today?"},
        {"role": "user", "text": "I want to check my balance."},
        {"role": "agent", "text": "Your current balance is $1,234.56. Is there anything else I can help you with?"}
    ]
    
    metrics = []
    conversation_start = time.time()
    
    for turn in conversation:
        if turn["role"] == "agent":
            print(f"\n[Agent]: {turn['text']}")
            
            # Measure synthesis time
            turn_start = time.time()
            result = tts.synthesize(turn['text'])
            
            if result:
                synthesis_time = result['synthesis_time_ms']
                audio_duration = len(result['audio']) / result['sample_rate'] * 1000
                
                # Simulate playback time
                playback_time = audio_duration
                total_turn_time = synthesis_time + playback_time
                
                metrics.append({
                    'text_length': len(turn['text']),
                    'synthesis_time_ms': synthesis_time,
                    'audio_duration_ms': audio_duration,
                    'total_turn_time_ms': total_turn_time
                })
                
                print(f"  Synthesis: {synthesis_time:.0f}ms")
                print(f"  Audio duration: {audio_duration:.0f}ms")
                print(f"  Total turn time: {total_turn_time:.0f}ms")
                
                # Play audio
                display(Audio(result['audio'], rate=result['sample_rate']))
                
                # Simulate playback delay
                await asyncio.sleep(audio_duration / 1000)
            
        else:
            print(f"\n[User]: {turn['text']}")
            # Simulate user speaking time
            await asyncio.sleep(len(turn['text']) * 0.05)
    
    # Calculate conversation metrics
    total_time = (time.time() - conversation_start) * 1000
    
    if metrics:
        avg_synthesis = np.mean([m['synthesis_time_ms'] for m in metrics])
        avg_turn_time = np.mean([m['total_turn_time_ms'] for m in metrics])
        
        print(f"\n=== Conversation Metrics ===")
        print(f"Total conversation time: {total_time/1000:.1f}s")
        print(f"Agent turns: {len(metrics)}")
        print(f"Average synthesis time: {avg_synthesis:.0f}ms")
        print(f"Average turn time: {avg_turn_time:.0f}ms")
        print(f"Performance: {'✓ PASS' if avg_synthesis < TARGET_TOTAL_LATENCY_MS else '✗ FAIL'}")
        
        # Plot metrics
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        turn_numbers = range(1, len(metrics) + 1)
        synthesis_times = [m['synthesis_time_ms'] for m in metrics]
        audio_durations = [m['audio_duration_ms'] for m in metrics]
        
        plt.plot(turn_numbers, synthesis_times, 'o-', label='Synthesis Time', markersize=8)
        plt.plot(turn_numbers, audio_durations, 's-', label='Audio Duration', markersize=8)
        plt.axhline(y=TARGET_TOTAL_LATENCY_MS, color='r', linestyle='--', label=f'Target ({TARGET_TOTAL_LATENCY_MS}ms)')
        
        plt.xlabel('Turn Number')
        plt.ylabel('Time (ms)')
        plt.title('TTS Performance per Turn')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        text_lengths = [m['text_length'] for m in metrics]
        plt.scatter(text_lengths, synthesis_times, s=100, alpha=0.7)
        plt.xlabel('Text Length (characters)')
        plt.ylabel('Synthesis Time (ms)')
        plt.title('Synthesis Time vs Text Length')
        plt.grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(text_lengths, synthesis_times, 1)
        p = np.poly1d(z)
        plt.plot(sorted(text_lengths), p(sorted(text_lengths)), "r--", alpha=0.8)
        
        plt.tight_layout()
        plt.show()
    
    return metrics

# %% test_edge_cases
def test_edge_cases():
    """Test edge cases and error handling."""
    print("\n=== Testing Edge Cases ===")
    
    tts = TTSProcessor()
    
    edge_cases = [
        {"name": "Empty text", "text": ""},
        {"name": "Very short text", "text": "Hi"},
        {"name": "Numbers", "text": "Your balance is $1,234.56"},
        {"name": "Special characters", "text": "Email: user@example.com, Phone: (555) 123-4567"},
        {"name": "Long text", "text": " ".join(["This is a very long sentence."] * 20)},
        {"name": "Mixed language", "text": "Hello, bonjour, hola, 你好"},
        {"name": "Punctuation heavy", "text": "Really?! That's... amazing!!! Wow..."},
        {"name": "Acronyms", "text": "Please provide your SSN, DOB, and PIN"}
    ]
    
    for case in edge_cases:
        print(f"\n{case['name']}: '{case['text'][:50]}...'")
        
        try:
            result = tts.synthesize(case['text'])
            
            if result and len(result['audio']) > 0:
                print(f"  ✓ Success: {result['synthesis_time_ms']:.0f}ms")
                print(f"  Audio length: {len(result['audio'])} samples")
                
                # Only play short clips
                if len(result['audio']) < 5 * result['sample_rate']:
                    display(Audio(result['audio'], rate=result['sample_rate']))
            else:
                print(f"  ✗ Failed: Empty audio")
                
        except Exception as e:
            print(f"  ✗ Error: {str(e)}")

# %% main
async def main():
    """Run all TTS tests."""
    print("Starting Text-to-Speech Testing Suite")
    print("=" * 50)
    
    # 1. Test basic synthesis
    basic_results = test_basic_synthesis()
    
    # 2. Test streaming synthesis
    streaming_results = await test_streaming_synthesis()
    
    # 3. Test voice cloning
    test_voice_cloning()
    
    # 4. Test prosody and emotion
    prosody_results = test_prosody_and_emotion()
    
    # 5. Test real-time conversation
    conversation_metrics = await test_realtime_conversation()
    
    # 6. Test edge cases
    test_edge_cases()
    
    print("\n=== Testing Complete ===")

# %% run
if __name__ == "__main__":
    # Run async main
    asyncio.run(main())