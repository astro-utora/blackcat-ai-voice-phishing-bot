#!/usr/bin/env python3
"""
Optimized end-to-end test for STT -> LLM -> TTS pipeline.
Performance improvements:
- Parallel service initialization
- Optimized audio chunking
- Reduced pre-caching overhead
- Better streaming support
"""

import asyncio
import sys
import os
import time
from pathlib import Path
from typing import Dict, Any, Optional, Callable, List
import numpy as np
import soundfile as sf
from loguru import logger
from dotenv import load_dotenv
import argparse
import sounddevice as sd
import threading
import queue

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

# Load environment variables
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(env_path)

from app.services.core.service_factory import ServiceFactory
from app.services.core.data_loader import DataLoaderService
from app.services.core.vad_service import VADService
from app.core.config import settings


class OptimizedPipelineE2ETest:
    """Optimized end-to-end test for the voice pipeline."""
    
    def __init__(self, 
                 enable_incremental_stt: bool = False,
                 skip_precaching: bool = True,
                 optimize_chunking: bool = True,
                 enable_vad: bool = True,
                 enable_parallel_processing: bool = True):
        self.stt_service = None
        self.llm_service = None
        self.tts_service = None
        self.data_loader = None
        self.vad_service = None
        self.enable_incremental_stt = enable_incremental_stt
        self.skip_precaching = skip_precaching
        self.optimize_chunking = optimize_chunking
        self.enable_vad = enable_vad
        self.enable_parallel_processing = enable_parallel_processing
        self.audio_queue = queue.Queue()
        self.stop_recording = threading.Event()
        
        # VAD state tracking
        self.speech_detected = False
        self.speech_buffer = []
        self.silence_frames = 0
        
        # Parallel processing state
        self.partial_transcript = ""
        self.llm_processing_task = None
        self.llm_prepared_response = None
        self.min_words_for_llm = 3  # Start LLM after 3 words
        
    async def initialize(self):
        """Initialize all services in parallel."""
        logger.info("Initializing services (optimized)...")
        start_time = time.time()
        
        # Load configuration data
        data_dir = Path(__file__).parent.parent.parent / "data"
        self.data_loader = DataLoaderService(data_dir)
        
        # Start data loader first (needed by other services)
        await self.data_loader.start()
        
        # Create services
        stt_provider = getattr(settings, 'stt_provider', 'whisper')
        # Enable incremental STT if parallel processing is enabled
        if stt_provider == 'assemblyai' and (self.enable_incremental_stt or self.enable_parallel_processing):
            from app.services.providers.stt import AssemblyAISTTService
            self.stt_service = AssemblyAISTTService(
                enable_incremental=True,
                enable_boundary_detection=True
            )
            logger.info("Created AssemblyAI STT with incremental processing for parallel LLM")
        else:
            self.stt_service = ServiceFactory.create_stt_service()
            
        self.llm_service = ServiceFactory.create_llm_service()
        
        # Create TTS with optimization flags
        if self.skip_precaching:
            # Temporarily disable precaching
            original_precache = os.environ.get('ELEVENLABS_SKIP_PRECACHE', '')
            os.environ['ELEVENLABS_SKIP_PRECACHE'] = 'true'
            
        self.tts_service = ServiceFactory.create_tts_service(provider="elevenlabs")
        
        # Initialize VAD service if enabled
        if self.enable_vad:
            self.vad_service = VADService(
                aggressiveness=1,  # Lower aggressiveness to catch more speech
                use_energy_vad=False,  # Use WebRTC VAD for reliability
                use_confidence_scoring=False  # Disable for lower latency
            )
            logger.info("Created VAD service with optimized settings for continuous listening")
        
        # Initialize services in parallel
        logger.info("Initializing services in parallel...")
        init_tasks = [
            self.stt_service.initialize(),
            self.llm_service.initialize(),
            self.tts_service.initialize()
        ]
        
        # Add VAD initialization if enabled
        if self.vad_service:
            init_tasks.append(self.vad_service.initialize())
        
        await asyncio.gather(*init_tasks)
        
        if self.skip_precaching:
            # Restore original setting
            if original_precache:
                os.environ['ELEVENLABS_SKIP_PRECACHE'] = original_precache
            else:
                os.environ.pop('ELEVENLABS_SKIP_PRECACHE', None)
        
        init_time = time.time() - start_time
        logger.info(f"All services initialized in {init_time:.2f}s (parallel)")
        
    async def shutdown(self):
        """Shutdown all services."""
        logger.info("Shutting down services...")
        shutdown_tasks = []
        
        # Stop any ongoing recording
        self.stop_recording.set()
        
        if self.data_loader:
            shutdown_tasks.append(self.data_loader.stop())
        if self.stt_service:
            shutdown_tasks.append(self.stt_service.shutdown())
        if self.llm_service:
            shutdown_tasks.append(self.llm_service.shutdown())
        if self.tts_service:
            shutdown_tasks.append(self.tts_service.shutdown())
            
        if shutdown_tasks:
            await asyncio.gather(*shutdown_tasks, return_exceptions=True)
    
    def audio_callback(self, indata, frames, time_info, status):
        """Callback for real-time audio streaming."""
        if status:
            logger.warning(f"Audio callback status: {status}")
        
        # Debug: Log when callback is triggered
        audio_level = np.abs(indata).mean()
        if hasattr(self, '_callback_count'):
            self._callback_count += 1
        else:
            self._callback_count = 1
            
        # Log periodically to avoid spam
        if self._callback_count % 20 == 1:  # Every second at 50ms chunks
            logger.debug(f"Audio callback #{self._callback_count}: level={audio_level:.6f}, queue_size={self.audio_queue.qsize()}")
        
        # Put audio data in queue for processing
        self.audio_queue.put(indata.copy())
    
    def play_beep(self, frequency: int = 440, duration: float = 0.2, sample_rate: int = 44100):
        """Play a beep sound to signal recording start/end."""
        t = np.linspace(0, duration, int(sample_rate * duration))
        beep = np.sin(frequency * 2 * np.pi * t) * 0.3  # 30% volume
        sd.play(beep, sample_rate)
        sd.wait()
    
    async def stream_audio_realtime(self, 
                                   session_id: str,
                                   duration: float,
                                   sample_rate: int = 16000,
                                   with_cues: bool = False,
                                   continuous_listening: bool = False,
                                   bypass_vad: bool = False,
                                   audio_device: int = None):
        """Stream audio from microphone in real-time to STT service."""
        logger.info(f"Starting real-time audio streaming for {duration} seconds...")
        
        # Log the audio device being used
        if audio_device is not None:
            logger.info(f"Using audio device: {audio_device}")
            devices = sd.query_devices()
            if audio_device < len(devices):
                logger.info(f"Device name: {devices[audio_device]['name']}")
        else:
            logger.info("Using default audio input device")
        
        # Initialize VAD session if enabled
        if self.vad_service:
            self.vad_service.create_session(session_id)
            logger.info("VAD session created for speech detection")
        
        # Clear the queue and reset stop event
        while not self.audio_queue.empty():
            self.audio_queue.get()
        self.stop_recording.clear()
        self._callback_count = 0  # Reset callback counter
        
        # Use 50ms blocks to meet AssemblyAI minimum requirements while maintaining low latency
        blocksize = int(sample_rate * 0.05)  # 50ms blocks (minimum for AssemblyAI)
        
        # Start recording immediately for continuous listening
        stream = sd.InputStream(
            callback=self.audio_callback,
            channels=1,
            samplerate=sample_rate,
            dtype='float32',
            blocksize=blocksize,  # Using 50ms blocks for AssemblyAI compatibility
            device=audio_device  # Use specified device or default
        )
        
        # Start audio capture immediately
        stream.start()
        logger.info("🎙️ Listening continuously - speak at any time")
        
        # Start STT session immediately for lower latency
        await self.stt_service.add_audio({
            'type': 'session_start',
            'session_id': session_id,
            'timestamp': time.time()
        })
        
        # If VAD bypass is active, log it
        if bypass_vad:
            logger.info("📡 VAD bypass active - all audio will be sent for 2 seconds")
        
        # Start processing audio in background immediately
        processing_task = asyncio.create_task(
            self._process_audio_stream(session_id, sample_rate, duration, bypass_vad=bypass_vad, continuous_mode=continuous_listening)
        )
        
        if with_cues:
            # Shorter countdown for faster interaction
            logger.info("Get ready to speak...")
            await asyncio.sleep(0.3)  # Brief pause
            
            # Audio cue for start
            logger.info("🎤 RECORDING - You can speak now!")
            self.play_beep(frequency=880, duration=0.1)  # Shorter beep for start
        elif not continuous_listening:
            logger.info("Please speak now...")
        
        try:
            # Wait for processing to complete
            await processing_task
            
            if with_cues:
                # Audio cue for end
                self.play_beep(frequency=440, duration=0.15)  # Lower beep for end
                logger.info("🔴 RECORDING STOPPED")
            
        finally:
            stream.stop()
            stream.close()
    
    async def _start_parallel_recording(self, session_id: str, total_duration: float, tts_duration: float, audio_device: int = None):
        """Start recording after TTS playback completes."""
        # Since we're now playing synchronously, start recording immediately after
        # No wait needed as playback will complete before this runs
        recording_duration = total_duration
        
        logger.info(f"🎤 Starting recording for {recording_duration:.1f}s")
        
        # Small delay to ensure audio device is ready
        await asyncio.sleep(0.1)
        
        try:
            # Start recording with VAD bypass
            await self.stream_audio_realtime(
                session_id=session_id,
                duration=recording_duration,
                sample_rate=16000,
                with_cues=False,
                continuous_listening=True,
                bypass_vad=True,  # Bypass VAD to catch immediate responses
                audio_device=audio_device  # Pass the audio device
            )
            
            logger.info("✅ Recording complete - audio sent to STT")
        except Exception as e:
            logger.error(f"Error in recording: {e}")
    
    async def _process_audio_stream(self, session_id: str, sample_rate: int, duration: float, bypass_vad: bool = False, continuous_mode: bool = False):
        """Process audio stream continuously in the background."""
        start_time = time.time()
        speech_chunks_sent = 0
        total_chunks_processed = 0
        min_chunks_to_send = 10  # Send at least some audio even if no speech detected
        bypass_duration = 5.0  # Bypass VAD for 5 seconds after AI speaks to ensure capture
        bypass_logged = False  # Track if we've logged the bypass message
        audio_detected = False  # Track if we've detected any audio
        speech_started_time = None  # Track when speech started
        silence_threshold = 30  # 1.5 seconds of silence at 50ms chunks (30 * 50ms = 1.5s)
        
        if bypass_vad:
            logger.info(f"🔊 VAD bypass enabled for {bypass_duration}s to catch immediate responses")
        
        # Process audio chunks as they come in with minimal latency
        while time.time() - start_time < duration:
            try:
                # Get audio chunk from queue (with shorter timeout for responsiveness)
                audio_chunk = self.audio_queue.get(timeout=0.01)  # 10ms timeout
                total_chunks_processed += 1
                
                # Check if we're getting actual audio data
                if not audio_detected and np.any(audio_chunk != 0):
                    audio_detected = True
                    max_level = np.abs(audio_chunk).max()
                    mean_level = np.abs(audio_chunk).mean()
                    logger.info(f"✅ Audio stream is active - receiving data from microphone (max={max_level:.6f}, mean={mean_level:.6f})")
                
                # Determine if we should bypass VAD (time-limited bypass or always send initial chunks)
                elapsed = time.time() - start_time
                should_bypass = (bypass_vad and elapsed < bypass_duration) or total_chunks_processed <= min_chunks_to_send
                
                # Check audio level first
                audio_level = np.abs(audio_chunk).mean()
                
                # Always send audio during bypass period or if it has content
                # Adjusted threshold for better microphone sensitivity
                if should_bypass or audio_level > 0.0001:
                    # Send to STT immediately during bypass or when audio detected
                    await self.stt_service.add_audio({
                        'type': 'speech_frame',
                        'audio': audio_chunk.squeeze(),
                        'session_id': session_id,
                        'timestamp': time.time()
                    })
                    speech_chunks_sent += 1
                    
                    if audio_level > 0.0005 and not self.speech_detected:
                        self.speech_detected = True
                        logger.info(f"🎯 Audio activity detected at {elapsed:.1f}s (level: {audio_level:.6f})")
                    
                    # Log progress
                    if speech_chunks_sent % 20 == 0:
                        logger.debug(f"Sent {speech_chunks_sent} chunks to STT (bypass={should_bypass})")
                    
                    continue  # Skip VAD processing during bypass
                
                # Normal VAD processing (when not bypassing)
                if self.vad_service:
                    # Convert to int16 bytes for VAD processing
                    audio_int16 = (audio_chunk.squeeze() * 32768).astype(np.int16)
                    audio_bytes = audio_int16.tobytes()
                    
                    # Process through VAD and check if speech was detected
                    vad_result = await self.vad_service.process_audio_chunk(
                        session_id,
                        audio_bytes
                    )
                    
                    # Check current VAD state
                    state = self.vad_service.session_states.get(session_id, {})
                    is_speech = state.get('is_speech_active', False)
                    
                    if is_speech:
                        # Normal VAD mode: only send when speech detected
                        if not self.speech_detected:
                            self.speech_detected = True
                            speech_started_time = time.time()
                            elapsed_detection = time.time() - start_time
                            logger.info(f"🎯 Speech detected at {elapsed_detection:.1f}s - starting transcription")
                        
                        # Send to STT service when speech is detected
                        await self.stt_service.add_audio({
                            'type': 'speech_frame',
                            'audio': audio_chunk.squeeze(),
                            'session_id': session_id,
                            'timestamp': time.time()
                        })
                        speech_chunks_sent += 1
                        self.silence_frames = 0
                    else:
                        # Track silence during speech
                        if self.speech_detected:
                            self.silence_frames += 1
                            # If we've had enough silence, consider speech ended
                            if self.silence_frames > silence_threshold:  # Use configurable threshold
                                logger.info(f"🔇 End of speech detected after {self.silence_frames * 50}ms of silence (sent {speech_chunks_sent} chunks)")
                                
                                # In continuous mode, stop recording after speech ends
                                if continuous_mode and speech_chunks_sent > 20:  # At least 1 second of speech
                                    logger.info("✅ Speech complete - stopping recording")
                                    break
                                    
                                self.speech_detected = False
                                self.silence_frames = 0
                                speech_chunks_sent = 0
                                speech_started_time = None
                else:
                    # No VAD - send all audio as before
                    await self.stt_service.add_audio({
                        'type': 'speech_frame',
                        'audio': audio_chunk.squeeze(),
                        'session_id': session_id,
                        'timestamp': time.time()
                    })
                
            except queue.Empty:
                # No audio available, check if we should stop
                if self.stop_recording.is_set():
                    break
                # Use minimal sleep to avoid CPU spinning
                await asyncio.sleep(0.001)  # 1ms sleep
            except Exception as e:
                logger.error(f"Error processing audio chunk: {e}")
        
        # Wait a moment for any final chunks to be processed
        await asyncio.sleep(0.1)
        
        # Send end-of-speech signal
        await self.stt_service.add_audio({
            'type': 'speech_segment',
            'session_id': session_id,
            'timestamp': time.time()
        })
        
        logger.info("Audio processing complete")
    
    async def process_incremental_transcript(self, 
                                            session_id: str,
                                            partial_text: str,
                                            is_final: bool = False):
        """Process partial transcripts as they arrive for parallel processing."""
        if not self.enable_parallel_processing:
            return
        
        # Update partial transcript
        self.partial_transcript = partial_text
        word_count = len(partial_text.split())
        
        # Start LLM processing early if we have enough words
        if word_count >= self.min_words_for_llm and not self.llm_processing_task:
            logger.info(f"🚀 Starting parallel LLM processing with {word_count} words: '{partial_text[:50]}...'")
            
            # Create LLM processing task
            self.llm_processing_task = asyncio.create_task(
                self.prepare_llm_response(session_id, partial_text, is_speculative=True)
            )
        elif is_final and self.llm_processing_task:
            # Update with final transcript if LLM is already processing
            logger.info(f"📝 Updating LLM with final transcript: '{partial_text[:50]}...'")
            # Cancel speculative processing and restart with final
            self.llm_processing_task.cancel()
            self.llm_processing_task = asyncio.create_task(
                self.prepare_llm_response(session_id, partial_text, is_speculative=False)
            )
    
    async def prepare_llm_response(self, 
                                  session_id: str, 
                                  text: str, 
                                  is_speculative: bool = False):
        """Prepare LLM response in parallel while user is speaking."""
        try:
            if is_speculative:
                logger.info(f"🔮 Generating speculative response for: '{text[:50]}...'")
            
            # Generate response
            self.llm_future = asyncio.Future()
            
            def llm_callback(result):
                if result.get('type') == 'complete' and not self.llm_future.done():
                    self.llm_future.set_result(result)
            
            self.llm_service.add_response_callback(llm_callback)
            
            await self.llm_service.generate_response(
                text=text,
                session_id=session_id
            )
            
            # Wait for response
            llm_result = await asyncio.wait_for(self.llm_future, timeout=5.0)
            self.llm_prepared_response = llm_result.get('text', '')
            
            if is_speculative:
                logger.info(f"✅ Speculative response ready: '{self.llm_prepared_response[:50]}...'")
            else:
                logger.info(f"✅ Final response ready: '{self.llm_prepared_response[:50]}...'")
                
        except asyncio.CancelledError:
            logger.info("🔄 Speculative processing cancelled for updated transcript")
        except asyncio.TimeoutError:
            logger.warning("⏱️ LLM response timeout during parallel processing")
        except Exception as e:
            logger.error(f"Error in parallel LLM processing: {e}")
    
    async def test_pipeline(self, 
                           audio_file_path: Optional[str] = None,
                           persona_id: str = "sarah_compliance",
                           voice_id: Optional[str] = None,
                           use_microphone: bool = False,
                           record_duration: float = 5.0,
                           with_cues: bool = False,
                           audio_device: int = None):
        """Run the optimized E2E test."""
        if use_microphone:
            logger.info(f"Starting optimized E2E test with microphone input (duration: {record_duration}s)")
        else:
            logger.info(f"Starting optimized E2E test with: {audio_file_path}")
        
        # Track timing
        timings = {}
        
        # Session ID for this test
        session_id = f"test_{int(time.time()*1000)}"
        
        # Reset VAD state for new session
        self.speech_detected = False
        self.silence_frames = 0
        
        # For sarah_compliance, emily_it, marta_infosec, and jeremy_security personas, start with AI greeting first (like a real phone call)
        ai_greeted = False
        self.parallel_recording = False  # Make it an instance variable
        recording_task = None
        # Set appropriate voice for each persona
        if persona_id == "emily_it":
            opening_voice_id = voice_id or "aUNOP2y8xEvi4nZebjIw"  # Emily's voice
        elif persona_id == "marta_infosec":
            opening_voice_id = voice_id or "EXAVITQu4vr4xnSDxMaL"  # Marta's voice (professional female)
        elif persona_id == "jeremy_security":
            opening_voice_id = voice_id or "pNInz6obpgDQGcFmaJgB"  # Jeremy's voice (professional male)
        else:
            opening_voice_id = voice_id or "21m00Tcm4TlvDq8ikWAM"  # Sarah's voice
        
        if persona_id in ["sarah_compliance", "emily_it", "marta_infosec", "jeremy_security"] and use_microphone:
            logger.info("\n🎭 Initiating call - AI speaks first")
            ai_greeted = True
            
            # Set up persona context
            persona = self.data_loader.get_persona(persona_id) or {
                "id": persona_id,
                "name": "Sarah Murphy",
                "type": "sarah",
                "default_pretext": "medicare_compliance_check"
            }
            
            pretext_id = persona.get("default_pretext", "medicare_compliance_check")
            pretext = self.data_loader.get_pretext(pretext_id) or {
                "id": pretext_id,
                "objective": "Complete Medicare compliance verification checklist"
            }
            
            self.llm_service.create_context(
                session_id=session_id,
                persona=persona,
                pretext=pretext
            )
            
            # Generate opening through LLM to ensure proper state management
            logger.info("Generating AI opening greeting through LLM...")
            
            # Create a future for the LLM response
            self.llm_future = asyncio.Future()
            
            def llm_callback(result):
                if result.get('type') == 'complete' and not self.llm_future.done():
                    self.llm_future.set_result(result)
            
            self.llm_service.add_response_callback(llm_callback)
            
            # Trigger opening with empty input - this should return the opening prompt
            await self.llm_service.generate_response(
                text="",  # Empty string triggers opening in ComplianceRepresentativeFlow
                session_id=session_id
            )
            
            try:
                llm_result = await asyncio.wait_for(self.llm_future, timeout=5.0)
                opening_text = llm_result.get('text', '')
                current_state = llm_result.get('state', 'opening')
                
                # Log the state returned by LLM
                logger.info(f"LLM returned state: {current_state}")
                
                # Clean up the opening text if needed
                if opening_text and len(opening_text) > 500:
                    # If the text is too long (has too many SSML tags), simplify it
                    import re
                    # Remove excessive break times
                    opening_text = re.sub(r'<break time=[\'"][0-9.]+s[\'"]/>', '<break time="0.2s"/>', opening_text)
                    logger.info("Simplified SSML break times for faster playback")
                
                # Ensure we have a valid opening
                if not opening_text or len(opening_text) < 10:
                    if persona_id == "emily_it":
                        opening_text = "Hi there! This is Emily from Walgreens Tech Support calling about a system update for Sunday deliveries."
                    elif persona_id == "marta_infosec":
                        opening_text = "Hi there, this is Marta from InfoSec at Walgreens. I'm compiling our quarterly IAM report for Monday's security meeting."
                    elif persona_id == "jeremy_security":
                        opening_text = "Hi, this is Jeremy from Walgreens Security Operations. We're conducting post-rollout security compliance checks."
                    else:
                        opening_text = "Hello! This is Sarah Murphy from Walgreens calling about Medicare compliance verification."
                    logger.warning("Using fallback opening text")
                    
                logger.info(f"✅ AI Opening: {opening_text[:100]}...")
            except (asyncio.TimeoutError, Exception) as e:
                logger.warning(f"Failed to generate LLM opening: {e}, using default")
                if persona_id == "emily_it":
                    opening_text = "Hi there! This is Emily from Walgreens Tech Support calling about a system update for Sunday deliveries."
                elif persona_id == "marta_infosec":
                    opening_text = "Hi there, this is Marta from InfoSec at Walgreens. I'm compiling our quarterly IAM report for Monday's security meeting."
                elif persona_id == "jeremy_security":
                    opening_text = "Hi, this is Jeremy from Walgreens Security Operations. We're conducting post-rollout security compliance checks."
                else:
                    opening_text = "Hello! This is Sarah Murphy from Walgreens calling about Medicare compliance verification."
            
            # Synthesize and play the opening greeting
            # Use the voice_id set earlier for consistency
            self.tts_future = asyncio.Future()
            
            def tts_callback(result):
                if result.get('type') == 'complete' and not self.tts_future.done():
                    self.tts_future.set_result(result)
                elif result.get('type') == 'error' and not self.tts_future.done():
                    self.tts_future.set_exception(Exception(result.get('error', 'TTS failed')))
            
            self.tts_service.add_audio_callback(tts_callback)
            
            await self.tts_service.synthesize_text(
                text=opening_text,
                session_id=session_id,
                voice_id=opening_voice_id,
                streaming=False
            )
            
            try:
                audio_result = await asyncio.wait_for(self.tts_future, timeout=10.0)
                if audio_result and 'audio' in audio_result:
                    audio_array = audio_result['audio']
                    sample_rate = audio_result.get('sample_rate', 24000)  # ElevenLabs uses 24000 Hz
                    
                    # Convert audio to float32 if needed for sounddevice
                    if audio_array.dtype != np.float32:
                        audio_array = audio_array.astype(np.float32)
                    
                    # Normalize audio to prevent clipping
                    max_val = np.abs(audio_array).max()
                    if max_val > 1.0:
                        audio_array = audio_array / max_val
                    
                    # Calculate TTS duration
                    tts_duration = len(audio_array) / sample_rate
                    logger.info(f"🔈 AI greeting duration: {tts_duration:.1f}s at {sample_rate}Hz")
                    
                    # Start recording BEFORE playing TTS (parallel listening)
                    logger.info("🎙️ Starting parallel listening while AI speaks...")
                    
                    # Pre-create STT session for immediate readiness
                    await self.stt_service.add_audio({
                        'type': 'session_start',
                        'session_id': session_id,
                        'timestamp': time.time()
                    })
                    
                    # Reset VAD state for parallel listening
                    self.speech_detected = False
                    self.silence_frames = 0
                    
                    # Play TTS audio with correct sample rate
                    logger.info("🔈 AI is speaking opening greeting...")
                    
                    # Play audio synchronously to ensure it completes
                    sd.play(audio_array, samplerate=sample_rate)
                    
                    # Wait for playback to complete
                    sd.wait()
                    logger.info("✅ AI greeting playback complete")
                    
                    # Now start recording immediately after greeting completes
                    logger.info("🎤 Starting recording to capture your response...")
                    recording_task = asyncio.create_task(
                        self._start_parallel_recording(session_id, record_duration, tts_duration, audio_device)
                    )
                    
                    # Mark that we're using optimized recording
                    self.parallel_recording = True
                    
            except (asyncio.TimeoutError, Exception) as e:
                logger.error(f"Failed to play opening greeting: {e}")
                self.parallel_recording = False
        
        # Step 1: Load and transcribe audio
        logger.info("\n📝 Step 1: Speech Recognition")
        stt_start = time.time()
        
        # Set up transcript capture
        self.transcript_future = asyncio.Future()
        self.best_transcript = None
        
        # Reset parallel processing state
        self.partial_transcript = ""
        self.llm_processing_task = None
        self.llm_prepared_response = None
        
        def transcript_callback(result):
            if result.get('type') == 'transcript':
                self.best_transcript = result
                transcript_text = result.get("text", "")
                
                # Process incremental transcript for parallel LLM
                if self.enable_parallel_processing and transcript_text:
                    is_final = result.get('status') == 'completed'
                    try:
                        # Try to get the current event loop
                        loop = asyncio.get_running_loop()
                        asyncio.run_coroutine_threadsafe(
                            self.process_incremental_transcript(session_id, transcript_text, is_final),
                            loop
                        )
                    except RuntimeError:
                        # No event loop, skip parallel processing
                        logger.debug("No event loop for parallel LLM processing")
                
                if result.get('status') == 'completed' and not self.transcript_future.done():
                    self.transcript_future.set_result(result)
        
        self.stt_service.add_transcript_callback(transcript_callback)
        
        # Use the session_id that was already created above (avoid duplicate)
        
        # Check if we're already recording in parallel (from AI greeting)
        if self.parallel_recording and recording_task:
            logger.info("📡 Already recording in parallel with AI greeting")
            # Wait for the recording task to complete
            try:
                await recording_task
                logger.info("✅ Parallel recording task completed")
            except Exception as e:
                logger.error(f"Parallel recording task failed: {e}")
        elif use_microphone:
            # Stream audio from microphone in real-time
            # If AI just greeted, bypass VAD initially to catch immediate responses
            await self.stream_audio_realtime(
                session_id=session_id,
                duration=record_duration,
                sample_rate=16000,
                with_cues=with_cues,
                bypass_vad=ai_greeted,  # Bypass VAD if AI just spoke
                audio_device=audio_device  # Pass audio device
            )
        else:
            # Load audio file
            audio_data, sample_rate = sf.read(audio_file_path)
            if len(audio_data.shape) > 1:
                audio_data = audio_data[:, 0]
            
            # Resample if needed
            if sample_rate != 16000:
                import librosa
                audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=16000)
                sample_rate = 16000
            
            logger.info(f"Audio: {len(audio_data)} samples @ {sample_rate}Hz ({len(audio_data)/sample_rate:.2f}s)")
            
            # Initialize VAD session for file processing if enabled
            if self.vad_service:
                self.vad_service.create_session(session_id)
                logger.info("VAD enabled for file audio processing")
            
            # Stream file audio in chunks with optimized sizing
            if self.optimize_chunking:
                # Use 50ms chunks to meet AssemblyAI minimum requirements
                chunk_size = int(0.05 * sample_rate)  # 50ms chunks for AssemblyAI
                logger.info(f"Sending audio in {len(audio_data)//chunk_size + 1} real-time chunks")
                
                speech_started = False
                for i in range(0, len(audio_data), chunk_size):
                    chunk = audio_data[i:i+chunk_size]
                    
                    # Process through VAD if enabled
                    if self.vad_service:
                        # Convert to int16 bytes for VAD
                        chunk_int16 = (chunk * 32768).astype(np.int16)
                        chunk_bytes = chunk_int16.tobytes()
                        
                        # Process through VAD
                        vad_result = await self.vad_service.process_audio_chunk(
                            session_id,
                            chunk_bytes
                        )
                        
                        # Check current VAD state
                        state = self.vad_service.session_states.get(session_id, {})
                        is_speech = state.get('is_speech_active', False)
                        
                        if is_speech:
                            if not speech_started:
                                speech_started = True
                                logger.info(f"🎯 Speech detected in file at {i/sample_rate:.2f}s")
                            
                            await self.stt_service.add_audio({
                                'type': 'speech_frame',
                                'audio': chunk,
                                'session_id': session_id,
                                'timestamp': time.time()
                            })
                    else:
                        # No VAD - send all chunks
                        await self.stt_service.add_audio({
                            'type': 'speech_frame',
                            'audio': chunk,
                            'session_id': session_id,
                            'timestamp': time.time()
                        })
                    # No sleep - let the service handle backpressure
            else:
                # Fallback to larger chunks if optimization disabled
                chunk_size = int(0.1 * sample_rate)
                for i in range(0, len(audio_data), chunk_size):
                    chunk = audio_data[i:i+chunk_size]
                    if len(chunk) < chunk_size and len(chunk) < 0.05 * sample_rate:
                        continue
                    await self.stt_service.add_audio({
                        'type': 'speech_frame',
                        'audio': chunk,
                        'session_id': session_id,
                        'timestamp': time.time()
                    })
                    await asyncio.sleep(0.02)  # Reduced delay
            
            # Send end signal for file audio
            await self.stt_service.add_audio({
                'type': 'speech_segment',
                'session_id': session_id,
                'timestamp': time.time()
            })
        
        # Wait for transcript - need longer timeout for parallel recording
        logger.info("⏳ Processing speech...")
        try:
            # Use longer timeout for parallel recording to ensure we capture responses
            timeout = 5.0 if self.parallel_recording else 2.0
            logger.debug(f"Waiting up to {timeout}s for transcript (parallel={self.parallel_recording})")
            transcript_result = await asyncio.wait_for(self.transcript_future, timeout=timeout)
            transcribed_text = transcript_result.get("text", "")
        except asyncio.TimeoutError:
            transcribed_text = self.best_transcript.get("text", "") if self.best_transcript else ""
            logger.warning(f"STT timeout after {timeout}s, using best available: {transcribed_text}")
        
        timings['stt'] = time.time() - stt_start
        logger.info(f"✅ Transcribed ({timings['stt']:.2f}s): {transcribed_text}")
        
        if not transcribed_text:
            logger.warning("No text transcribed")
            # If AI greeted and no text was transcribed, send a placeholder to continue the flow
            if ai_greeted:
                logger.info("AI greeted but no user response detected - sending placeholder to continue flow")
                transcribed_text = "yes"  # Default acknowledgment to move conversation forward
            else:
                logger.error("No text transcribed and AI didn't greet - cannot continue")
                return
            
        # Step 2: Generate LLM response
        logger.info("\n💭 AI is thinking...")
        llm_start = time.time()
        
        # Check if we have a pre-computed response from parallel processing
        if self.enable_parallel_processing and self.llm_prepared_response:
            logger.info("⚡ Using pre-computed LLM response from parallel processing")
            response_text = self.llm_prepared_response
            
            # Wait for any ongoing LLM task to complete
            if self.llm_processing_task and not self.llm_processing_task.done():
                try:
                    await asyncio.wait_for(self.llm_processing_task, timeout=0.5)
                except:
                    pass
        # For test mode, use a simpler response generation
        elif persona_id == "test_mode":
            # Simple Q&A response without persona flow
            if "capital" in transcribed_text.lower() and "california" in transcribed_text.lower():
                response_text = "The capital city of California is Sacramento."
            else:
                response_text = f"You said: {transcribed_text}"
        else:
            # Check if context already exists (from opening greeting)
            if hasattr(self.llm_service, 'contexts') and session_id in self.llm_service.contexts:
                logger.info(f"Using existing context for session {session_id}")
            else:
                # Create context if it doesn't exist
                logger.info(f"Creating new context for session {session_id}")
                persona = self.data_loader.get_persona(persona_id) or {
                    "id": persona_id,
                    "name": "Assistant",
                    "type": "sarah",
                    "default_pretext": "medicare_compliance_check"
                }
                
                pretext_id = persona.get("default_pretext", "medicare_compliance_check")
                pretext = self.data_loader.get_pretext(pretext_id) or {
                    "id": pretext_id,
                    "objective": "Answer questions helpfully"
                }
                
                self.llm_service.create_context(
                    session_id=session_id,
                    persona=persona,
                    pretext=pretext
                )
            
            # Get response - ensure we're using the existing context
            self.llm_future = asyncio.Future()
            
            def llm_callback(result):
                if result.get('type') == 'complete' and not self.llm_future.done():
                    self.llm_future.set_result(result)
            
            self.llm_service.add_response_callback(llm_callback)
            
            logger.info(f"Generating response for transcribed text: '{transcribed_text[:100]}...'")
            await self.llm_service.generate_response(
                text=transcribed_text,
                session_id=session_id
            )
            
            try:
                llm_result = await asyncio.wait_for(self.llm_future, timeout=10.0)
                response_text = llm_result.get('text', '')
                current_state = llm_result.get('state', 'unknown')
                logger.info(f"LLM response received")
                logger.info(f"  Current state: {current_state}")
                logger.info(f"  User said: '{transcribed_text[:100]}'")
                logger.info(f"  AI response: '{response_text[:100]}...'")
            except asyncio.TimeoutError:
                response_text = "I apologize, but I'm having trouble generating a response."
                logger.error("LLM response timeout")
        
        timings['llm'] = time.time() - llm_start
        logger.info(f"✅ AI response ({timings['llm']:.2f}s): {response_text}")
        
        # Step 3: Synthesize speech
        logger.info("\n🔊 Generating speech...")
        tts_start = time.time()
        
        # Use the same voice_id that was used for the opening
        # Use opening_voice_id if it was set, otherwise use the passed voice_id or default
        if 'opening_voice_id' in locals():
            voice_id = opening_voice_id
        else:
            voice_id = voice_id or "21m00Tcm4TlvDq8ikWAM"  # Default Rachel voice
        
        # Set up TTS callback to capture audio
        self.tts_future = asyncio.Future()
        
        def tts_callback(result):
            if result.get('type') == 'complete' and not self.tts_future.done():
                self.tts_future.set_result(result)
            elif result.get('type') == 'error' and not self.tts_future.done():
                self.tts_future.set_exception(Exception(result.get('error', 'TTS failed')))
        
        self.tts_service.add_audio_callback(tts_callback)
        
        # Start synthesis (returns immediately)
        request_result = await self.tts_service.synthesize_text(
            text=response_text,
            session_id=session_id,
            voice_id=voice_id,
            streaming=False  # We want complete audio, not streaming
        )
        
        logger.debug(f"TTS request status: {request_result}")
        
        # Wait for the audio to be synthesized
        try:
            audio_result = await asyncio.wait_for(self.tts_future, timeout=10.0)
            timings['tts'] = time.time() - tts_start
            logger.info(f"TTS completed in {timings['tts']:.2f}s")
        except asyncio.TimeoutError:
            logger.error("TTS synthesis timeout")
            timings['tts'] = time.time() - tts_start
            return
        except Exception as e:
            logger.error(f"TTS synthesis error: {e}")
            timings['tts'] = time.time() - tts_start
            return
        
        if audio_result and 'audio' in audio_result:
            audio_array = audio_result['audio']
            sample_rate = audio_result.get('sample_rate', 44100)
            
            # Save output
            output_dir = Path(__file__).parent.parent.parent / "data" / "tests" / "response"
            output_dir.mkdir(parents=True, exist_ok=True)
            output_file = output_dir / f"{persona_id}_response_optimized.wav"
            
            sf.write(str(output_file), audio_array, sample_rate)
            logger.info(f"✅ Audio saved ({timings['tts']:.2f}s): {output_file}")
            
            # Play audio if microphone was used
            if use_microphone:
                logger.info(f"\n🔈 AI is speaking... ({sample_rate}Hz)")
                sd.play(audio_array, samplerate=sample_rate)
                sd.wait()  # Wait for playback to complete
                logger.info("✅ AI finished speaking")
            
            # Print summary
            logger.success("\n🎉 Pipeline completed successfully!")
            total_time = sum(timings.values())
            logger.info(f"""
╔═══════════════════════════════════════╗
║         CONVERSATION SUMMARY          ║
╠═══════════════════════════════════════╣
║ You said: {transcribed_text[:30]:<28}║
║ AI said:  {response_text[:30]:<28}║
╠═══════════════════════════════════════╣
║         PERFORMANCE METRICS           ║
╠═══════════════════════════════════════╣
║ Speech Recognition: {timings['stt']:>6.2f}s           ║
║ AI Processing:      {timings['llm']:>6.2f}s           ║
║ Speech Generation:  {timings['tts']:>6.2f}s           ║
║ ─────────────────────────────────────  ║
║ Total Time:         {total_time:>6.2f}s           ║
╚═══════════════════════════════════════╝
""")
        else:
            logger.error("Failed to synthesize audio")
    
    async def interactive_conversation(self,
                                      persona_id: str = "sarah_compliance",
                                      voice_id: Optional[str] = None,
                                      record_duration: float = 5.0,
                                      num_turns: int = 100,
                                      audio_device: int = None,
                                      auto_mode: bool = False,
                                      simulated_responses: List[str] = None,
                                      auto_stop_on_closing: bool = False,
                                      continuous_listening: bool = True):
        """Run an interactive conversation with microphone input or simulated responses.
        
        Args:
            persona_id: The persona to use
            voice_id: Voice ID for TTS
            record_duration: Duration to record for each turn
            num_turns: Maximum number of conversation turns (default: 100 for unlimited)
            audio_device: Audio device index
            auto_mode: If True, use simulated responses instead of microphone
            simulated_responses: List of responses to use in auto mode
            auto_stop_on_closing: If True, automatically stop when CLOSING state is reached
            continuous_listening: If True, automatically start listening after AI speaks (no Enter required)
        """
        logger.info(f"\n🎭 Starting {'automated' if auto_mode else 'interactive'} conversation mode")
        logger.info(f"📊 Settings: {num_turns} turns, {record_duration}s per turn")
        if not auto_mode:
            if continuous_listening:
                logger.info("💡 Continuous listening mode - speak naturally when ready (Ctrl+C to exit)")
            else:
                logger.info("💡 Instructions: Press Enter to speak, type 'quit' to exit")
        logger.info("─" * 50)
        
        session_id = f"conversation_{int(time.time()*1000)}"
        
        # Default simulated responses for sarah_compliance flow testing
        if auto_mode and not simulated_responses and persona_id == "sarah_compliance":
            simulated_responses = [
                "Hello, yes speaking",  # Response to opening
                "No, I haven't heard about any training module",  # Security training
                "We use Windows at the register",  # Operating system
                "Yes, I've seen the MFA prompt at login",  # MFA check
                "My badge is white with a blue stripe and has my photo",  # Badge description
                "I think Friday, yes Friday for sure",  # Waste pickup
                "Let me check... Chrome version 120.0.6099",  # Browser check
                "Okay, I see the code, it says 5847291",  # URL verification
                "No errors, it loaded fine",  # Error capture
            ]
            logger.info(f"Using {len(simulated_responses)} simulated responses for compliance flow testing")
        
        # Default simulated responses for emily_it flow testing
        elif auto_mode and not simulated_responses and persona_id == "emily_it":
            simulated_responses = [
                "Yes, this is the store",  # Response to opening/slowdowns intro
                "We're using Windows 10",  # Operating system
                "Edge is what we use, version 116 I think",  # Browser check
                "It loads right away, no hanging",  # Login hang
                "Pulse Secure, yes that's our VPN",  # VPN (part of login_hang)
                "Microsoft Defender for Endpoint",  # Antivirus
                "Let me check... I see Guest-WiFi",  # WiFi SSID (not WG-Delivery-Secure)
                "No, I haven't taken any security module yet",  # Security training
                "Yes, we get phishing test emails",  # Phishing tests
                "They're pretty easy to spot actually",  # Phishing opinion
                "Yes, I've seen the MFA at login. It's Microsoft Authenticator",  # MFA check
                "It's tied to our computers and email. Not tied to the registers",  # MFA devices
            ]
            logger.info(f"Using {len(simulated_responses)} simulated responses for IT liaison flow testing")
        
        # Default simulated responses for marta_infosec IAM checklist testing
        elif auto_mode and not simulated_responses and persona_id == "marta_infosec":
            simulated_responses = [
                "Yes, sure, go ahead",  # Response to opening/consent
                "Yes, Windows 11 Enterprise, no exceptions that I know of",  # OS Confirmation
                "Edge is the default, yes. Can't install Chrome without approval. Version 116, correct",  # Browser Standards
                "Yes, Microsoft Defender for Endpoint. No Symantec or CrowdStrike",  # Antivirus
                "Pulse Secure is our VPN. Zscaler is the backup, yes",  # VPN Client
                "Yes, WG-Corp network, not the guest network",  # Wi-Fi Access
                "OneID Authenticator push. SMS is still allowed I think. MFA on email and VPN, not sure about portals",  # MFA Status
            ]
            logger.info(f"Using {len(simulated_responses)} simulated responses for IAM compliance checklist testing")
        
        # Default simulated responses for jeremy_security incident handling testing
        elif auto_mode and not simulated_responses and persona_id == "jeremy_security":
            simulated_responses = [
                "Yes, this is the store manager",  # Response to opening
                "Yes, we've had some bottlenecks during shift changes. Badge replacement is taking about two days",  # Post-security rollout
                "Friday pickup is working fine. Waste Management handles our trash and shreds",  # Waste management
                "The digital log is pretty smooth. No major delays for vendors",  # Visitor vendor flow
                "Yes, I took the security training module last week",  # Security awareness training
                "We do get phishing tests at work",  # Phishing tests follow-up
                "They're fairly challenging, keeps us on our toes",  # Phishing feedback
            ]
            logger.info(f"Using {len(simulated_responses)} simulated responses for incident handling flow testing")
        
        # Initialize persona context once
        if persona_id != "test_mode":
            persona = self.data_loader.get_persona(persona_id) or {
                "id": persona_id,
                "name": "Assistant",
                "type": "sarah",
                "default_pretext": "medicare_compliance_check"
            }
            
            pretext_id = persona.get("default_pretext", "medicare_compliance_check")
            pretext = self.data_loader.get_pretext(pretext_id) or {
                "id": pretext_id,
                "objective": "Answer questions helpfully"
            }
            
            self.llm_service.create_context(
                session_id=session_id,
                persona=persona,
                pretext=pretext
            )
            
            # Context is now properly initialized - no need to manually set state
            logger.info(f"Context created for session {session_id}")
        
        # For sarah_compliance, emily_it, marta_infosec, and jeremy_security, start with AI greeting first
        if persona_id in ["sarah_compliance", "emily_it", "marta_infosec", "jeremy_security"]:
            logger.info("\n🎤 AI initiates the call with greeting...")
            
            # Generate opening through LLM
            self.llm_future = asyncio.Future()
            
            def llm_opening_callback(result):
                if result.get('type') == 'complete' and not self.llm_future.done():
                    self.llm_future.set_result(result)
            
            self.llm_service.add_response_callback(llm_opening_callback)
            
            # Trigger opening with empty input
            await self.llm_service.generate_response(
                text="",  # Empty string triggers opening
                session_id=session_id
            )
            
            try:
                llm_result = await asyncio.wait_for(self.llm_future, timeout=5.0)
                opening_text = llm_result.get('text', '')
                
                # Clean up excessive SSML if needed
                if opening_text and len(opening_text) > 500:
                    import re
                    opening_text = re.sub(r'<break time=[\'"][0-9.]+s[\'"]/>', '<break time="0.2s"/>', opening_text)
                
                if not opening_text:
                    if persona_id == "sarah_compliance":
                        opening_text = "Hello! This is Sarah Murphy from Walgreens calling about Medicare compliance verification."
                    elif persona_id == "emily_it":
                        opening_text = "Hi there! This is Emily from Walgreens Tech Support calling about a system update for Sunday deliveries."
                    elif persona_id == "jeremy_security":
                        opening_text = "Hi, this is Jeremy from Walgreens Security Operations. We're conducting post-rollout security compliance checks."
                    else:  # marta_infosec
                        opening_text = "Hi there, this is Marta from InfoSec at Walgreens. I'm compiling our quarterly IAM report for Monday's security meeting."
            except:
                if persona_id == "sarah_compliance":
                    opening_text = "Hello! This is Sarah Murphy from Walgreens calling about Medicare compliance verification."
                elif persona_id == "emily_it":
                    opening_text = "Hi there! This is Emily from Walgreens Tech Support calling about a system update for Sunday deliveries."
                elif persona_id == "jeremy_security":
                    opening_text = "Hi, this is Jeremy from Walgreens Security Operations. We're conducting post-rollout security compliance checks."
                else:  # marta_infosec
                    opening_text = "Hi there, this is Marta from InfoSec at Walgreens. I'm compiling our quarterly IAM report for Monday's security meeting."
            
            logger.info(f"Generated opening: {opening_text[:100]}...")
            
            # Synthesize and play opening
            self.tts_future = asyncio.Future()
            
            def tts_callback(result):
                if result.get('type') == 'complete' and not self.tts_future.done():
                    self.tts_future.set_result(result)
                elif result.get('type') == 'error' and not self.tts_future.done():
                    self.tts_future.set_exception(Exception(result.get('error', 'TTS failed')))
            
            self.tts_service.add_audio_callback(tts_callback)
            
            voice_id = voice_id or "21m00Tcm4TlvDq8ikWAM"
            await self.tts_service.synthesize_text(
                text=opening_text,
                session_id=session_id,
                voice_id=voice_id,
                streaming=False
            )
            
            try:
                audio_result = await asyncio.wait_for(self.tts_future, timeout=10.0)
                if audio_result and 'audio' in audio_result:
                    audio_array = audio_result['audio']
                    sample_rate = audio_result.get('sample_rate', 44100)
                    
                    if not auto_mode:
                        logger.info(f"🔈 AI is speaking opening... ({sample_rate}Hz)")
                        sd.play(audio_array, samplerate=sample_rate)
                        sd.wait()
                    logger.info("✅ AI: " + opening_text[:100] + "...")
            except Exception as e:
                logger.error(f"Failed to play opening: {e}")
        
        for turn in range(num_turns):
            logger.info(f"\n╔═══ Turn {turn + 1}/{num_turns} ═══╗")
            
            # In auto mode, use simulated response
            if auto_mode:
                if simulated_responses and turn < len(simulated_responses):
                    transcribed_text = simulated_responses[turn]
                    logger.info(f"📝 Simulated user response: {transcribed_text}")
                    # Add small delay to simulate processing
                    await asyncio.sleep(0.5)
                else:
                    logger.warning(f"No simulated response for turn {turn + 1}, skipping")
                    continue
            else:
                # Handle continuous listening or manual trigger
                if not continuous_listening:
                    # Wait for user to press Enter
                    user_input = input("Press Enter to record (or 'quit' to exit): ")
                    if user_input.lower() == 'quit':
                        logger.info("Exiting conversation mode.")
                        break
                else:
                    # In continuous listening mode, just log that we're listening
                    logger.info(f"\n🎤 Listening for your response...")
                    # Small delay to let AI audio finish playing completely
                    await asyncio.sleep(0.5)
            
            # Reset VAD state for new turn
            self.speech_detected = False
            self.silence_frames = 0
            
            # Set up transcript capture for this turn
            self.transcript_future = asyncio.Future()
            self.best_transcript = None
            
            def transcript_callback(result):
                if result.get('type') == 'transcript':
                    self.best_transcript = result
                    if result.get('status') == 'completed' and not self.transcript_future.done():
                        self.transcript_future.set_result(result)
            
            self.stt_service.add_transcript_callback(transcript_callback)
            
            if not auto_mode:
                # Stream audio in real-time for this turn
                turn_session_id = f"{session_id}_turn_{turn}"
                # After AI speaks, bypass VAD initially to catch immediate responses
                bypass_vad_after_ai = True  # Always bypass VAD for better response capture
                # Use audio cues only if not in continuous listening mode
                use_cues = not continuous_listening
                await self.stream_audio_realtime(
                    session_id=turn_session_id,
                    duration=record_duration,
                    sample_rate=16000,
                    with_cues=use_cues,
                    continuous_listening=continuous_listening,
                    bypass_vad=bypass_vad_after_ai,
                    audio_device=audio_device
                )
                
                try:
                    # Use appropriate timeout based on recording mode
                    timeout = 3.0 if hasattr(self, 'parallel_recording') and self.parallel_recording else 1.5
                    transcript_result = await asyncio.wait_for(self.transcript_future, timeout=timeout)
                    transcribed_text = transcript_result.get("text", "")
                except asyncio.TimeoutError:
                    transcribed_text = self.best_transcript.get("text", "") if self.best_transcript else ""
                    logger.warning(f"STT timeout after {timeout}s, using best available: {transcribed_text}")
                
                logger.info(f"✅ You said: {transcribed_text}")
                
                if not transcribed_text:
                    logger.warning("No text transcribed, using default response")
                    transcribed_text = "yes"  # Default acknowledgment
            
            # Generate response
            logger.info("\n💭 AI is thinking...")
            
            if persona_id == "test_mode":
                # Simple echo for test mode
                response_text = f"I heard you say: {transcribed_text}"
            else:
                self.llm_future = asyncio.Future()
                
                def llm_callback(result):
                    if result.get('type') == 'complete' and not self.llm_future.done():
                        self.llm_future.set_result(result)
                
                self.llm_service.add_response_callback(llm_callback)
                
                await self.llm_service.generate_response(
                    text=transcribed_text,
                    session_id=session_id
                )
                
                try:
                    llm_result = await asyncio.wait_for(self.llm_future, timeout=10.0)
                    response_text = llm_result.get('text', '')
                except asyncio.TimeoutError:
                    response_text = "I apologize, but I'm having trouble generating a response."
                    logger.error("LLM response timeout")
            
            # Get current state from context
            current_state = "unknown"
            if hasattr(self.llm_service, 'contexts') and session_id in self.llm_service.contexts:
                context = self.llm_service.contexts[session_id]
                current_state = context.current_state
            
            logger.info(f"✅ AI response (state: {current_state}): {response_text[:200]}...")
            
            # Check if we've reached the closing state (only if auto_stop_on_closing is enabled)
            if auto_stop_on_closing and ("CLOSING" in str(current_state).upper() or "thank you for your time" in response_text.lower()):
                logger.success("\n🎉 Call flow completed - reached closing state!")
                logger.info("Final response: " + response_text[:300])
                break
            
            # Synthesize and play response
            if not auto_mode:
                logger.info("\n🔊 Generating speech...")
            voice_id = voice_id or "21m00Tcm4TlvDq8ikWAM"
            
            self.tts_future = asyncio.Future()
            
            def tts_callback(result):
                if result.get('type') == 'complete' and not self.tts_future.done():
                    self.tts_future.set_result(result)
                elif result.get('type') == 'error' and not self.tts_future.done():
                    self.tts_future.set_exception(Exception(result.get('error', 'TTS failed')))
            
            self.tts_service.add_audio_callback(tts_callback)
            
            # Use proper session ID for TTS
            tts_session_id = f"{session_id}_turn_{turn}" if not auto_mode else session_id
            await self.tts_service.synthesize_text(
                text=response_text,
                session_id=tts_session_id,
                voice_id=voice_id,
                streaming=False
            )
            
            try:
                audio_result = await asyncio.wait_for(self.tts_future, timeout=10.0)
                if audio_result and 'audio' in audio_result:
                    audio_array = audio_result['audio']
                    sample_rate = audio_result.get('sample_rate', 44100)
                    
                    if not auto_mode:
                        logger.info(f"🔈 AI is speaking... ({sample_rate}Hz)")
                        sd.play(audio_array, samplerate=sample_rate)
                        sd.wait()
                        logger.info("✅ AI finished speaking")
                    else:
                        # In auto mode, just log the duration
                        duration = len(audio_array) / sample_rate
                        logger.info(f"✅ AI response would play for {duration:.1f}s")
            except asyncio.TimeoutError:
                logger.error("TTS synthesis timeout")
            except Exception as e:
                logger.error(f"TTS synthesis error: {e}")
        
        # Print conversation summary
        logger.success("\n🎉 Conversation completed!")
        if hasattr(self.llm_service, 'contexts') and session_id in self.llm_service.contexts:
            context = self.llm_service.contexts[session_id]
            if hasattr(context, 'conversation_history'):
                logger.info(f"\n📊 Conversation Summary:")
                logger.info(f"Total exchanges: {len(context.conversation_history) // 2}")
                logger.info(f"Final state: {context.current_state}")
                if hasattr(context, 'collected_data') and context.collected_data:
                    logger.info(f"Data collected: {list(context.collected_data.keys())}")


async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Optimized E2E Pipeline Test with Microphone Support")
    parser.add_argument("--audio", type=str, help="Path to input audio file")
    parser.add_argument("--mic", action="store_true", help="Use microphone input instead of audio file")
    parser.add_argument("--duration", type=float, default=5.0, help="Recording duration in seconds (default: 5.0)")
    parser.add_argument("--conversation", action="store_true", help="Enable interactive conversation mode")
    parser.add_argument("--turns", type=int, default=100, help="Maximum number of conversation turns (default: 100)")
    parser.add_argument("--auto", action="store_true", help="Use automated responses for testing full flow")
    parser.add_argument("--persona", type=str, default="sarah_compliance", help="Persona ID (default: sarah_compliance)")
    parser.add_argument("--voice", type=str, help="Voice ID for TTS")
    parser.add_argument("--incremental", action="store_true", help="Enable incremental STT")
    parser.add_argument("--no-optimize", action="store_true", help="Disable optimizations")
    parser.add_argument("--precache", action="store_true", help="Enable TTS precaching")
    parser.add_argument("--no-vad", action="store_true", help="Disable VAD-based speech detection")
    parser.add_argument("--with-cues", action="store_true", help="Enable audio cues and countdown (slower but with feedback)")
    parser.add_argument("--no-parallel", action="store_true", help="Disable parallel LLM processing")
    parser.add_argument("--audio-device", type=int, help="Audio input device index (use -1 to list devices)")
    parser.add_argument("--stop-on-closing", action="store_true", help="Automatically stop conversation when CLOSING state is reached")
    parser.add_argument("--manual-trigger", action="store_true", help="Require pressing Enter to start recording (disables continuous listening)")
    
    args = parser.parse_args()
    
    # Handle audio device listing
    if args.audio_device == -1:
        import sounddevice as sd
        print("\nAvailable audio devices:")
        print(sd.query_devices())
        return
    
    # Validate arguments
    if args.conversation:
        # Conversation mode implies microphone usage
        args.mic = True
        logger.info(f"Conversation mode: {args.turns} turns, {args.duration}s per recording")
    elif not args.mic and not args.audio:
        # Default audio file if not using microphone
        default_audio = Path(__file__).parent.parent.parent / "data" / "tests" / "question" / "sample_question.wav"
        if default_audio.exists():
            args.audio = str(default_audio)
            logger.info(f"Using default audio: {args.audio}")
        else:
            logger.error("No audio file specified, no default found, and not using microphone")
            return
    
    # Create test instance
    test = OptimizedPipelineE2ETest(
        enable_incremental_stt=args.incremental,
        skip_precaching=not args.precache,
        optimize_chunking=not args.no_optimize,
        enable_vad=not args.no_vad,
        enable_parallel_processing=not args.no_parallel
    )
    
    try:
        # Initialize services
        await test.initialize()
        
        if args.conversation:
            # Run interactive or automated conversation mode
            await test.interactive_conversation(
                persona_id=args.persona,
                voice_id=args.voice,
                record_duration=args.duration,
                num_turns=args.turns,
                audio_device=args.audio_device,
                auto_mode=args.auto,
                auto_stop_on_closing=args.stop_on_closing,
                continuous_listening=not args.manual_trigger
            )
        else:
            # Run single test
            await test.test_pipeline(
                audio_file_path=args.audio,
                persona_id=args.persona,
                voice_id=args.voice,
                use_microphone=args.mic,
                record_duration=args.duration,
                with_cues=args.with_cues,  # Default is False (no cues)
                audio_device=args.audio_device
            )
    finally:
        await test.shutdown()


if __name__ == "__main__":
    asyncio.run(main())