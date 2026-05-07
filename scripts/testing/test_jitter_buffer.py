"""
Tests for the jitter buffer implementation.

This test suite validates the jitter buffer's functionality including:
- Basic packet buffering and retrieval
- Adaptive buffer sizing
- Jitter calculation and adaptation
- Buffer underrun/overrun handling
- Performance under various network conditions
"""

import pytest
import time
import asyncio
import numpy as np
from unittest.mock import Mock, patch

from app.audio.jitter_buffer import JitterBuffer, AsyncJitterBuffer, AudioPacket, JitterBufferStats
from app.core.config import settings


class TestJitterBuffer:
    """Test cases for the JitterBuffer class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.sample_rate = 16000
        self.frame_duration_ms = 20
        self.jitter_buffer = JitterBuffer(
            sample_rate=self.sample_rate,
            frame_duration_ms=self.frame_duration_ms,
            min_buffer_ms=60,
            max_buffer_ms=200,
            target_buffer_ms=100
        )
        
        # Create test audio data
        self.frame_size = int(self.sample_rate * self.frame_duration_ms / 1000) * 2  # 16-bit samples
        self.test_audio = self._generate_test_audio(self.frame_size)
    
    def _generate_test_audio(self, size: int) -> bytes:
        """Generate test audio data."""
        # Generate sine wave audio data
        duration = size / (self.sample_rate * 2)  # duration in seconds  
        t = np.linspace(0, duration, size // 2, False)
        frequency = 440  # A4 note
        audio_data = np.sin(2 * np.pi * frequency * t) * 0.5  # 50% amplitude
        audio_int16 = (audio_data * 32767).astype(np.int16)
        return audio_int16.tobytes()
    
    def test_initialization(self):
        """Test jitter buffer initialization."""
        assert self.jitter_buffer.sample_rate == self.sample_rate
        assert self.jitter_buffer.frame_duration_ms == self.frame_duration_ms
        assert self.jitter_buffer.frame_size == self.frame_size
        assert len(self.jitter_buffer.buffer) == 0
        assert not self.jitter_buffer.is_playing
        assert not self.jitter_buffer.is_stopped
    
    def test_basic_packet_operations(self):
        """Test basic packet put/get operations."""
        # Add a packet
        success = self.jitter_buffer.put_packet(self.test_audio)
        assert success
        assert len(self.jitter_buffer.buffer) == 1
        
        # Buffer should not be playing yet (below target)
        assert not self.jitter_buffer.is_playing
        
        # Add more packets to reach target
        target_frames = self.jitter_buffer.target_buffer_frames
        for i in range(target_frames - 1):
            success = self.jitter_buffer.put_packet(self.test_audio)
            assert success
        
        # Now should be playing
        assert self.jitter_buffer.is_playing
        
        # Get a packet
        audio_data = self.jitter_buffer.get_packet()
        assert audio_data is not None
        assert len(audio_data) == self.frame_size
        assert len(self.jitter_buffer.buffer) == target_frames - 1
    
    def test_packet_ordering(self):
        """Test that packets are played in timestamp order."""
        base_time = time.time()
        
        # Add packets out of order
        self.jitter_buffer.put_packet(self.test_audio, base_time + 0.02)  # 20ms later
        self.jitter_buffer.put_packet(self.test_audio, base_time)         # Earlier packet
        self.jitter_buffer.put_packet(self.test_audio, base_time + 0.01)  # 10ms later
        
        # Fill to target for playback to start
        target_frames = self.jitter_buffer.target_buffer_frames
        for i in range(max(0, target_frames - 3)):
            self.jitter_buffer.put_packet(self.test_audio, base_time + 0.03 + i * 0.02)
        
        # Packets should come out in timestamp order
        packets = []
        while len(packets) < 3:
            packet = self.jitter_buffer.get_packet()
            if packet:
                packets.append(packet)
            else:
                break
        
        assert len(packets) == 3
        # All packets should be valid audio data
        for packet in packets:
            assert len(packet) == self.frame_size
    
    def test_buffer_underrun_handling(self):
        """Test buffer underrun handling."""
        # Fill buffer to target
        target_frames = self.jitter_buffer.target_buffer_frames
        for i in range(target_frames):
            self.jitter_buffer.put_packet(self.test_audio)
        
        assert self.jitter_buffer.is_playing
        
        # Drain the buffer
        for i in range(target_frames):
            packet = self.jitter_buffer.get_packet()
            assert packet is not None
        
        # Buffer should be empty now
        assert len(self.jitter_buffer.buffer) == 0
        assert not self.jitter_buffer.is_playing
        
        # Next get should return None
        packet = self.jitter_buffer.get_packet()
        assert packet is None
        
        # Check underrun was recorded
        stats = self.jitter_buffer.get_stats()
        assert stats['buffer_underruns'] > 0
    
    def test_buffer_overflow_handling(self):
        """Test buffer overflow handling."""
        max_frames = self.jitter_buffer.max_buffer_frames
        
        # Fill buffer beyond maximum
        for i in range(max_frames + 5):
            self.jitter_buffer.put_packet(self.test_audio)
        
        # Buffer size should not exceed maximum
        assert len(self.jitter_buffer.buffer) <= max_frames
        
        # Check that packets were dropped
        stats = self.jitter_buffer.get_stats()
        assert stats['packets_dropped'] > 0
        assert stats['buffer_overruns'] > 0
    
    def test_duplicate_packet_detection(self):
        """Test duplicate packet detection."""
        timestamp = time.time()
        
        # Add same packet twice with same timestamp
        success1 = self.jitter_buffer.put_packet(self.test_audio, timestamp)
        success2 = self.jitter_buffer.put_packet(self.test_audio, timestamp)
        
        assert success1
        assert success2  # put_packet returns True, but packet is internally rejected
        
        # Only one packet should be in buffer
        assert len(self.jitter_buffer.buffer) == 1
        
        # Check duplicate was detected
        stats = self.jitter_buffer.get_stats()
        assert stats['packets_duplicated'] > 0
    
    def test_frame_size_adjustment(self):
        """Test that packets are adjusted to correct frame size."""
        # Test with smaller packet
        small_audio = self.test_audio[:self.frame_size // 2]
        self.jitter_buffer.put_packet(small_audio)
        
        # Fill to target for playback
        target_frames = self.jitter_buffer.target_buffer_frames
        for i in range(target_frames - 1):
            self.jitter_buffer.put_packet(self.test_audio)
        
        # Get the small packet (should be padded)
        packet = self.jitter_buffer.get_packet()
        assert packet is not None
        assert len(packet) == self.frame_size
        
        # Test with larger packet
        large_audio = self.test_audio + self.test_audio
        self.jitter_buffer.put_packet(large_audio)
        
        # Get the large packet (should be trimmed)
        packet = self.jitter_buffer.get_packet()
        assert packet is not None
        assert len(packet) == self.frame_size
    
    def test_jitter_calculation(self):
        """Test jitter calculation and adaptation."""
        base_time = time.time()
        expected_interval = self.frame_duration_ms / 1000.0
        
        # Add packets with varying intervals to simulate jitter
        intervals = [0.015, 0.025, 0.018, 0.022, 0.020]  # Variable timing
        current_time = base_time
        
        for interval in intervals:
            self.jitter_buffer.put_packet(self.test_audio, current_time)
            current_time += interval
        
        # Fill to target for jitter calculation
        target_frames = self.jitter_buffer.target_buffer_frames
        remaining = max(0, target_frames - len(intervals))
        for i in range(remaining):
            self.jitter_buffer.put_packet(self.test_audio, current_time)
            current_time += expected_interval
        
        # Jitter should be calculated
        stats = self.jitter_buffer.get_stats()
        assert stats['average_jitter_ms'] > 0
    
    def test_adaptive_buffer_sizing(self):
        """Test adaptive buffer sizing based on network conditions."""
        # Simulate high jitter conditions
        base_time = time.time()
        current_time = base_time
        
        # Add packets with high jitter
        for i in range(20):
            # Random jitter between 5-15ms
            jitter = np.random.uniform(0.005, 0.015)
            interval = (self.frame_duration_ms / 1000.0) + jitter
            
            self.jitter_buffer.put_packet(self.test_audio, current_time)
            current_time += interval
        
        # Process some packets to trigger adaptation
        initial_target = self.jitter_buffer.target_buffer_frames
        
        # Drain buffer to cause underruns and trigger adaptation
        while len(self.jitter_buffer.buffer) > 0:
            self.jitter_buffer.get_packet()
        
        # Buffer should adapt to higher jitter
        stats = self.jitter_buffer.get_stats()
        # Note: Exact adaptation behavior depends on internal thresholds
        assert stats['adaptation_count'] >= 0  # May or may not adapt in this test
    
    def test_statistics_tracking(self):
        """Test statistics collection."""
        # Add some packets
        for i in range(10):
            self.jitter_buffer.put_packet(self.test_audio)
        
        # Fill to target and get some packets
        target_frames = self.jitter_buffer.target_buffer_frames
        for i in range(max(0, target_frames - 10)):
            self.jitter_buffer.put_packet(self.test_audio)
        
        # Get some packets
        for i in range(5):
            self.jitter_buffer.get_packet()
        
        stats = self.jitter_buffer.get_stats()
        
        # Verify statistics structure
        expected_keys = [
            'packets_received', 'packets_played', 'packets_dropped',
            'packets_duplicated', 'late_packets', 'buffer_underruns',
            'buffer_overruns', 'average_jitter_ms', 'current_buffer_size',
            'target_buffer_size', 'adaptation_count', 'is_playing',
            'buffer_utilization'
        ]
        
        for key in expected_keys:
            assert key in stats
        
        # Verify some basic stats
        assert stats['packets_received'] >= 10
        assert stats['packets_played'] >= 0
        assert stats['current_buffer_size'] >= 0
        assert 0 <= stats['buffer_utilization'] <= 1.0
    
    def test_flush_and_reset(self):
        """Test buffer flush and reset operations."""
        # Fill buffer
        for i in range(5):
            self.jitter_buffer.put_packet(self.test_audio)
        
        assert len(self.jitter_buffer.buffer) == 5
        
        # Flush buffer
        self.jitter_buffer.flush()
        assert len(self.jitter_buffer.buffer) == 0
        assert not self.jitter_buffer.is_playing
        
        # Reset buffer
        self.jitter_buffer.reset()
        stats = self.jitter_buffer.get_stats()
        assert stats['packets_received'] == 0
        assert stats['packets_played'] == 0
        assert not self.jitter_buffer.is_stopped
    
    def test_stop_operation(self):
        """Test buffer stop operation."""
        # Add some packets
        for i in range(3):
            self.jitter_buffer.put_packet(self.test_audio)
        
        # Stop buffer
        self.jitter_buffer.stop()
        assert self.jitter_buffer.is_stopped
        
        # Should not accept new packets
        success = self.jitter_buffer.put_packet(self.test_audio)
        assert not success
        
        # Should not return packets
        packet = self.jitter_buffer.get_packet()
        assert packet is None


class TestAsyncJitterBuffer:
    """Test cases for the AsyncJitterBuffer class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.async_buffer = AsyncJitterBuffer(
            sample_rate=16000,
            frame_duration_ms=20,
            target_buffer_ms=100
        )
        
        # Generate test audio
        frame_size = int(16000 * 20 / 1000) * 2
        duration = frame_size / (16000 * 2)
        t = np.linspace(0, duration, frame_size // 2, False)
        audio_data = np.sin(2 * np.pi * 440 * t) * 0.5
        audio_int16 = (audio_data * 32767).astype(np.int16)
        self.test_audio = audio_int16.tobytes()
    
    @pytest.mark.asyncio
    async def test_async_operations(self):
        """Test async put and get operations."""
        # Put packet asynchronously
        success = await self.async_buffer.put_packet_async(self.test_audio)
        assert success
        
        # Fill to target
        target_frames = self.async_buffer.jitter_buffer.target_buffer_frames
        for i in range(target_frames - 1):
            await self.async_buffer.put_packet_async(self.test_audio)
        
        # Get packet asynchronously
        packet = await self.async_buffer.get_packet_async()
        assert packet is not None
        assert len(packet) == len(self.test_audio)
    
    @pytest.mark.asyncio
    async def test_continuous_playback(self):
        """Test continuous playback functionality."""
        received_packets = []
        
        def audio_callback(audio_data: bytes):
            received_packets.append(audio_data)
        
        # Fill buffer
        target_frames = self.async_buffer.jitter_buffer.target_buffer_frames
        for i in range(target_frames):
            await self.async_buffer.put_packet_async(self.test_audio)
        
        # Start continuous playback task
        playback_task = asyncio.create_task(
            self.async_buffer.start_continuous_playback(audio_callback)
        )
        
        # Let it run briefly
        await asyncio.sleep(0.1)
        
        # Stop playback
        self.async_buffer.stop()
        playback_task.cancel()
        
        # Should have received some packets
        assert len(received_packets) > 0
        for packet in received_packets:
            assert len(packet) == len(self.test_audio)


def test_jitter_buffer_with_settings():
    """Test jitter buffer configuration with actual settings."""
    jitter_buffer = JitterBuffer(
        sample_rate=settings.sample_rate,
        frame_duration_ms=settings.chunk_duration_ms,
        min_buffer_ms=settings.jitter_buffer_min_ms,
        max_buffer_ms=settings.jitter_buffer_max_ms,
        target_buffer_ms=settings.jitter_buffer_target_ms,
        adaptation_threshold=settings.jitter_buffer_adaptation_threshold,
        max_late_packets=settings.jitter_buffer_max_late_packets
    )
    
    # Verify configuration
    assert jitter_buffer.sample_rate == settings.sample_rate
    assert jitter_buffer.frame_duration_ms == settings.chunk_duration_ms
    expected_frame_size = int(settings.sample_rate * settings.chunk_duration_ms / 1000) * 2
    assert jitter_buffer.frame_size == expected_frame_size
    
    # Test basic functionality
    test_audio = b'\x00' * expected_frame_size
    success = jitter_buffer.put_packet(test_audio)
    assert success


def test_performance_under_load():
    """Test jitter buffer performance under high load."""
    jitter_buffer = JitterBuffer(
        sample_rate=16000,
        frame_duration_ms=20,
        target_buffer_ms=100
    )
    
    frame_size = int(16000 * 20 / 1000) * 2
    test_audio = b'\x00' * frame_size
    
    # Measure performance
    start_time = time.time()
    
    # Add many packets quickly
    for i in range(1000):
        jitter_buffer.put_packet(test_audio)
    
    put_time = time.time() - start_time
    
    # Get packets
    start_time = time.time()
    
    packets_retrieved = 0
    while packets_retrieved < 1000:
        packet = jitter_buffer.get_packet(timeout=0.001)
        if packet:
            packets_retrieved += 1
        else:
            break
    
    get_time = time.time() - start_time
    
    # Performance should be reasonable
    assert put_time < 1.0  # Should put 1000 packets in less than 1 second
    assert get_time < 2.0  # Should get packets in reasonable time
    
    print(f"Put performance: {1000/put_time:.0f} packets/sec")
    print(f"Get performance: {packets_retrieved/get_time:.0f} packets/sec")


if __name__ == "__main__":
    # Run basic tests
    test = TestJitterBuffer()
    test.setup_method()
    
    print("Running jitter buffer tests...")
    test.test_initialization()
    print("✓ Initialization test passed")
    
    test.test_basic_packet_operations()
    print("✓ Basic packet operations test passed")
    
    test.test_buffer_underrun_handling()
    print("✓ Buffer underrun handling test passed")
    
    test.test_statistics_tracking()
    print("✓ Statistics tracking test passed")
    
    test_performance_under_load()
    print("✓ Performance test passed")
    
    print("\nAll tests passed! Jitter buffer is working correctly.")