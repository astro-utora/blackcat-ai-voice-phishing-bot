# Jitter Buffer Implementation Guide

This guide explains the jitter buffer implementation for the SIP voice bot and how to configure and use it effectively.

## Overview

A jitter buffer is a crucial component in VoIP applications that smooths out variations in packet arrival times (jitter) to provide consistent, high-quality audio playback. Our implementation provides:

- **Adaptive buffering** that adjusts to network conditions
- **Packet reordering** to handle out-of-order delivery
- **Buffer underrun/overrun protection**
- **Comprehensive metrics** for monitoring and debugging
- **Configurable parameters** for different network environments

## Architecture

### Components

1. **JitterBuffer** - Core buffering logic with timing management
2. **AsyncJitterBuffer** - Async wrapper for integration with asyncio
3. **AudioDevice** - Modified to use jitter buffers for SIP audio
4. **SIPConnector** - Manages jitter buffers for active calls
5. **Metrics** - Prometheus metrics for monitoring performance

### Audio Flow

```
Inbound Audio:  SIP → AudioDevice.onFrameReceived → JitterBuffer → Audio Processing
Outbound Audio: Audio Generation → JitterBuffer → AudioDevice.onFrameRequested → SIP
```

## Configuration

### Environment Variables

Add these settings to your `.env` file:

```bash
# Jitter Buffer Settings
ENABLE_JITTER_BUFFER=true                    # Enable/disable jitter buffering
JITTER_BUFFER_MIN_MS=60                      # Minimum buffer size (milliseconds)
JITTER_BUFFER_MAX_MS=200                     # Maximum buffer size (milliseconds)
JITTER_BUFFER_TARGET_MS=100                  # Target buffer size (milliseconds)
JITTER_BUFFER_ADAPTATION_THRESHOLD=0.1       # Adaptation sensitivity (0.0-1.0)
JITTER_BUFFER_MAX_LATE_PACKETS=3             # Max consecutive late packets before adaptation
```

### Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enable_jitter_buffer` | `true` | Master switch for jitter buffering |
| `jitter_buffer_min_ms` | `60` | Minimum buffer depth (prevents underruns) |
| `jitter_buffer_max_ms` | `200` | Maximum buffer depth (prevents excessive latency) |
| `jitter_buffer_target_ms` | `100` | Initial/target buffer depth |
| `jitter_buffer_adaptation_threshold` | `0.1` | Buffer utilization threshold for adaptation |
| `jitter_buffer_max_late_packets` | `3` | Late packet tolerance before size adaptation |

### Tuning Guidelines

#### Low-Latency Networks (LAN, high-quality connections)
```bash
JITTER_BUFFER_MIN_MS=40
JITTER_BUFFER_MAX_MS=120
JITTER_BUFFER_TARGET_MS=60
```

#### Standard Internet Connections
```bash
JITTER_BUFFER_MIN_MS=60
JITTER_BUFFER_MAX_MS=200
JITTER_BUFFER_TARGET_MS=100
```

#### Poor Network Conditions (cellular, satellite)
```bash
JITTER_BUFFER_MIN_MS=100
JITTER_BUFFER_MAX_MS=300
JITTER_BUFFER_TARGET_MS=150
```

## Usage

### Basic Usage

The jitter buffer is automatically integrated into the SIP connector when enabled. No code changes are required for basic usage:

```python
from app.services.sip_connector import SIPConnector

# Jitter buffer is automatically used when enabled in config
sip_connector = SIPConnector()
```

### Getting Statistics

Monitor jitter buffer performance:

```python
# Get comprehensive jitter buffer statistics
stats = sip_connector.get_jitter_buffer_stats()

if stats:
    print(f"Call ID: {stats['call_id']}")
    
    if stats['inbound_jitter_buffer']:
        inbound = stats['inbound_jitter_buffer']
        print(f"Inbound buffer size: {inbound['current_buffer_size']}")
        print(f"Inbound jitter: {inbound['average_jitter_ms']:.2f}ms")
        print(f"Underruns: {inbound['buffer_underruns']}")
    
    if stats['outbound_jitter_buffer']:
        outbound = stats['outbound_jitter_buffer']
        print(f"Outbound buffer size: {outbound['current_buffer_size']}")
        print(f"Adaptation count: {outbound['adaptation_count']}")
```

### Manual Buffer Control

For advanced use cases, you can create and manage buffers manually:

```python
from app.audio.jitter_buffer import JitterBuffer

# Create custom jitter buffer
buffer = JitterBuffer(
    sample_rate=16000,
    frame_duration_ms=20,
    target_buffer_ms=80
)

# Add audio packets
audio_data = b'\x00' * 640  # 20ms of 16kHz mono audio
success = buffer.put_packet(audio_data)

# Retrieve audio for playback
playback_audio = buffer.get_packet(timeout=0.01)

# Get performance statistics
stats = buffer.get_stats()
```

## Monitoring

### Prometheus Metrics

The following metrics are available for monitoring:

| Metric | Type | Description |
|--------|------|-------------|
| `aivoice_jitter_buffer_size` | Gauge | Current buffer size in packets |
| `aivoice_jitter_buffer_underruns_total` | Counter | Total underrun events |
| `aivoice_jitter_buffer_overruns_total` | Counter | Total overrun events |
| `aivoice_jitter_buffer_packets_dropped_total` | Counter | Total dropped packets |
| `aivoice_network_jitter_seconds` | Histogram | Network jitter measurements |
| `aivoice_jitter_buffer_adaptations_total` | Counter | Buffer size adaptations |

### Key Performance Indicators

Monitor these metrics for optimal performance:

1. **Buffer Underruns** - Should be minimal (< 1% of playback events)
2. **Network Jitter** - Shows network quality (lower is better)
3. **Adaptation Count** - Indicates network stability
4. **Buffer Utilization** - Should stay within target range

### Grafana Dashboard

Example Grafana queries for monitoring:

```promql
# Buffer underrun rate
rate(aivoice_jitter_buffer_underruns_total[5m])

# Average network jitter
rate(aivoice_network_jitter_seconds_sum[5m]) / rate(aivoice_network_jitter_seconds_count[5m])

# Buffer size over time
aivoice_jitter_buffer_size

# Adaptation frequency
rate(aivoice_jitter_buffer_adaptations_total[5m])
```

## Testing

### Running Tests

Execute the test suite:

```bash
# Run basic jitter buffer tests
python -m pytest tests/test_jitter_buffer.py -v

# Run performance demonstration
python scripts/test_jitter_buffer_demo.py --duration 10 --plot

# Test specific network conditions
python scripts/test_jitter_buffer_demo.py --conditions high_jitter bursty packet_loss
```

### Performance Demo

The demo script simulates various network conditions and compares performance with and without jitter buffering:

```bash
# Full performance comparison with charts
python scripts/test_jitter_buffer_demo.py --plot

# Quick test of high-jitter conditions
python scripts/test_jitter_buffer_demo.py --conditions high_jitter --duration 5
```

Expected improvements with jitter buffer:
- **50-90% reduction** in audio underruns
- **60-80% reduction** in timing jitter
- **More consistent** audio quality under poor network conditions

## Troubleshooting

### Common Issues

#### High Buffer Underruns
- **Symptoms**: Frequent audio dropouts, high underrun count
- **Solutions**: 
  - Increase `JITTER_BUFFER_TARGET_MS`
  - Check network quality
  - Verify sufficient CPU resources

#### Excessive Latency
- **Symptoms**: Delayed audio, poor conversational experience
- **Solutions**:
  - Reduce `JITTER_BUFFER_TARGET_MS`
  - Lower `JITTER_BUFFER_MAX_MS`
  - Check for buffer overruns

#### Buffer Not Adapting
- **Symptoms**: Static buffer size despite network changes
- **Solutions**:
  - Adjust `JITTER_BUFFER_ADAPTATION_THRESHOLD`
  - Verify network conditions vary enough to trigger adaptation
  - Check adaptation metrics

### Debug Logging

Enable debug logging for detailed jitter buffer information:

```python
import logging
logging.getLogger('app.audio.jitter_buffer').setLevel(logging.DEBUG)
```

### Performance Tuning

1. **Monitor metrics** - Use Prometheus/Grafana for real-time monitoring
2. **Test different configurations** - Use the demo script to find optimal settings
3. **Consider network characteristics** - Tune parameters based on typical network conditions
4. **Validate with real calls** - Test with actual SIP calls under representative conditions

## Advanced Features

### Adaptive Buffering Algorithm

The jitter buffer automatically adjusts its size based on:
- Network jitter measurements
- Buffer underrun frequency
- Packet arrival patterns
- Buffer utilization ratios

### Packet Reordering

The buffer handles out-of-order packet delivery by:
- Sorting packets by timestamp
- Detecting and dropping duplicates
- Managing late packet arrival

### Quality of Service

The implementation prioritizes audio quality by:
- Preferring packet drops over extended delays
- Adapting buffer size to minimize both underruns and latency
- Providing detailed metrics for optimization

## Future Enhancements

Potential improvements for the jitter buffer:

1. **Machine Learning Adaptation** - Use ML to predict optimal buffer sizes
2. **Codec-Aware Buffering** - Optimize for specific audio codecs
3. **Network Path Analysis** - Adapt based on network route characteristics
4. **Multi-Stream Support** - Handle multiple audio streams simultaneously

## Support

For issues or questions about the jitter buffer implementation:

1. Check the troubleshooting section above
2. Review test results and metrics
3. Enable debug logging for detailed information
4. Consult the test suite for usage examples

The jitter buffer significantly improves audio quality in VoIP applications by providing smooth, consistent audio playback despite network variations.