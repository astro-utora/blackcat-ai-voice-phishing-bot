"""Metrics and observability endpoints for single call operation."""

from fastapi import APIRouter, HTTPException
from typing import Dict, Any
from datetime import datetime
import psutil
import torch

from app.core import state
from app.core.metrics import MetricsCollector

router = APIRouter()


@router.get("/metrics/system", response_model=Dict[str, Any])
async def get_system_metrics():
    """Get system metrics including GPU usage."""
    metrics = {
        "timestamp": datetime.utcnow().isoformat(),
        "cpu": {
            "percent": psutil.cpu_percent(interval=1),
            "count": psutil.cpu_count()
        },
        "memory": {
            "total": psutil.virtual_memory().total,
            "available": psutil.virtual_memory().available,
            "percent": psutil.virtual_memory().percent
        },
        "disk": {
            "total": psutil.disk_usage('/').total,
            "free": psutil.disk_usage('/').free,
            "percent": psutil.disk_usage('/').percent
        }
    }
    
    # Add GPU metrics if available
    if torch.cuda.is_available():
        gpu_metrics = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            memory_allocated = torch.cuda.memory_allocated(i)
            memory_reserved = torch.cuda.memory_reserved(i)
            
            gpu_metrics.append({
                "id": i,
                "name": props.name,
                "memory_total": props.total_memory,
                "memory_allocated": memory_allocated,
                "memory_reserved": memory_reserved,
                "utilization_percent": (memory_allocated / props.total_memory) * 100
            })
        
        metrics["gpu"] = gpu_metrics
    
    return metrics


@router.get("/metrics/call", response_model=Dict[str, Any])
async def get_call_metrics():
    """Get current call metrics."""
    call_manager = state.get_call_manager()
    if not call_manager:
        raise HTTPException(
            status_code=503,
            detail="Call manager not initialized"
        )
    
    return call_manager.get_all_metrics()


@router.get("/metrics/services", response_model=Dict[str, Any])
async def get_service_metrics():
    """Get metrics for all services."""
    call_manager = state.get_call_manager()
    data_loader = state.get_data_loader()
    
    service_metrics = {
        "timestamp": datetime.utcnow().isoformat(),
        "services": {}
    }
    
    if call_manager:
        if call_manager.stt_service:
            service_metrics["services"]["stt"] = call_manager.stt_service.get_status()
        
        if call_manager.llm_service:
            service_metrics["services"]["llm"] = call_manager.llm_service.get_status()
        
        if call_manager.tts_service:
            service_metrics["services"]["tts"] = call_manager.tts_service.get_status()
        
        if call_manager.sip_connector:
            service_metrics["services"]["sip"] = call_manager.sip_connector.get_status()
    
    if data_loader:
        service_metrics["services"]["data_loader"] = data_loader.get_all_data()
    
    return service_metrics


@router.get("/metrics/latency", response_model=Dict[str, Any])
async def get_latency_metrics():
    """Get detailed latency metrics for the current call."""
    call_manager = state.get_call_manager()
    if not call_manager:
        raise HTTPException(
            status_code=503,
            detail="Call manager not initialized"
        )
    
    # Get latency metrics from current session
    if call_manager.current_session:
        metrics = call_manager.current_session.metrics
        stt_latencies = metrics.stt_latencies
        llm_latencies = metrics.llm_latencies
        tts_latencies = metrics.tts_latencies
        total_latencies = metrics.total_latencies
    else:
        # No active call
        stt_latencies = []
        llm_latencies = []
        tts_latencies = []
        total_latencies = []
    
    def calculate_percentiles(data):
        if not data:
            return {"p50": 0, "p95": 0, "p99": 0, "mean": 0}
        
        import numpy as np
        return {
            "p50": float(np.percentile(data, 50)),
            "p95": float(np.percentile(data, 95)),
            "p99": float(np.percentile(data, 99)),
            "mean": float(np.mean(data))
        }
    
    result = {
        "timestamp": datetime.utcnow().isoformat(),
        "has_active_call": call_manager.has_active_call(),
        "stt_latency_ms": calculate_percentiles(stt_latencies),
        "llm_latency_ms": calculate_percentiles(llm_latencies),
        "tts_latency_ms": calculate_percentiles(tts_latencies),
        "total_latency_ms": calculate_percentiles(total_latencies),
        "sample_count": len(total_latencies)
    }
    
    if call_manager.current_session:
        result["call_id"] = call_manager.current_session.call_id
        result["call_duration"] = (datetime.utcnow() - call_manager.current_session.created_at).total_seconds()
    
    return result


@router.get("/metrics/prometheus")
async def get_prometheus_metrics():
    """Get metrics in Prometheus format."""
    call_manager = state.get_call_manager()
    
    # Initialize metrics collector if not exists
    if not hasattr(get_prometheus_metrics, "_collector"):
        get_prometheus_metrics._collector = MetricsCollector()
    
    collector = get_prometheus_metrics._collector
    
    # Update metrics
    if call_manager:
        # Update call metrics
        active_calls = 1 if call_manager.has_active_call() else 0
        collector.active_calls.set(active_calls)
        
        # Update latency metrics from current session
        if call_manager.current_session:
            metrics = call_manager.current_session.metrics
            
            # Update latency histograms (last 10 measurements)
            for latency in metrics.stt_latencies[-10:]:
                collector.stt_latency.observe(latency / 1000)  # Convert to seconds
            
            for latency in metrics.llm_latencies[-10:]:
                collector.llm_latency.observe(latency / 1000)
            
            for latency in metrics.tts_latencies[-10:]:
                collector.tts_latency.observe(latency / 1000)
            
            for latency in metrics.total_latencies[-10:]:
                collector.round_trip_latency.observe(latency / 1000)
            
            # Update counters
            collector.barge_in_counter._value.set(metrics.barge_in_count)
    
    # Update GPU metrics
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            memory_allocated = torch.cuda.memory_allocated(i)
            props = torch.cuda.get_device_properties(i)
            utilization = (memory_allocated / props.total_memory) * 100
            collector.gpu_utilization.labels(gpu_id=str(i)).set(utilization)
    
    # Generate Prometheus format
    from prometheus_client import generate_latest
    return generate_latest(collector.registry)


# Backward compatibility endpoints (deprecated but maintained)
@router.get("/metrics/calls", response_model=Dict[str, Any], deprecated=True)
async def get_call_metrics_legacy():
    """Get call-related metrics (backward compatibility)."""
    return await get_call_metrics() 