"""Simple script to test AI Voice Agent API endpoints."""

import requests
import json
import time
import sys
from typing import Dict, Any


BASE_URL = "http://localhost:8000"


def test_health_endpoints():
    """Test health check endpoints."""
    print("Testing health endpoints...")
    
    # Basic health
    response = requests.get(f"{BASE_URL}/api/v1/health")
    print(f"Health: {response.status_code} - {response.json()}")
    
    # Readiness
    response = requests.get(f"{BASE_URL}/api/v1/health/ready")
    data = response.json()
    print(f"Ready: {response.status_code} - All services ready: {data['ready']}")
    
    if not data['ready']:
        print("Services not ready:")
        for service, status in data['services'].items():
            if not status:
                print(f"  - {service}: NOT READY")
    
    # Liveness
    response = requests.get(f"{BASE_URL}/api/v1/health/live")
    print(f"Live: {response.status_code} - {response.json()}")
    
    print()


def test_metrics_endpoints():
    """Test metrics endpoints."""
    print("Testing metrics endpoints...")
    
    # System metrics
    response = requests.get(f"{BASE_URL}/api/v1/metrics/system")
    if response.status_code == 200:
        data = response.json()
        print(f"System Metrics:")
        print(f"  - CPU: {data['cpu']['percent']}%")
        print(f"  - Memory: {data['memory']['percent']}%")
        if 'gpu' in data:
            for gpu in data['gpu']:
                print(f"  - GPU {gpu['id']}: {gpu['utilization_percent']:.1f}%")
    
    # Service metrics
    response = requests.get(f"{BASE_URL}/api/v1/metrics/services")
    if response.status_code == 200:
        data = response.json()
        print(f"\nService Status:")
        for service, info in data['services'].items():
            if isinstance(info, dict) and 'initialized' in info:
                print(f"  - {service}: {'READY' if info['initialized'] else 'NOT READY'}")
    
    print()


def test_place_call(phone_number: str = None):
    """Test placing a call."""
    print("Testing call placement...")
    
    # Check if we have loaded data
    response = requests.get(f"{BASE_URL}/api/v1/metrics/services")
    if response.status_code == 200:
        data = response.json()
        data_loader = data['services'].get('data_loader', {})
        
        if not data_loader.get('personas'):
            print("ERROR: No personas loaded. Please add personas.yaml to data/")
            return
        
        if not data_loader.get('pretexts'):
            print("ERROR: No pretexts loaded. Please add pretexts.yaml to data/")
            return
    
    # Prepare call request
    call_data = {
        "persona_id": "tech_support",
        "pretext_id": "tech_support_verification"
    }
    
    if phone_number:
        call_data["phone_number"] = phone_number
    else:
        call_data["use_random_target"] = True
        print("Using random phone number from loaded data...")
    
    # Place the call
    response = requests.post(
        f"{BASE_URL}/api/v1/calls/place",
        json=call_data
    )
    
    if response.status_code == 200:
        result = response.json()
        print(f"Call placed successfully!")
        print(f"  - Call ID: {result['call_id']}")
        print(f"  - Phone: {result['phone_number']}")
        print(f"  - Status: {result['status']}")
        return result['call_id']
    else:
        print(f"Failed to place call: {response.status_code}")
        print(f"Error: {response.json()}")
        return None


def monitor_call(call_id: str, duration: int = 30):
    """Monitor a call for specified duration."""
    print(f"\nMonitoring call {call_id} for {duration} seconds...")
    
    start_time = time.time()
    while time.time() - start_time < duration:
        response = requests.get(f"{BASE_URL}/api/v1/calls/{call_id}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"\rCall Status: {data['state']} | "
                  f"Duration: {data['duration']:.1f}s | "
                  f"P95 Latency: {data['p95_latency']:.0f}ms | "
                  f"Barge-ins: {data['barge_in_count']}", end="")
        else:
            print(f"\nCall not found or ended")
            break
        
        time.sleep(1)
    
    print("\n")


def end_call(call_id: str):
    """End a call."""
    print(f"Ending call {call_id}...")
    
    response = requests.delete(f"{BASE_URL}/api/v1/calls/{call_id}")
    
    if response.status_code == 200:
        print("Call ended successfully")
    else:
        print(f"Failed to end call: {response.status_code}")


def get_transcript(call_id: str):
    """Get call transcript."""
    print(f"Getting transcript for call {call_id}...")
    
    response = requests.get(f"{BASE_URL}/api/v1/calls/{call_id}/transcript")
    
    if response.status_code == 200:
        data = response.json()
        print("\nTranscript:")
        for turn in data['conversation']:
            role = turn['role'].upper()
            content = turn['content']
            print(f"{role}: {content}")
    else:
        print("Failed to get transcript")


def main():
    """Main test function."""
    print("AI Voice Agent API Test Script")
    print("=" * 50)
    
    # Test health
    test_health_endpoints()
    
    # Test metrics
    test_metrics_endpoints()
    
    # Check for command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "call":
            # Place a test call
            phone_number = sys.argv[2] if len(sys.argv) > 2 else None
            call_id = test_place_call(phone_number)
            
            if call_id:
                # Monitor for 30 seconds
                monitor_call(call_id, 30)
                
                # Get transcript
                get_transcript(call_id)
                
                # End the call
                end_call(call_id)
    else:
        print("\nUsage:")
        print("  python test_api.py          # Test health and metrics only")
        print("  python test_api.py call     # Place a test call with random number")
        print("  python test_api.py call 1234567890  # Place a test call to specific number")


if __name__ == "__main__":
    main() 