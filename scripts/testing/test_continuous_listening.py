#!/usr/bin/env python3
"""
Test continuous listening feature - demonstrates immediate speech detection.
The system starts listening immediately and can detect speech at any time.
"""

import asyncio
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

print("""
╔══════════════════════════════════════════════════════════╗
║          CONTINUOUS LISTENING TEST                       ║
╠══════════════════════════════════════════════════════════╣
║                                                          ║
║  This test demonstrates the improved continuous         ║
║  listening feature with immediate speech detection.     ║
║                                                          ║
║  Key Features:                                          ║
║  • Starts listening immediately (no delay)              ║
║  • Detects speech within 100ms                          ║
║  • Processes audio continuously in background           ║
║  • Users can speak at any time                          ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝

Running test configurations:
""")

print("\n1️⃣  WITH COUNTDOWN (Traditional):")
print("    python scripts/testing/test_pipeline_e2e.py --mic --duration 5")

print("\n2️⃣  WITHOUT COUNTDOWN (Fastest - Recommended):")
print("    python scripts/testing/test_pipeline_e2e.py --mic --duration 5 --no-cues")

print("\n3️⃣  CONVERSATION MODE (Multi-turn):")
print("    python scripts/testing/test_pipeline_e2e.py --conversation --turns 3 --no-cues")

print("\n" + "="*60)
print("Select test to run:")
print("1 - Traditional (with countdown)")
print("2 - Fast mode (no countdown)")
print("3 - Conversation mode")
print("4 - Exit")
print("="*60)

choice = input("\nEnter choice (1-4): ").strip()

if choice == "1":
    os.system("source .venv/bin/activate && python scripts/testing/test_pipeline_e2e.py --mic --duration 5 --persona test_mode")
elif choice == "2":
    os.system("source .venv/bin/activate && python scripts/testing/test_pipeline_e2e.py --mic --duration 5 --persona test_mode --no-cues")
elif choice == "3":
    os.system("source .venv/bin/activate && python scripts/testing/test_pipeline_e2e.py --conversation --turns 3 --persona sarah_compliance --no-cues")
else:
    print("Exiting...")
    sys.exit(0)