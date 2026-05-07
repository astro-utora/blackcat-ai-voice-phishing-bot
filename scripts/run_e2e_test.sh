#!/bin/bash

# Simple script to run the end-to-end pipeline test

echo "Running STT -> LLM -> TTS pipeline test..."
echo "Input: data/tests/question/sample_question.m4a"
echo "Output: data/tests/response/sarah_response.wav"
echo "Persona: Sarah (Compliance Representative)"
echo ""

cd /Users/scampit/Projects/torchstack/voice-phishing-bot-Defcon33
python3 scripts/testing/test_pipeline_e2e.py