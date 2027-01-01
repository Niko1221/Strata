# Strata CLI Voice Chat

Fixed PowerShell chat box for Strata (Qwen4-35B-A3B Compact, http://127.0.0.1:18500/v1), ported from the tested PolyStrata CLI voice chat.

## Voice
- F2 voice on/off, Esc stops speech and exits voice
- Background Silero-VAD + Whisper listener; chat box stays live for typing/pasting while talking
- Continuous auto-send after pause (2 silent chunks), quiet voice understood
- Your words and the answer both printed; Kokoro natural voice speaks the answer
- Kokoro GGUF backend by default (llama-voice Vulkan, male am_adam / female af_heart, ~0.6s/sample, no Python); `/voice-onnx` switches to the ONNX fallback, `/voice-gguf` switches back

## Requirements
- Strata serving a preset on port 18500
- Whisper.cpp + ggml-small.en.bin + Silero VAD ggml-silero-v6.2.0.bin
- Kokoro GGUF in C:/Program Files/KokoroGGUF (llama-voice-cli.exe + kokoro-82m-q8_0.gguf); ONNX Kokoro in C:/Program Files/Kokoro as fallback

Copyright © 2026 Arin Menasakanian. All rights reserved.
