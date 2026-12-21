# Strata CLI Voice Chat

Fixed PowerShell chat box for Strata (Qwen4-35B-A3B Compact, http://127.0.0.1:18500/v1), ported from the tested PolyStrata CLI voice chat.

## Voice
- F2 voice on/off, Esc stops speech and exits voice
- Background Silero-VAD + Whisper listener; chat box stays live for typing/pasting while talking
- Continuous auto-send after pause (2 silent chunks), quiet voice understood
- Your words and the answer both printed; Kokoro natural voice speaks the answer

## Requirements
- Strata serving a preset on port 18500
- Whisper.cpp + ggml-small.en.bin + Silero VAD ggml-silero-v6.2.0.bin
- Kokoro in C:/Program Files/Kokoro

Copyright © 2026 Arin Menasakanian. All rights reserved.
