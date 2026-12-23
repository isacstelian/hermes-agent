"""Speech defaults used by the configuration assembly."""

TTS_DEFAULTS = {
    "fallback_provider": "",
    # "edge" (free) | "elevenlabs" (premium) | "openai" | "xai" | "minimax" | "mistral" |
    # "gemini" | "deepinfra" | "neutts" (local) | "kittentts" (local) | "piper" (local)
    "provider": "edge",
    # Seconds a local engine (Piper, KittenTTS) stays loaded after the last speech toggle
    # turns off, so a quick re-activation (wake word, voice-chat restart) skips the reload.
    # 0 unloads immediately.
    "keep_warm_seconds": 60,
    "streaming": {
        # Shortest first sentence (chars) spoken on its own by streaming TTS; shorter openers
        # ride with the next sentence. 20 suits English; CJK voice setups use ~6.
        "min_len": 20,
    },
    "edge": {
        # Popular: AriaNeural, JennyNeural, AndrewNeural, BrianNeural, SoniaNeural
        "voice": "en-US-AriaNeural",
    },
    "elevenlabs": {
        "voice_id": "pNInz6obpgDQGcFmaJgB",  # Adam
        "model_id": "eleven_multilingual_v2",
    },
    "listen_button": {
        "enabled": False,
        "label": "🔊 Ascultă",
        "disable_auto_tts": True,
        "fallback_provider": "edge",
    },
    "openai": {
        "model": "gpt-4o-mini-tts",
        # gpt-4o-mini-tts voices: alloy, ash, ballad, cedar, coral, echo, fable, marin, nova,
        # onyx, sage, shimmer, verse
        "voice": "alloy",
        # Forwarded verbatim in the request body for OpenAI-compatible servers whose cloned
        # voices demand it (400 consent_required otherwise); "" sends nothing.
        "consent_attestation": "",
        # Raw PCM rate for streaming playback. OpenAI emits 24 kHz; a compatible endpoint that
        # reports its rate (X-Audio-Sample-Rate header) overrides this automatically.
        "pcm_sample_rate": 24000,
    },
    "gemini": {
        "model": "gemini-2.5-flash-preview-tts",
        "voice": "Kore",
        # Gemini 3.1: aux-model rewrite inserts [audio tags] into the TTS script only.
        "audio_tags": False,
        # Optional local text file with performance direction; may include a `{transcript}`
        # placeholder, else the live transcript is appended.
        "persona_prompt_file": "",
    },
    "xai": {
        "voice_id": "eve",  # or a custom voice ID (docs.x.ai custom voices)
        "language": "en",  # BCP-47 code ("en", "pt-BR") or "auto"
        "speed": 1.0,  # 0.7–1.5
        "auto_speech_tags": False,  # insert expressive audio tags via LLM rewrite
        "optimize_streaming_latency": 0,  # 0–2, trades quality for lower latency
        "sample_rate": 24000,  # 22050 / 24000 / 44100 / 48000
        "bit_rate": 128000,  # MP3 bitrate; only applies when codec=mp3
    },
    "mistral": {
        "model": "voxtral-mini-tts-2603",
        "voice_id": "c69964a6-ab8b-4f8a-9465-ec0925096ec8",  # Paul - Neutral
    },
    "minimax": {"model": "speech-02-hd", "voice_id": "English_expressive_narrator"},
    "kittentts": {
        "model": "KittenML/kitten-tts-nano-0.8-int8",  # nano 25MB; micro 41MB; mini 80MB
        "voice": "Jasper",
    },
    "neutts": {
        "ref_audio": "",  # path to reference voice audio (empty = bundled default)
        "ref_text": "",   # path to reference voice transcript (empty = bundled default)
        "model": "neuphonic/neutts-air-q4-gguf",  # HuggingFace model repo
        "device": "cpu",  # cpu, cuda, or mps
    },
    "piper": {
        # Voice name (downloaded on first use) or absolute path to a .onnx file; list:
        # github.com/OHF-Voice/piper1-gpl/blob/main/docs/VOICES.md. Optional keys: voices_dir
        # (~/.hermes/cache/piper-voices/), use_cuda, length_scale (2.0 = twice as slow),
        # noise_scale, noise_w_scale, volume, normalize_audio.
        "voice": "en_US-lessac-medium",
    },
    "deepinfra": {
        "model": "",  # empty = first tts-tagged model from the live catalog
        "voice": "default",
        # optional "base_url" key overrides DEEPINFRA_BASE_URL for TTS only
    },
}


STT_DEFAULTS = {
    "fallback_provider": "",
    "enabled": True,
    # Echo the raw transcript of gateway voice messages back as a 🎙️ message.
    "echo_transcripts": True,
    # No seeded "provider" (a stored value is an explicit pick; unset = autodetect): local | groq |
    # openai | mistral | elevenlabs | deepinfra | xai. Global language hint unless a per-provider one
    # overrides it; "en" because Whisper auto-detect misreads short clips; "" = auto; "es", ...
    "language": "en",
    "streaming": False,  # live partial text while speaking (openai/xai/elevenlabs); failure = file path
    # Pre-upload ffmpeg silence trim (local whisper uses VAD); failure = raw upload.
    "cloud_trim_silence": True,
    "cloud_trim_threshold_db": -40,  # quieter than this counts as silence
    "cloud_trim_keep_ms": 300,  # how much of each pause survives (natural pacing)
    "local": {
        "model": "base",  # tiny, base, small, medium, large-v3, turbo
        "language": "",  # blank = inherit stt.language; set "en", "es", ... to force
        "initial_prompt": "",
        # Anti-hallucination (faster-whisper decodes junk from silence). vad: Silero filter
        # (false = raw audio, for music/ambient). A segment is dropped only if no_speech_prob
        # ABOVE no_speech_prob_threshold AND avg_logprob BELOW logprob_threshold.
        "vad": True,
        "vad_min_silence_ms": 500,  # min silence (ms) that splits speech chunks
        "no_speech_prob_threshold": 0.6,
        "logprob_threshold": -1.0,
        "unload_after_idle_seconds": 0,  # 0 = never; e.g. 300 frees the model after 5min
    },
    "groq": {
        "model": "whisper-large-v3-turbo",  # whisper-large-v3-turbo, whisper-large-v3
        "language": "",  # blank = inherit stt.language; set "en", "es", ... to force
    },
    "openai": {
        # whisper-1, gpt-4o-mini-transcribe, gpt-4o-transcribe, gpt-transcribe
        "model": "whisper-1",
        "streaming_model": "gpt-live-transcribe",  # stt.streaming; the one model with mid-utterance deltas
        "language": "",  # blank = inherit stt.language; set "en", "es", ... to force
        "timeout": 60,  # seconds; allow self-hosted backends time to cold-start
        "max_retries": 1,  # OpenAI SDK transport retries
    },
    "mistral": {
        "model": "voxtral-mini-latest",  # voxtral-mini-latest, voxtral-mini-2602
        "language": "",  # blank = inherit stt.language; set "en", "es", ... to force
    },
    "xai": {
        "model": "",  # "" = STT_XAI_MODEL or grok-voice-transcribe-2.0; or grok-voice-transcribe-1.0
        "language": "",  # blank = inherit stt.language; set "en", "es", ... to force
    },
    "elevenlabs": {
        "model_id": "scribe_v2",  # scribe_v2, scribe_v1
        "language_code": "",  # blank = inherit stt.language; set "eng", "spa", ... to force
        "tag_audio_events": False,
        "diarize": False,
    },
    "deepinfra": {
        "model": "",  # empty = first stt-tagged model from the live catalog
        # optional "base_url" key overrides DEEPINFRA_BASE_URL for STT only
    },
}
