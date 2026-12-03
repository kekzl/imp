#!/usr/bin/env python3
# FLAC (or any libsndfile format) -> PCM16 mono 16 kHz WAV, the form imp-server's input_audio takes.
# Container only (mixed_e2e.sh): soundfile + numpy in /pip/site.
#   flac_to_wav.py <in.flac> <out.wav>
import sys
import wave

sys.path.insert(0, "/pip/site")  # run with python -I

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
x, sr = sf.read(src, dtype="float32", always_2d=True)
if sr != 16000:
    sys.exit(f"{src}: {sr} Hz, imp takes 16000 Hz only (no resampler)")
pcm = np.clip(np.round(x.mean(axis=1) * 32767.0), -32768, 32767).astype("<i2")
with wave.open(dst, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes(pcm.tobytes())
print(f"{dst}: {len(pcm)} samples, {len(pcm) / 16000.0:.2f} s")
