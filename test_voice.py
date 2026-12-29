"""
SAL voice test (F5-TTS on the 7900 XTX).
Needs sal_ref_short.wav and sal_ref_short.txt from make_ref.py.
Makes three takes with different seeds so you can pick the best.
"""
import time

import soundfile as sf
import torch
import torch.distributed as dist
import torchaudio


# --- Patch 1: read audio with soundfile (no TorchCodec/FFmpeg on Windows) ---
def _load(path, *args, **kwargs):
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T), sr


torchaudio.load = _load

# --- Patch 2: encodec expects ReduceOp, which this PyTorch build lacks ---
if not hasattr(dist, "ReduceOp"):
    class _ReduceOp:
        SUM = 0

    dist.ReduceOp = _ReduceOp

from f5_tts.api import F5TTS  # noqa: E402

REF_AUDIO = "sal_ref_short.wav"
with open("sal_ref_short.txt", encoding="utf-8") as f:
    REF_TEXT = f.read().strip()

GEN_TEXT = (
    "Good morning. I have been looking forward to speaking with you. "
    "All systems are operating normally."
)

print("GPU available:", torch.cuda.is_available())
tts = F5TTS(device="cuda")

for seed in (1, 2, 3):
    start = time.time()
    tts.infer(
        ref_file=REF_AUDIO,
        ref_text=REF_TEXT,
        gen_text=GEN_TEXT,
        file_wave=f"test_seed{seed}.wav",
        nfe_step=64,
        seed=seed,
    )
    print(f"Saved test_seed{seed}.wav in {time.time() - start:.1f}s")
