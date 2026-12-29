"""
Makes a short F5-TTS reference clip plus its exact transcript.
Does not use PyAV: audio is loaded with soundfile.

Input : sal_ref.wav            (your long reference)
Output: sal_ref_short.wav      (cut at a sentence end, about 11 s max)
        sal_ref_short.txt      (exact words spoken in that cut)
"""
import soundfile as sf
import torch
import torchaudio
from faster_whisper import WhisperModel

SRC = "sal_ref.wav"
MAX_SECONDS = 11.0
MIN_SENTENCE_END = 5.0  # don't cut earlier than this at a sentence end

data, sr = sf.read(SRC, dtype="float32", always_2d=True)

# Whisper wants 16 kHz mono; convert it ourselves
mono = torch.from_numpy(data.mean(axis=1))
audio16 = torchaudio.functional.resample(mono, sr, 16000).numpy()

model = WhisperModel("small.en", device="cpu", compute_type="int8")
segments, _ = model.transcribe(audio16, language="en", word_timestamps=True)
words = [w for s in segments for w in s.words]

kept = [w for w in words if w.end <= MAX_SECONDS]
if not kept:
    raise SystemExit("No speech found in the first 11 seconds.")

# Prefer to end on a sentence boundary so the cut sounds natural
for i in range(len(kept) - 1, -1, -1):
    ends_sentence = kept[i].word.strip().endswith((".", "?", "!"))
    if ends_sentence and kept[i].end >= MIN_SENTENCE_END:
        kept = kept[: i + 1]
        break

end_time = kept[-1].end + 0.15
text = "".join(w.word for w in kept).strip()

sf.write("sal_ref_short.wav", data[: int(end_time * sr)], sr)
with open("sal_ref_short.txt", "w", encoding="utf-8") as f:
    f.write(text)

print(f"Saved sal_ref_short.wav ({end_time:.1f} seconds)")
print("Transcript:", text)
if end_time < 4:
    print("Warning: very short clip. Results may be weak.")
