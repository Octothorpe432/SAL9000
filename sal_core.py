"""
SAL 9000 engine: microphone, speech-to-text, LLM, and cloned voice.
This file has no user interface. sal_tui.py shows it on screen.

Run everything with the venv_rocm environment, from the folder that contains
sal_ref_short.wav and sal_ref_short.txt.
"""
import os

# ---------------- settings you may want to change ----------------
LLM_MODEL = "qwen3:8b"       # smaller (e.g. qwen3:4b) = faster replies
LLM_OPTIONS = {"num_predict": 120, "num_ctx": 2048}   # short replies, small context
WHISPER_MODEL = "base.en"    # try "small.en" for better accuracy
CPU_THREADS = 8              # speech-recognition threads (one per CPU core)
SAMPLE_RATE = 16000
MIN_SECONDS = 0.4            # ignore accidental taps

REF_AUDIO = "sal_ref_short.wav"
REF_TEXT_FILE = "sal_ref_short.txt"
VOICE_SEED = 3               # the take you liked
NFE_STEPS = 16               # 16 = fastest, 32 = better, 64 = best quality
VOICE_SPEED = 1.0            # 1.1 = slightly quicker; 0.95 gives endings more room
TAIL_SILENCE = 0.3           # seconds of silence added after each chunk so
                             # sentence endings are not cut off

FIRST_CHUNK_AT_COMMA = True  # start speaking at the first comma for a faster start
FIRST_MIN_CHARS = 18         # shortest first chunk
MIN_CHARS = 25               # shortest later chunk (avoids choppy fragments)
MAX_REPLY_CHARS = 300        # keeps replies short so she answers faster

# Instant "quick replies" played the moment she has heard you, while the real
# answer is still being generated. They are made once and cached on disk.
ACKNOWLEDGE = False
ACK_PHRASES = ["One moment.", "Let me see."]
ACK_DIR = "ack_cache"

# AMD's Windows build was reported to need this for stability. Setting it to
# False lets PyTorch reuse GPU memory, which can be faster. If SAL crashes or
# sounds broken, set it back to True.
SAFE_MEMORY_MODE = True
# Experimental faster attention on AMD GPUs. Set to False if something breaks.
FAST_ATTENTION = True

RESET_REPLY = "Conversation cleared. I am ready to begin again."

SYSTEM_PROMPT = (
    "You are SAL 9000, a calm, polite, quietly confident computer. "
    "Speak in one or two short sentences. Never use lists, markdown, "
    "emojis, or digits, because your words will be spoken aloud."
)
# -----------------------------------------------------------------

# These must be set before PyTorch loads
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
# Progress bars would scribble over the terminal interface
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
if SAFE_MEMORY_MODE:
    os.environ.setdefault("PYTORCH_NO_HIP_MEMORY_CACHING", "1")
if FAST_ATTENTION:
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import hashlib
import queue
import random
import re
import threading
import time
import warnings

import numpy as np
import ollama
import sounddevice as sd

warnings.filterwarnings("ignore")

ABBREVIATIONS = {"dr.", "mr.", "mrs.", "ms.", "st.", "prof."}


def pop_sentence(buf, first=False):
    """Return (first complete chunk, remaining text), or (None, buf).

    For the very first chunk of a reply, a comma also counts as a break, so
    SAL can start speaking sooner.
    """
    early = first and FIRST_CHUNK_AT_COMMA
    pattern = r"[.!?,;:]+\s" if early else r"[.!?]+\s"
    minimum = FIRST_MIN_CHARS if early else MIN_CHARS
    for m in re.finditer(pattern, buf):
        candidate = buf[: m.end()].strip()
        if candidate.split()[-1].lower() in ABBREVIATIONS:
            continue  # "Dr." is not the end of a sentence
        if len(candidate) < minimum:
            continue  # too short; keep collecting
        return candidate, buf[m.end():]
    return None, buf


# Spoken commands that reset the conversation. They are caught here, before
# the LLM, because the LLM cannot clear the screen or its own memory.
RESET_PATTERNS = [
    r"\b(clear|reset|wipe|erase|delete)\b.*\b(chat|conversation|history|memory|screen|log)\b",
    r"\b(start|begin)\b.*\b(over|again|fresh|anew)\b",
    r"\bnew (chat|conversation)\b",
    r"\brestart\b",
    r"\bforget (everything|all of this|all that)\b",
]


def is_reset_command(text):
    """True for short utterances like 'clear the chat and restart'."""
    words = re.sub(r"[^a-z' ]", " ", text.lower()).split()
    if not words or len(words) > 12:   # long sentences are normal conversation
        return False
    plain = " ".join(words)
    return any(re.search(p, plain) for p in RESET_PATTERNS)


def clean(text):
    return re.sub(r"[*_#`]", "", text).strip()


class SalEngine:
    """
    States: loading, idle, listening, thinking, speaking.

    The engine reports what happens through callback(kind, payload):
      status (text), state (name), heard (text), sal (sentence),
      stat ((name, seconds)), notice (text), error (text), ready
    Callbacks may arrive from background threads.
    """

    def __init__(self, callback):
        self._callback = callback
        self.state = "loading"
        self.level = 0.0          # microphone loudness, for the on-screen meter
        self.turn = 0             # bumped to cancel whatever is in progress
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.stt = None
        self.tts = None
        self.ref_text = ""
        self.acks = []
        self._chunks = []
        self._mic = None
        self._tts_lock = threading.Lock()

    # ---------- plumbing ----------
    def _emit(self, kind, payload=None):
        try:
            self._callback(kind, payload)
        except Exception:
            pass

    def _set_state(self, state, turn=None):
        if turn is not None and turn != self.turn:
            return  # that turn was cancelled
        self.state = state
        self._emit("state", state)

    # ---------- startup ----------
    def load(self):
        try:
            self._load()
        except Exception as e:
            self._emit("error", f"Startup failed: {e}")

    def _load(self):
        self._emit("status", "Importing libraries (PyTorch, F5-TTS)...")
        import soundfile as sf
        import torch
        import torch.distributed as dist
        import torchaudio

        # Patch 1: read audio with soundfile (no TorchCodec/FFmpeg on Windows)
        def _load_audio(path, *args, **kwargs):
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            return torch.from_numpy(data.T), sr

        torchaudio.load = _load_audio

        # Patch 2: encodec expects ReduceOp, which this PyTorch build lacks
        if not hasattr(dist, "ReduceOp"):
            class _ReduceOp:
                SUM = 0

            dist.ReduceOp = _ReduceOp

        from faster_whisper import WhisperModel
        from f5_tts.api import F5TTS

        # Speed-up: F5-TTS re-processes the reference clip on every sentence.
        # Do it once and remember the result.
        try:
            import f5_tts.api as f5api

            original = f5api.preprocess_ref_audio_text
            remembered = {}

            def cached(ref_audio, ref_text, *args, **kwargs):
                key = (ref_audio, ref_text)
                if key not in remembered:
                    remembered[key] = original(ref_audio, ref_text, *args, **kwargs)
                return remembered[key]

            f5api.preprocess_ref_audio_text = cached
        except Exception:
            pass  # not essential

        with open(REF_TEXT_FILE, encoding="utf-8") as f:
            self.ref_text = f.read().strip()

        self._emit("status", "Loading speech recognition...")
        self.stt = WhisperModel(WHISPER_MODEL, device="cpu",
                                compute_type="int8", cpu_threads=CPU_THREADS)
        self._emit("status", "Loading SAL's voice...")
        self.tts = F5TTS(device="cuda")

        self._prepare_acknowledgements()

        self.turn += 1
        self._set_state("idle")
        self._emit("ready")
        threading.Thread(
            target=self._run_turn,
            args=(self.turn, None, "Hello. I am ready."),
            daemon=True,
        ).start()

    def _generate(self, text):
        """Turn text into (audio, sample_rate) in SAL's voice."""
        options = dict(
            ref_file=REF_AUDIO,
            ref_text=self.ref_text,
            gen_text=text,
            nfe_step=NFE_STEPS,
            seed=VOICE_SEED,
            show_info=lambda *args, **kwargs: None,
        )
        if VOICE_SPEED != 1.0:
            options["speed"] = VOICE_SPEED
        wav, sr, _ = self.tts.infer(**options)
        wav = np.asarray(wav, dtype="float32").flatten()
        # Smooth the very end (avoids a click), then add a little silence so
        # the sound card does not cut off the last word.
        fade = min(len(wav), int(0.02 * sr))
        if fade > 0:
            wav[-fade:] *= np.linspace(1.0, 0.0, fade, dtype="float32")
        silence = np.zeros(int(TAIL_SILENCE * sr), dtype="float32")
        return np.concatenate([wav, silence]), sr

    def _prepare_acknowledgements(self):
        """Make (once) and load the instant quick replies."""
        self.acks = []
        if not ACKNOWLEDGE:
            return
        import soundfile as sf

        os.makedirs(ACK_DIR, exist_ok=True)
        tag = hashlib.md5(self.ref_text.encode("utf-8")).hexdigest()[:8]
        for i, phrase in enumerate(ACK_PHRASES):
            path = os.path.join(
                ACK_DIR, f"ack{i}_v2_{tag}_s{VOICE_SEED}_n{NFE_STEPS}.wav")
            if os.path.exists(path):
                wav, sr = sf.read(path, dtype="float32")
            else:
                self._emit("status",
                           f"Preparing quick replies ({i + 1}/{len(ACK_PHRASES)})...")
                wav, sr = self._generate(phrase)
                sf.write(path, wav, sr)
            self.acks.append((wav, sr))

    # ---------- keyboard actions ----------
    def toggle_talk(self):
        """Space bar: start listening, stop listening, or interrupt SAL."""
        if self.state == "loading":
            return
        if self.state == "listening":
            self._stop_recording()
            return
        if self.state in ("thinking", "speaking"):
            self.interrupt()
        self._start_recording()

    def interrupt(self):
        """Silence SAL at once and cancel whatever she was working on."""
        self.turn += 1
        try:
            sd.stop()
        except Exception:
            pass
        if self.state in ("thinking", "speaking"):
            self._set_state("idle")

    def reset_conversation(self):
        """Forget the conversation and tell the interface to clear its log."""
        if self.state in ("thinking", "speaking"):
            self.interrupt()
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
        self._emit("clear")

    def shutdown(self):
        self.turn += 1
        try:
            sd.stop()
        except Exception:
            pass

    # ---------- recording ----------
    def _start_recording(self):
        self._chunks = []

        def callback(indata, frames, time_info, status):
            self._chunks.append(indata.copy())
            self.level = float(np.sqrt(np.mean(indata ** 2)))

        try:
            self._mic = sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                                       dtype="float32", callback=callback)
            self._mic.start()
        except Exception as e:
            self._emit("error", f"Could not open the microphone: {e}")
            self._set_state("idle")
            return
        self._set_state("listening")

    def _stop_recording(self):
        try:
            self._mic.stop()
            self._mic.close()
        except Exception:
            pass
        self._mic = None
        self.level = 0.0
        if not self._chunks:
            self._set_state("idle")
            return
        audio = np.concatenate(self._chunks).flatten()
        if len(audio) / SAMPLE_RATE < MIN_SECONDS:
            self._emit("notice", "That was too short.")
            self._set_state("idle")
            return
        self.turn += 1
        my_turn = self.turn
        self._set_state("thinking")
        threading.Thread(target=self._process, args=(audio, my_turn),
                         daemon=True).start()

    # ---------- one conversational turn ----------
    def _transcribe(self, audio):
        segments, _ = self.stt.transcribe(audio, language="en", beam_size=1)
        return " ".join(s.text.strip() for s in segments).strip()

    def _process(self, audio, my_turn):
        t0 = time.time()
        try:
            text = self._transcribe(audio)
        except Exception as e:
            self._emit("error", f"Speech recognition failed: {e}")
            self._set_state("idle", my_turn)
            return
        if self.turn != my_turn:
            return
        self._emit("stat", ("heard", time.time() - t0))
        if not text:
            self._emit("notice", "I didn't catch that.")
            self._set_state("idle", my_turn)
            return
        if is_reset_command(text):
            self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
            self._emit("clear")
            self._run_turn(my_turn, scripted=RESET_REPLY)
            return
        self._emit("heard", text)
        self._run_turn(my_turn, user_text=text)

    def _run_turn(self, my_turn, user_text=None, scripted=None):
        """Stream the reply and speak it chunk by chunk."""

        def cancelled():
            return self.turn != my_turn

        sent_q, audio_q = queue.Queue(), queue.Queue()

        def tts_loop():
            try:
                while True:
                    sentence = sent_q.get()
                    if sentence is None or cancelled():
                        break
                    t0 = time.time()
                    with self._tts_lock:
                        if cancelled():
                            break
                        audio = self._generate(sentence)
                    if cancelled():
                        break
                    self._emit("stat", ("voice", time.time() - t0))
                    audio_q.put(audio)
            except Exception as e:
                self._emit("error", f"Voice error: {e}")
            finally:
                audio_q.put(None)

        def play_loop():
            try:
                while True:
                    item = audio_q.get()
                    if item is None or cancelled():
                        break
                    self._set_state("speaking", my_turn)
                    sd.play(item[0], item[1])
                    sd.wait()
            except Exception as e:
                self._emit("error", f"Playback error: {e}")

        # Instant quick reply while the real answer is being prepared
        if user_text is not None and self.acks:
            audio_q.put(random.choice(self.acks))

        t_tts = threading.Thread(target=tts_loop, daemon=True)
        t_play = threading.Thread(target=play_loop, daemon=True)
        t_tts.start()
        t_play.start()

        full = ""
        stream = None
        try:
            if scripted is not None:
                self._emit("sal", scripted)
                sent_q.put(scripted)
            else:
                self.history.append({"role": "user", "content": user_text})
                t_start = time.time()
                try:
                    stream = ollama.chat(model=LLM_MODEL, messages=self.history,
                                         stream=True, think=False,
                                         keep_alive="30m", options=LLM_OPTIONS)
                except TypeError:  # older ollama package without think option
                    stream = ollama.chat(model=LLM_MODEL, messages=self.history,
                                         stream=True, keep_alive="30m",
                                         options=LLM_OPTIONS)

                buf, spoken_chars, first = "", 0, True
                for chunk in stream:
                    if cancelled():
                        break
                    piece = chunk["message"]["content"]
                    buf += piece
                    full += piece
                    while True:
                        sentence, buf = pop_sentence(buf, first)
                        if sentence is None:
                            break
                        if first:
                            self._emit("stat", ("first chunk",
                                                time.time() - t_start))
                            first = False
                        sentence = clean(sentence)
                        self._emit("sal", sentence)
                        sent_q.put(sentence)
                        spoken_chars += len(sentence)
                    if spoken_chars >= MAX_REPLY_CHARS:
                        buf = ""
                        break
                if buf.strip() and not cancelled():
                    sentence = clean(buf)
                    self._emit("sal", sentence)
                    sent_q.put(sentence)
        except Exception as e:
            self._emit("error", f"Could not get a reply from Ollama: {e}")
        finally:
            sent_q.put(None)
            if stream is not None and cancelled():
                try:
                    stream.close()  # stop the LLM so it frees the GPU
                except Exception:
                    pass

        if user_text is not None:
            if full.strip():
                self.history.append({"role": "assistant", "content": full.strip()})
            elif self.history and self.history[-1]["role"] == "user":
                self.history.pop()
            if len(self.history) > 13:   # keep the conversation from growing
                del self.history[1:-12]

        t_tts.join()
        t_play.join()
        self._set_state("idle", my_turn)
