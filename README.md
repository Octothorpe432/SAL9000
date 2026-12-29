<div align="center">

# S A L &nbsp; 9 0 0 0

**A local, voice-controlled AI assistant with the personality of SAL 9000, HAL's twin from *2010: The Year We Make Contact*.**

Press a key, talk, and SAL answers out loud in a cloned version of her voice, inside a cyan-and-pink terminal interface.

![Python](https://img.shields.io/badge/python-3.12-00B8D4?style=flat-square)
![Platform](https://img.shields.io/badge/platform-Windows-00B8D4?style=flat-square)
![GPU](https://img.shields.io/badge/GPU-AMD%20ROCm-FF5FA8?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-FF5FA8?style=flat-square)

<!-- When you have a screenshot, save it as docs/screenshot.png and remove the comment markers on the next line -->
<img width="2056" height="1407" alt="screenshot" src="docs/screenshot.png" />


[Features](#features) &nbsp;·&nbsp; [Quick start](#quick-start) &nbsp;·&nbsp; [Usage](#usage) &nbsp;·&nbsp; [Configuration](#configuration) &nbsp;·&nbsp; [Troubleshooting](#troubleshooting)

</div>

---

Inspired by [tizerk/hal9000](https://github.com/tizerk/hal9000) (MIT), which does the same for HAL 9000 on NVIDIA hardware. This project targets an **AMD Radeon RX 7900 XTX on Windows** using AMD's ROCm builds of PyTorch.

## Features

- **Terminal interface** built with [Textual](https://textual.textualize.io/). An animated eye reacts to your microphone and to SAL's state, with a conversation log and live timing readouts. The colors are blue-cyan, echoing SAL's blue camera eye (HAL's is red), with pink accents.
- **Interrupt her any time.** Press Space while she is thinking or speaking to stop her and start listening, or press Esc to just hush her.
- **Clear the conversation** by pressing C or by saying "clear the chat" or "start over".
- **Streaming replies.** The answer is spoken chunk by chunk while the rest is still being written and voiced.
- **Zero-shot voice cloning** with [F5-TTS](https://github.com/SWivid/F5-TTS) from a short reference clip. No training needed.
- **Runs on your own machine.** Speech recognition, the language model, and the voice are all local. Models are downloaded once.

## How it works

```
SPACE -> microphone -> faster-whisper (CPU) -> Ollama LLM (streaming) -> F5-TTS (GPU) -> speakers
```

The reply is split into chunks. While one chunk is playing, the next is already being generated on the GPU.

---

## Quick start

**You need:** Windows, an AMD Radeon RX 7000-series GPU (developed on an RX 7900 XTX), [Ollama](https://ollama.com/), and [uv](https://docs.astral.sh/uv/) (which installs the right Python for you). Allow several GB of disk space, because AMD's ROCm packages are a large download.

### 1. Download a language model

```powershell
ollama pull qwen3:8b
```

### 2. Create the environment and install AMD's PyTorch build

```powershell
pip install uv
uv venv --python 3.12 --seed venv_rocm
.\venv_rocm\Scripts\python.exe -m pip install -r requirements-rocm.txt
```

> The six AMD packages in `requirements-rocm.txt` must be installed in a single command, which is why they live in one file.

### 3. Install the rest

```powershell
.\venv_rocm\Scripts\python.exe -m pip install f5-tts soundfile numpy faster-whisper sounddevice ollama textual
```

### 4. Check that PyTorch sees your GPU

```powershell
.\venv_rocm\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

You want a version containing `rocmsdk` and `True`. If it says `+cpu` or `False`, step 3 replaced AMD's build. Delete `venv_rocm` and redo steps 2 and 3.

### 5. Run it

```powershell
.\venv_rocm\Scripts\python.exe sal_tui.py
```

Use a roomy window, ideally Windows Terminal at about 100 x 40 characters or larger. The interface opens immediately and shows loading progress, then SAL greets you.

---

## Usage

| Key | What it does |
| :-- | :-- |
| **Space** | Start listening. Press again to send. |
| **Space** while SAL is thinking or speaking | Interrupt her and start listening. |
| **Esc** | Hush SAL without listening. |
| **C** | Clear the conversation and start fresh. |
| **Q** | Quit. |

You can also say "clear the chat", "start over", or "new conversation". These phrases are caught before the language model, which has no control over the screen or its own memory.

Terminals cannot detect a key being held down, so talking works as press to start and press to send.

## Reference voice

SAL's voice is cloned from a short clip of her speech. No film audio is included. Supply your own reference clip and run make_ref.py.

**Create a reference clip (required before first run).** No audio is included.

1. Save a clean recording that you have the right to use (no music or effects) as `sal_ref.wav`.
2. Run `.\venv_rocm\Scripts\python.exe make_ref.py`. It transcribes the audio and cuts a clip of up to 11 seconds at a sentence boundary, writing `sal_ref_short.wav` and `sal_ref_short.txt`. Check the transcript against the audio and fix any misheard words. For a shorter clip, pass a length, for example `make_ref.py 8`.
3. Optionally, run `test_voice.py` to generate three sample takes, then set `VOICE_SEED` in `sal_core.py` to the one you like.

> **Why a short reference?** F5-TTS only uses about 12 seconds of reference audio, and the transcript must match the audio exactly. A mismatch produces garbled, mis-timed speech.

---

## Configuration

All settings are at the top of `sal_core.py`.

| Setting | Default | Effect |
| :-- | :-- | :-- |
| `LLM_MODEL` | `qwen3:8b` | Ollama model. A smaller one such as `qwen3:4b` replies faster. |
| `WHISPER_MODEL` | `base.en` | Speech recognition. `small.en` is more accurate but slower. |
| `CPU_THREADS` | `8` | Threads for speech recognition. Match your CPU core count. |
| `NFE_STEPS` | `16` | Voice quality vs. speed: 16 fastest, 32 better, 64 best. |
| `VOICE_SEED` | `3` | Picks the voice "take". Seeds sound slightly different. |
| `VOICE_SPEED` | `1.0` | Above 1 is faster; 0.95 gives sentence endings more room. |
| `TAIL_SILENCE` | `0.3` | Seconds of silence after each chunk so endings are not cut off. |
| `FIRST_CHUNK_AT_COMMA` | `True` | Start speaking at the first comma so she begins sooner. |
| `MAX_REPLY_CHARS` | `300` | Caps reply length. Shorter replies finish sooner. |
| `ACKNOWLEDGE` | `False` | Plays an instant quick reply ("One moment.") while the real answer is prepared. Cached in `ack_cache/`. |
| `SAFE_MEMORY_MODE` | `True` | Reported to be needed for stability on AMD's Windows build. Try `False` for extra speed. |
| `FAST_ATTENTION` | `True` | Experimental faster attention on AMD. Set `False` if SAL crashes or sounds broken. |
| `RESET_REPLY` | see file | What SAL says after the conversation is cleared. |

### Making it faster

Roughly in order of impact:

1. **Use a shorter reference clip**, for example `make_ref.py 7`.
2. **Keep `NFE_STEPS` low** (16 is the default).
3. **Use a smaller LLM**, such as `qwen3:4b`.
4. **Keep replies short.** The system prompt already asks for one or two sentences.
5. **Try `SAFE_MEMORY_MODE = False`** and `VOICE_SPEED = 1.1`.
6. **Try `ACKNOWLEDGE = True`** for an instant response while the full answer is prepared.

Built in: streaming replies to the voice chunk by chunk, processing the reference clip once instead of per sentence, starting at the first comma, keeping the Ollama model loaded, capping reply length, and using all configured CPU threads for speech recognition.

---

## Troubleshooting

<details>
<summary><b>No matching distribution found for rocm-sdk-core</b></summary>

Install all six AMD packages in one command with `-r requirements-rocm.txt`.
</details>

<details>
<summary><b>Speech sounds garbled or foreign</b></summary>

The transcript does not match the reference audio. Rerun `make_ref.py` and correct `sal_ref_short.txt`.
</details>

<details>
<summary><b>Sentence endings sound clipped</b></summary>

Raise `TAIL_SILENCE` slightly, rerun `make_ref.py` (it keeps a natural tail after the last word), or try `VOICE_SPEED = 0.95`.
</details>

<details>
<summary><b>Could not load libtorchcodec</b></summary>

Windows lacks the FFmpeg DLLs. The scripts here read audio with `soundfile` instead. Do the same in your own code.
</details>

<details>
<summary><b>OMP: Error #15</b></summary>

Two copies of the OpenMP runtime are loaded. The scripts here set `KMP_DUPLICATE_LIB_OK=TRUE` for you.
</details>

<details>
<summary><b>torch.cuda.is_available() is False</b></summary>

A non-AMD PyTorch replaced AMD's build. Recreate the environment (Quick start steps 2 and 3).
</details>

<details>
<summary><b>Could not get a reply from Ollama</b></summary>

Open the Ollama app and make sure the model is pulled.
</details>

<details>
<summary><b>The terminal fills with characters like 5555 after SAL closes</b></summary>

The program ended without switching off mouse tracking. Close the terminal tab and open a new one, then look in `sal_crash.log` and run `check_engine.py` to find the cause.
</details>

<details>
<summary><b>The interface looks cramped</b></summary>

Use a larger terminal window, at least about 100 x 40.
</details>

---

## Project layout

| File | Purpose |
| :-- | :-- |
| `sal_tui.py` | The terminal interface. Run this. |
| `sal_core.py` | The engine (microphone, speech recognition, LLM, voice) and all settings. |
| `make_ref.py` | Builds the short reference clip and its exact transcript. |
| `test_voice.py` | Generates sample takes for choosing a voice seed. |
| `check_engine.py` | Runs the engine without the interface and prints every step, for diagnosing problems. |
| `requirements-rocm.txt` | AMD's ROCm PyTorch packages for Windows. |
| `sal_ref_short.wav` / `.txt` | The short reference clip and its exact transcript. |

## What I learned

- **Check the data before the tooling.** I spent time on a fine-tuning pipeline before confirming I had enough training audio. SAL speaks for about 46 seconds in the whole film, nowhere near enough to train a TTS model, so I switched to zero-shot voice cloning.
- **The reference clip must match its transcript exactly.** F5-TTS only uses about 12 seconds of reference audio. A transcript of a longer clip produced garbled speech until I trimmed the audio and transcribed exactly what was left.
- **Match the project to your hardware.** Most voice-AI projects assume NVIDIA and CUDA. On AMD under Windows I used AMD's ROCm PyTorch builds and patched a few Windows-specific incompatibilities in my own code (reading audio without TorchCodec and a missing `torch.distributed.ReduceOp`).
- **Don't patch a mismatched codebase one error at a time.** My first training script mixed two different codebases, and every fix exposed another mismatch.
- **Latency is a pipeline problem.** Streaming the reply and generating the next chunk while the current one plays matters more than any single setting.

## Limitations

- Zero-shot cloning from a short clip is an imitation of the voice, not an exact copy.
- Replies take a few seconds to begin, because F5-TTS generates each chunk as a whole rather than streaming audio.
- Developed and tested on one machine (RX 7900 XTX, Windows). Other AMD GPUs and setups may need adjustments.
- Interrupting stops audio at once, but a chunk already being generated on the GPU finishes in the background.

---

## Acknowledgements

- [tizerk/hal9000](https://github.com/tizerk/hal9000) for the project idea and overall design
- [F5-TTS](https://github.com/SWivid/F5-TTS) for zero-shot voice cloning
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for speech-to-text
- [Ollama](https://ollama.com/) for running the LLM locally
- [Textual](https://textual.textualize.io/) for the terminal interface
- [Zero-Shot Voice Cloning on AMD: ROCm 7.1 on Windows, F5-TTS, and the ONNX Fallback](https://joshwaamein.github.io/posts/zero-shot-voice-cloning-amd-gpu-windows/) for the ROCm-on-Windows setup this project builds on
- Parts of the code were written with help from Claude (Anthropic)

## Disclaimer

This is a fan project, not affiliated with or endorsed by the rights holders of *2010: The Year We Make Contact*. The repository includes one short excerpt of audio from the film (about ten seconds) and its transcript, used only as a voice reference for personal and educational purposes. All rights to the film and its performances belong to their respective owners. If you are a rights holder and would like the excerpt removed, please open an issue and it will be taken down promptly. No model weights are distributed. If you use your own reference material, you are responsible for it. The F5-TTS pretrained model carries a non-commercial license.

## License

MIT for the code (see `LICENSE`). The license does not cover the included audio excerpt.
