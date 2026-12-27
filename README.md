<img width="2090" height="448" alt="Gemini_Generated_Image(3)" src="https://github.com/user-attachments/assets/a79d652a-87b4-40ca-8f0b-9856b7d478f1" />

# QVoice

Local **Qwen3-TTS** setup with a web UI for Windows (modified by **Qwile Software**).

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20PowerShell-0078D6.svg)](#quick-start)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg)](#quick-start)

---

## Quick Start

Open **PowerShell** and run the steps in order.

### 1. Dependencies (Python, Git, FFmpeg, SoX)

```powershell
winget install -e --id Python.Python.3.12
winget install -e --id Git.Git
winget install Gyan.FFmpeg
winget install --id ChrisBagwell.SoX
```

> Restart PowerShell after installation to refresh `PATH`.

### 2. Clone & Virtual Environment

```powershell
git clone [https://github.com/molokom9/QVoice.git](https://github.com/molokom9/QVoice.git)
cd QVoice

py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install `qwen-tts` & PyTorch (CUDA 12.8)

```powershell
pip install qwen-tts
pip install --force-reinstall torch torchaudio --index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128)
```

### 4. Start the Demo Server

```powershell
python -m qwen_tts.cli.demo Qwen/Qwen3-TTS-12Hz-1.7B-Base --ip 127.0.0.1 --port 8000 --no-flash-attn
```

The first startup takes approximately **3 minutes** (model download and initialization). Once ready, open in your browser:

- **Web UI:** [http://127.0.0.1:8000](http://127.0.0.1:8000)

---

## Alternative Launch (Standalone Environment)

If you prefer keeping `qwen-tts` in a separate directory outside the repo:

```powershell
py -3.12 -m venv "$HOME\qwen-tts"
& "$HOME\qwen-tts\Scripts\Activate.ps1"
qwen-tts-demo Qwen/Qwen3-TTS-12Hz-1.7B-Base --ip 127.0.0.1 --port 8000 --no-flash-attn
```

---

## Troubleshooting

| Issue | Solution |
| :--- | :--- |
| PowerShell blocks `.venv` activation | `Set-ExecutionPolicy -Scope Process Bypass` |
| Low GPU VRAM | Replace `1.7B` with `0.6B` in the launch command |

---

## License & Credits

- Base model: **Qwen3-TTS** ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), The Alibaba Qwen team).
- Modifications & packaging: **Qwile Software** and **user110611**


