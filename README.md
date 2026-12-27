<img width="2090" height="448" alt="Gemini_Generated_Image(3)" src="https://github.com/user-attachments/assets/a79d652a-87b4-40ca-8f0b-9856b7d478f1" />

```powershell
(Open PowerShell)

winget install -e --id Python.Python.3.12
winget install -e --id Git.Git
winget install Gyan.FFmpeg
winget install --id ChrisBagwell.SoX

git clone https://github.com/molokom9/QVoice.git
cd QVoice

py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install qwen-tts
pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128

python -m qwen_tts.cli.demo Qwen/Qwen3-TTS-12Hz-1.7B-Base --ip 127.0.0.1 --port 8000 --no-flash-attn

(open on command; startup takes approximately 3 minutes)

py -3.12 -m venv "$HOME\qwen-tts"
& "$HOME\qwen-tts\Scripts\Activate.ps1"
qwen-tts-demo Qwen/Qwen3-TTS-12Hz-1.7B-Base --ip 127.0.0.1 --port 8000 --no-flash-attn
```

Открыть: http://127.0.0.1:8000

Если PowerShell ругается на скрипты: `Set-ExecutionPolicy -Scope Process Bypass`

Мало VRAM — замени `1.7B` на `0.6B`.

Мод Qwen3-TTS (Apache 2.0, The Alibaba Qwen team). Модификации — Qwile Software.

