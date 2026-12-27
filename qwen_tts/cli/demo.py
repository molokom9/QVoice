# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Interface modified by Qwile Software.
"""
A gradio demo for Qwen3 TTS models.
"""

import argparse
import os
import tempfile
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
import torch

from .. import Qwen3TTSModel, VoiceClonePromptItem


def _title_case_display(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("_", " ")
    return " ".join([w[:1].upper() + w[1:] if w else "" for w in s.split()])


def _build_choices_and_map(items: Optional[List[str]]) -> Tuple[List[str], Dict[str, str]]:
    if not items:
        return [], {}
    display = [_title_case_display(x) for x in items]
    mapping = {d: r for d, r in zip(display, items)}
    return display, mapping


def _dtype_from_str(s: str) -> torch.dtype:
    s = (s or "").strip().lower()
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp16", "float16", "half"):
        return torch.float16
    if s in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {s}. Use bfloat16/float16/float32.")


def _maybe(v):
    return v if v is not None else gr.update()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen-tts-demo",
        description=(
            "Launch a Gradio demo for Qwen3 TTS models (CustomVoice / VoiceDesign / Base).\n\n"
            "Examples:\n"
            "  qwen-tts-demo Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice\n"
            "  qwen-tts-demo Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign --port 8000 --ip 127.0.0.01\n"
            "  qwen-tts-demo Qwen/Qwen3-TTS-12Hz-1.7B-Base --device cuda:0\n"
            "  qwen-tts-demo Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --dtype bfloat16 --no-flash-attn\n"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
        add_help=True,
    )

    # Positional checkpoint (also supports -c/--checkpoint)
    parser.add_argument(
        "checkpoint_pos",
        nargs="?",
        default=None,
        help="Model checkpoint path or HuggingFace repo id (positional).",
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        default=None,
        help="Model checkpoint path or HuggingFace repo id (optional if positional is provided).",
    )

    # Model loading / from_pretrained args
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Device for device_map, e.g. cpu, cuda, cuda:0 (default: cuda:0).",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
        help="Torch dtype for loading the model (default: bfloat16).",
    )
    parser.add_argument(
        "--flash-attn/--no-flash-attn",
        dest="flash_attn",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Enable FlashAttention-2 (default: enabled).",
    )

    # Gradio server args
    parser.add_argument(
        "--ip",
        default="0.0.0.0",
        help="Server bind IP for Gradio (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Server port for Gradio (default: 8000).",
    )
    parser.add_argument(
        "--share/--no-share",
        dest="share",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Whether to create a public Gradio link (default: disabled).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="Gradio queue concurrency (default: 16).",
    )

    # HTTPS args
    parser.add_argument(
        "--ssl-certfile",
        default=None,
        help="Path to SSL certificate file for HTTPS (optional).",
    )
    parser.add_argument(
        "--ssl-keyfile",
        default=None,
        help="Path to SSL key file for HTTPS (optional).",
    )
    parser.add_argument(
        "--ssl-verify/--no-ssl-verify",
        dest="ssl_verify",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Whether to verify SSL certificate (default: enabled).",
    )

    # Optional generation args
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Max new tokens for generation (optional).")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature (optional).")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling (optional).")
    parser.add_argument("--top-p", type=float, default=None, help="Top-p sampling (optional).")
    parser.add_argument("--repetition-penalty", type=float, default=None, help="Repetition penalty (optional).")
    parser.add_argument("--subtalker-top-k", type=int, default=None, help="Subtalker top-k (optional, only for tokenizer v2).")
    parser.add_argument("--subtalker-top-p", type=float, default=None, help="Subtalker top-p (optional, only for tokenizer v2).")
    parser.add_argument(
        "--subtalker-temperature", type=float, default=None, help="Subtalker temperature (optional, only for tokenizer v2)."
    )

    return parser


def _resolve_checkpoint(args: argparse.Namespace) -> str:
    ckpt = args.checkpoint or args.checkpoint_pos
    if not ckpt:
        raise SystemExit(0)  # main() prints help
    return ckpt


def _collect_gen_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    mapping = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty,
        "subtalker_top_k": args.subtalker_top_k,
        "subtalker_top_p": args.subtalker_top_p,
        "subtalker_temperature": args.subtalker_temperature,
    }
    return {k: v for k, v in mapping.items() if v is not None}


def _normalize_audio(wav, eps=1e-12, clip=True):
    x = np.asarray(wav)

    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)

        if info.min < 0:
            y = x.astype(np.float32) / max(abs(info.min), info.max)
        else:
            mid = (info.max + 1) / 2.0
            y = (x.astype(np.float32) - mid) / mid

    elif np.issubdtype(x.dtype, np.floating):
        y = x.astype(np.float32)
        m = np.max(np.abs(y)) if y.size else 0.0

        if m <= 1.0 + 1e-6:
            pass
        else:
            y = y / (m + eps)
    else:
        raise TypeError(f"Unsupported dtype: {x.dtype}")

    if clip:
        y = np.clip(y, -1.0, 1.0)

    if y.ndim > 1:
        y = np.mean(y, axis=-1).astype(np.float32)

    return y


def _audio_to_tuple(audio: Any) -> Optional[Tuple[np.ndarray, int]]:
    if audio is None:
        return None

    if isinstance(audio, tuple) and len(audio) == 2 and isinstance(audio[0], int):
        sr, wav = audio
        wav = _normalize_audio(wav)
        return wav, int(sr)

    if isinstance(audio, dict) and "sampling_rate" in audio and "data" in audio:
        sr = int(audio["sampling_rate"])
        wav = _normalize_audio(audio["data"])
        return wav, sr

    return None


def _wav_to_gradio_audio(wav: np.ndarray, sr: int) -> Tuple[int, np.ndarray]:
    wav = np.asarray(wav, dtype=np.float32)
    return sr, wav


def _detect_model_kind(ckpt: str, tts: Qwen3TTSModel) -> str:
    mt = getattr(tts.model, "tts_model_type", None)
    if mt in ("custom_voice", "voice_design", "base"):
        return mt
    else:
        raise ValueError(f"Unknown Qwen-TTS model type: {mt}")


TG = "https://t.me/Qwile_Games"
LANGS = ["ru", "en", "uk"]

# key: (русский, english, українська)
T = {
    "subtitle": ("Копирование и синтез голоса", "Voice cloning and speech synthesis", "Копіювання та синтез голосу"),
    "tab_clone": ("Клонировать голос", "Clone a voice", "Клонувати голос"),
    "tab_saved": ("Мои голоса", "My voices", "Мої голоси"),
    "ref_audio": ("Образец голоса", "Voice sample", "Зразок голосу"),
    "ref_text": ("Что сказано в образце", "What the sample says", "Що сказано у зразку"),
    "xvec": ("Без текста образца (качество ниже)", "No sample text (lower quality)", "Без тексту зразка (якість нижча)"),
    "text": ("Текст для озвучки", "Text to speak", "Текст для озвучення"),
    "speech_lang": ("Язык речи", "Speech language", "Мова мовлення"),
    "speaker": ("Голос", "Voice", "Голос"),
    "instruct": ("Манера речи (необязательно)", "Speaking style (optional)", "Манера мовлення (необов’язково)"),
    "design": ("Описание голоса", "Voice description", "Опис голосу"),
    "generate": ("Озвучить", "Generate", "Озвучити"),
    "result": ("Результат", "Result", "Результат"),
    "status": ("Статус", "Status", "Статус"),
    "save": ("Сохранить голос", "Save voice", "Зберегти голос"),
    "voice_file": ("Файл голоса", "Voice file", "Файл голосу"),
    "load_file": ("Загрузить файл голоса", "Load a voice file", "Завантажити файл голосу"),
    "ok": ("Готово", "Done", "Готово"),
    "no_text": ("Введите текст для озвучки.", "Enter the text to speak.", "Введіть текст для озвучення."),
    "no_audio": ("Добавьте образец голоса.", "Add a voice sample.", "Додайте зразок голосу."),
    "no_ref": ("Введите текст образца или включите режим без текста.", "Enter the sample text or enable the no-text mode.", "Введіть текст зразка або увімкніть режим без тексту."),
    "no_design": ("Опишите голос.", "Describe the voice.", "Опишіть голос."),
    "no_file": ("Выберите файл голоса.", "Choose a voice file.", "Виберіть файл голосу."),
    "bad_file": ("Не удалось прочитать файл голоса.", "Could not read the voice file.", "Не вдалося прочитати файл голосу."),
    "error": ("Ошибка", "Error", "Помилка"),
    "tg": ("Наш Telegram-канал", "Our Telegram channel", "Наш Telegram-канал"),
    "ui_lang": ("Язык сайта", "Interface language", "Мова сайту"),
    "h_voice": ("1. Голос", "1. Voice", "1. Голос"),
    "h_text": ("2. Текст и результат", "2. Text and result", "2. Текст і результат"),
    "auto": ("Определить автоматически", "Detect automatically", "Визначити автоматично"),
    "ready": ("Всё готово к работе", "Ready", "Усе готово до роботи"),
    "s1": ("Загрузите образец", "Add a sample", "Завантажте зразок"),
    "s1d": ("5–15 секунд чистой речи без музыки и шума, или запишите с микрофона.", "5–15 seconds of clean speech without music or noise, or record it.", "5–15 секунд чистого мовлення без музики та шуму, або запишіть із мікрофона."),
    "s2": ("Впишите его слова", "Type its words", "Впишіть його слова"),
    "s2d": ("Точно то, что звучит в образце. Так голос получается похожим.", "Exactly what is said in the sample. This makes the voice closer.", "Точно те, що звучить у зразку. Так голос виходить схожим."),
    "s3": ("Нажмите «Озвучить»", "Press Generate", "Натисніть «Озвучити»"),
    "s3d": ("Без видеокарты NVIDIA генерация может занимать несколько минут.", "Without an NVIDIA GPU generation may take several minutes.", "Без відеокарти NVIDIA генерація може тривати кілька хвилин."),
    "short": ("Образец слишком короткий. Нужно хотя бы 2 секунды, лучше 5–15.", "The sample is too short. Use at least 2 seconds, ideally 5–15.", "Зразок закороткий. Потрібно щонайменше 2 секунди, краще 5–15."),
    "silent": ("В образце тишина. Проверьте файл или микрофон.", "The sample is silent. Check the file or microphone.", "У зразку тиша. Перевірте файл або мікрофон."),
    "e_mem": ("Не хватает памяти. Закройте игры и другие программы или сократите текст и образец.", "Out of memory. Close games and other apps, or shorten the text and sample.", "Не вистачає пам’яті. Закрийте ігри та інші програми або скоротіть текст і зразок."),
    "e_gpu": ("Видеокарта недоступна. Обновите драйвер или запустите с параметром --device cpu --dtype float32.", "GPU is not available. Update the driver or run with --device cpu --dtype float32.", "Відеокарта недоступна. Оновіть драйвер або запустіть із параметром --device cpu --dtype float32."),
    "e_sox": ("Не найдена программа SoX. Установите её и перезапустите QVoice.", "SoX was not found. Install it and restart QVoice.", "Не знайдено програму SoX. Встановіть її та перезапустіть QVoice."),
    "e_other": ("Не получилось озвучить. Подробности есть в окне запуска.", "Generation failed. See the console window for details.", "Не вдалося озвучити. Подробиці є у вікні запуску."),
    "notice": (
        "Клонируйте только свой голос или голос с разрешения владельца. Запрещено использовать для обмана и выдачи себя за других.",
        "Clone only your own voice or one you have permission to use. Do not use it to deceive or impersonate people.",
        "Клонуйте лише свій голос або голос із дозволу власника. Заборонено використовувати для обману та видавання себе за інших.",
    ),
}

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Geologica:wght@300..700&display=swap" rel="stylesheet">
"""

CSS = """
:root, .dark {
  --ink: #f0f0f0; --soft: #a0a0a0; --line: #ffffff1c; --panel: linear-gradient(180deg, #171717, #0d0d0d);
  --body-background-fill: #070707; --body-text-color: #f0f0f0; --body-text-color-subdued: #a0a0a0;
  --background-fill-primary: #0c0c0c; --background-fill-secondary: #111;
  --block-background-fill: #0c0c0c; --block-border-color: #ffffff1c; --border-color-primary: #ffffff1c;
  --block-radius: 12px; --block-shadow: none; --panel-background-fill: transparent;
  --block-label-background-fill: #171717; --block-label-text-color: #c4c4c4; --block-label-border-color: #ffffff1c;
  --block-title-background-fill: transparent; --block-title-text-color: #c4c4c4;
  --block-info-text-color: #a0a0a0;
  --input-background-fill: #050505; --input-border-color: #ffffff1c; --input-border-color-focus: #ffffff73;
  --input-placeholder-color: #6b6b6b; --input-shadow: none; --input-shadow-focus: none;
  --button-primary-background-fill: #f0f0f0; --button-primary-background-fill-hover: #c9c9c9;
  --button-primary-text-color: #000; --button-primary-text-color-hover: #000; --button-primary-border-color: transparent;
  --button-secondary-background-fill: #ffffff0d; --button-secondary-background-fill-hover: #ffffff1c;
  --button-secondary-text-color: #f0f0f0; --button-secondary-border-color: #ffffff1c;
  --color-accent: #f0f0f0; --color-accent-soft: #ffffff14; --slider-color: #f0f0f0; --loader-color: #f0f0f0;
  --checkbox-background-color: #050505; --checkbox-background-color-selected: #f0f0f0;
  --checkbox-border-color: #ffffff40; --checkbox-border-color-selected: #f0f0f0;
  color-scheme: dark;
}
html, body, gradio-app {background: #070707 !important;}
body::before {content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background: radial-gradient(1100px 700px at 72% -160px, #3a3a3a, #1b1b1b 42%, transparent) no-repeat,
              radial-gradient(900px 800px at 0 70%, #1b1b1b, transparent) no-repeat;}
gradio-app {position: relative; z-index: 1; background: transparent !important;}
.gradio-container, .gradio-container * {font-family: Geologica, system-ui, sans-serif;}
.gradio-container {max-width: 1180px !important; width: 100% !important; margin: 0 auto !important;
                   padding: 0 24px 32px !important; background: transparent !important;}
.gradio-container .prose {max-width: none;}

#top {align-items: center; flex-wrap: wrap; gap: 10px; padding: 14px 0; border-bottom: 1px solid var(--line);}
#top > * {flex: 0 0 auto !important; min-width: 0 !important; width: auto !important;}
#top > #brand {flex: 1 1 auto !important;}
#top #ui-lang {width: 170px !important; background: transparent; border: 0; padding: 0;}
.gradio-container main, .gradio-container .app {padding-left: 0 !important; padding-right: 0 !important;}
#top > .form {margin: 0 !important; padding: 0 !important; width: fit-content !important; background: transparent !important; border: 0 !important; box-shadow: none !important;}
.brand {display: flex; align-items: center; gap: 10px; font-size: 20px; font-weight: 600; color: var(--ink);}
.tg {display: inline-block; background: #f0f0f0; color: #000 !important; text-decoration: none !important;
     font-weight: 500; font-size: 15px; padding: 9px 16px; border-radius: 9px; white-space: nowrap;}
.tg:hover {background: #c9c9c9;}

.hero {display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr); gap: 48px;
       align-items: center; padding: 56px 0 32px;}
.hero h1 {margin: 0; font-size: clamp(34px, 4.4vw, 56px); line-height: 1.07; font-weight: 500;
          letter-spacing: -.028em; color: var(--ink); text-wrap: balance;}
.hero p {margin: 18px 0 0; color: var(--soft); font-size: 17px;}
.wave {border: 1px solid #ffffff2b; border-radius: 16px; background: radial-gradient(120% 90% at 20% 0, #181818, #050505 62%);
       box-shadow: 0 50px 90px -50px #000, 0 0 90px -40px #ffffff30; height: 190px; padding: 28px;
       display: flex; align-items: center; justify-content: space-between; gap: 4px;}
.wave i {flex: 1; max-width: 6px; height: var(--h); border-radius: 4px; background: linear-gradient(#fff, #6a6a6a);
         animation: talk 1.8s ease-in-out infinite alternate; animation-delay: var(--d);}
@keyframes talk {from {transform: scaleY(.3);} to {transform: scaleY(1);}}
@media (prefers-reduced-motion: reduce) {.wave i {animation: none;}}

.steps {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 28px; margin: 8px 0 16px;}
.steps div {border-top: 1px solid var(--line); padding-top: 16px;}
.steps b {display: block; color: var(--ink); font-weight: 500; font-size: 17px; margin-bottom: 6px;}
.steps span {color: var(--soft); font-size: 15px; line-height: 1.55;}

.tab-container {gap: 4px; height: auto !important; padding-bottom: 10px;}
.tab-container::after {display: none;}
.tab-container button {border-radius: 9px !important; padding: 8px 16px !important; color: var(--soft) !important;}
.tab-container button:hover {background: #ffffff12 !important; color: #fff !important;}
.tab-container button.selected {background: #f0f0f0 !important; color: #000 !important;}
.tab-container button.selected::after {display: none !important;}
.tabitem {padding: 8px 0 0 !important; border: 0 !important;}

.cols {gap: 20px !important; align-items: stretch !important;}
.card {background: var(--panel) !important; border: 1px solid var(--line) !important; border-radius: 16px !important;
       padding: 20px !important; gap: 14px !important; min-width: min(340px, 100%) !important;}
.card > .form, .card .styler {background: transparent !important; border: 0 !important; box-shadow: none !important; gap: 14px !important;}
.card h3 {margin: 0; font-size: 20px; font-weight: 500; letter-spacing: -.012em;}
.card textarea, .card input[type=text] {border: 1px solid var(--line) !important; border-radius: 9px !important;}
.card textarea:focus, .card input[type=text]:focus {border-color: #ffffff73 !important;}
button.primary {min-height: 48px; border-radius: 9px !important; font-weight: 600 !important;}
button.secondary {border-radius: 9px !important;}
button:active {transform: scale(.98);}
:focus-visible {outline: 2px solid #fff; outline-offset: 2px;}

.gradio-container .html-container {padding: 0 !important;}
.card .block:not(.card):has(textarea, input[type=text], input[type=checkbox], input[role=listbox]) {background: transparent !important; border: 0 !important; padding: 0 !important;}
.card .wrap input {padding-left: 10px;}
.card .wrap-inner {border: 1px solid var(--line); border-radius: 9px; background: #050505; padding: 4px 0;}
#ui-lang .wrap {border: 1px solid var(--line) !important; border-radius: 9px;}
.tabs {margin-top: 16px;}

#foot {border-top: 1px solid var(--line); margin-top: 40px; padding-top: 20px; color: var(--soft); font-size: 14px;}
#foot p {color: var(--soft); margin: 0 0 6px;}
#foot a {color: var(--ink);}
footer {display: none !important;}

@media (max-width: 760px) {
  .gradio-container {padding: 0 14px 24px !important;}
  .hero {grid-template-columns: 1fr; gap: 28px; padding: 32px 0 24px;}
  .wave {height: 120px; padding: 18px; gap: 2px;}
  .steps {grid-template-columns: 1fr; gap: 16px;}
  #top > #brand {flex-basis: 100% !important;}
  #top #ui-lang {width: 130px !important;}
  .tg {font-size: 14px; padding: 9px 12px;}
  #top > .form, #top #ui-lang {flex: 0 0 130px !important; width: 130px !important; margin: 0 !important;}
  #top > .form > * {margin: 0 !important;}
  .tab-container button {padding: 8px 10px !important; font-size: 14px !important;}
}
"""

LOGO = ("<svg width='32' height='32' viewBox='0 0 56 56' aria-hidden='true'>"
        "<rect width='56' height='56' rx='15' fill='#f0f0f0'/>"
        "<g stroke='#000' stroke-width='4' stroke-linecap='round'>"
        "<path d='M12 24v8M20 17v22M28 11v34M36 19v18M44 25v6'/></g></svg>")


def tr(key, ui):
    return T[key][LANGS.index(ui)]


def header_html(ui):
    return f"<div class='brand'>{LOGO}<span>QVoice</span></div>"


def hero_html(ui):
    heights = [22, 38, 60, 44, 78, 56, 92, 64, 40, 70, 100, 74, 50, 86, 62, 34, 58, 80, 48, 68, 90, 54, 36, 62, 44, 28, 18]
    bars = "".join(f"<i style='--h:{h}%;--d:-{(i * 7 % 18) / 10}s'></i>" for i, h in enumerate(heights))
    by = {"ru": "от", "en": "by", "uk": "від"}[ui]
    return (f"<div class='hero'><div><h1>{tr('subtitle', ui)}</h1><p>QVoice {by} Qwile Software</p></div>"
            f"<div class='wave' aria-hidden='true'>{bars}</div></div>")


def tg_html(ui):
    return f"<a class='tg' href='{TG}' target='_blank' rel='noopener'>{tr('tg', ui)}</a>"


def steps_html(ui):
    cards = "".join(f"<div><b>{tr(k, ui)}</b><span>{tr(k + 'd', ui)}</span></div>" for k in ("s1", "s2", "s3"))
    return f"<div class='steps'>{cards}</div>"


def explain_error(e, ui):
    print(f"[QVoice] {type(e).__name__}: {e}")
    text = str(e).lower()
    if "out of memory" in text:
        return tr("e_mem", ui)
    if "cuda" in text:
        return tr("e_gpu", ui)
    if "sox" in text:
        return tr("e_sox", ui)
    return f"{tr('e_other', ui)} ({type(e).__name__}: {str(e)[:200]})"


def footer_html(ui):
    return (f"<p>{tr('notice', ui)}</p><p>Qwile Software · <a href='{TG}' target='_blank'>Telegram</a>"
            " · Powered by Qwen3-TTS (Apache 2.0)</p>")


def build_demo(tts: Qwen3TTSModel, ckpt: str, gen_kwargs_default: Dict[str, Any]) -> gr.Blocks:
    kind = _detect_model_kind(ckpt, tts)
    get_langs = getattr(tts.model, "get_supported_languages", None)
    get_spks = getattr(tts.model, "get_supported_speakers", None)
    langs = list((get_langs() if get_langs else None) or ["auto"])
    spks = list((get_spks() if get_spks else None) or [])
    def lang_choices(ui_):
        return [(tr("auto", ui_) if x.lower() == "auto" else x.replace("_", " ").title(), x) for x in langs]
    spk_choices = [(x.replace("_", " ").title(), x) for x in spks]
    default_lang = next((x for x in langs if x.lower() == "auto"), langs[0])

    translated = []  # (component, {property: key})
    speech_boxes = []

    def reg(component, **props):
        translated.append((component, props))
        return component

    def labeled(cls, key, **kw):
        return reg(cls(label=tr(key, "ru"), **kw), label=key)

    def button(key, **kw):
        return reg(gr.Button(tr(key, "ru"), **kw), value=key)

    def speech_lang():
        box = labeled(gr.Dropdown, "speech_lang", choices=lang_choices("ru"), value=default_lang)
        speech_boxes.append(box)
        return box

    def card():
        return gr.Column(elem_classes="card")

    def output():
        audio = labeled(gr.Audio, "result", type="numpy", interactive=False)
        status = reg(gr.Textbox(label=tr("status", "ru"), value=tr("ready", "ru"), interactive=False), label="status")
        return audio, status

    def fail(message):
        gr.Warning(message)
        return None, message

    def run(ui, method, **kw):
        try:
            wavs, sr = getattr(tts, method)(**kw, **gen_kwargs_default)
            return (sr, np.asarray(wavs[0], dtype=np.float32)), tr("ok", ui)
        except Exception as e:
            return fail(explain_error(e, ui))

    theme = gr.themes.Base(primary_hue="neutral", secondary_hue="neutral", neutral_hue="neutral")

    with gr.Blocks(theme=theme, css=CSS, head=HEAD, title="QVoice") as demo:
        with gr.Row(elem_id="top", equal_height=True):
            header = gr.HTML(header_html("ru"), elem_id="brand")
            ui = reg(gr.Dropdown(label=tr("ui_lang", "ru"), value="ru", interactive=True, show_label=False,
                                 container=False, elem_id="ui-lang",
                                 choices=[("Русский", "ru"), ("English", "en"), ("Українська", "uk")]),
                     label="ui_lang")
            tg = gr.HTML(tg_html("ru"))

        hero = gr.HTML(hero_html("ru"))

        if kind == "custom_voice":
            with gr.Row(elem_classes="cols"):
                with card():
                    text = labeled(gr.Textbox, "text", lines=5)
                    lang = speech_lang()
                    spk = labeled(gr.Dropdown, "speaker", choices=spk_choices, value=spks[0] if spks else None)
                    style = labeled(gr.Textbox, "instruct", lines=2)
                    btn = button("generate", variant="primary")
                with card():
                    audio, status = output()

            def custom(ui_, text_, lang_, spk_, style_):
                if not (text_ or "").strip():
                    return fail(tr("no_text", ui_))
                return run(ui_, "generate_custom_voice", text=text_.strip(), language=lang_,
                           speaker=spk_, instruct=(style_ or "").strip() or None)

            btn.click(custom, [ui, text, lang, spk, style], [audio, status])

        elif kind == "voice_design":
            with gr.Row(elem_classes="cols"):
                with card():
                    text = labeled(gr.Textbox, "text", lines=5)
                    lang = speech_lang()
                    desc = labeled(gr.Textbox, "design", lines=3)
                    btn = button("generate", variant="primary")
                with card():
                    audio, status = output()

            def design(ui_, text_, lang_, desc_):
                if not (text_ or "").strip():
                    return fail(tr("no_text", ui_))
                if not (desc_ or "").strip():
                    return fail(tr("no_design", ui_))
                return run(ui_, "generate_voice_design", text=text_.strip(), language=lang_,
                           instruct=desc_.strip())

            btn.click(design, [ui, text, lang, desc], [audio, status])

        else:
            steps = gr.HTML(steps_html("ru"))
            with reg(gr.Tab(tr("tab_clone", "ru")), label="tab_clone"):
                with gr.Row(elem_classes="cols"):
                    with card():
                        h1 = reg(gr.Markdown("### " + tr("h_voice", "ru")), value="h_voice")
                        ref = labeled(gr.Audio, "ref_audio", type="numpy", sources=["upload", "microphone"])
                        ref_text = labeled(gr.Textbox, "ref_text", lines=3)
                        xvec = labeled(gr.Checkbox, "xvec", value=False)
                        save_btn = button("save")
                        saved = labeled(gr.File, "voice_file", interactive=False, visible=False)
                    with card():
                        h2 = reg(gr.Markdown("### " + tr("h_text", "ru")), value="h_text")
                        text = labeled(gr.Textbox, "text", lines=6)
                        lang = speech_lang()
                        btn = button("generate", variant="primary", size="lg")
                        audio, status = output()

            with reg(gr.Tab(tr("tab_saved", "ru")), label="tab_saved"):
                with gr.Row(elem_classes="cols"):
                    with card():
                        file_in = labeled(gr.File, "load_file", file_types=[".pt"])
                        text2 = labeled(gr.Textbox, "text", lines=5)
                        lang2 = speech_lang()
                        btn2 = button("generate", variant="primary")
                    with card():
                        audio2, status2 = output()

            def check_ref(ui_, ref_, ref_text_, xvec_):
                if ref_ is None:
                    return tr("no_audio", ui_)
                wav, sr = _audio_to_tuple(ref_)
                if len(wav) < 2 * sr:
                    return tr("short", ui_)
                if np.max(np.abs(wav)) < 0.001:
                    return tr("silent", ui_)
                if not xvec_ and not (ref_text_ or "").strip():
                    return tr("no_ref", ui_)
                return None

            def clone(ui_, ref_, ref_text_, xvec_, text_, lang_):
                if not (text_ or "").strip():
                    return fail(tr("no_text", ui_))
                problem = check_ref(ui_, ref_, ref_text_, xvec_)
                if problem:
                    return fail(problem)
                return run(ui_, "generate_voice_clone", text=text_.strip(), language=lang_,
                           ref_audio=_audio_to_tuple(ref_), ref_text=(ref_text_ or "").strip() or None,
                           x_vector_only_mode=bool(xvec_))

            def save(ui_, ref_, ref_text_, xvec_):
                problem = check_ref(ui_, ref_, ref_text_, xvec_)
                if problem:
                    gr.Warning(problem)
                    return gr.update(value=None, visible=False), problem
                try:
                    items = tts.create_voice_clone_prompt(
                        ref_audio=_audio_to_tuple(ref_), ref_text=(ref_text_ or "").strip() or None,
                        x_vector_only_mode=bool(xvec_))
                    fd, path = tempfile.mkstemp(prefix="qvoice_", suffix=".pt")
                    os.close(fd)
                    torch.save({"items": [asdict(i) for i in items]}, path)
                    return gr.update(value=path, visible=True), tr("ok", ui_)
                except Exception as e:
                    message = explain_error(e, ui_)
                    gr.Warning(message)
                    return gr.update(value=None, visible=False), message

            def from_file(ui_, file_, text_, lang_):
                if file_ is None:
                    return fail(tr("no_file", ui_))
                if not (text_ or "").strip():
                    return fail(tr("no_text", ui_))
                try:
                    path = getattr(file_, "name", file_)
                    # weights_only=True: a voice file cannot run code
                    data = torch.load(path, map_location="cpu", weights_only=True)
                    items = [VoiceClonePromptItem(**d) for d in data["items"]]
                    if not items:
                        raise ValueError("empty")
                except Exception:
                    return fail(tr("bad_file", ui_))
                return run(ui_, "generate_voice_clone", text=text_.strip(), language=lang_,
                           voice_clone_prompt=items)

            btn.click(clone, [ui, ref, ref_text, xvec, text, lang], [audio, status])
            save_btn.click(save, [ui, ref, ref_text, xvec], [saved, status])
            btn2.click(from_file, [ui, file_in, text2, lang2], [audio2, status2])

        footer = gr.HTML(footer_html("ru"), elem_id="foot")

        def switch(ui_):
            updates = []
            for comp, props in translated:
                new = {p: tr(k, ui_) for p, k in props.items()}
                if isinstance(comp, gr.Markdown):
                    new["value"] = "### " + new["value"]
                if props.get("label") == "status":
                    new["value"] = tr("ready", ui_)
                if comp in speech_boxes:
                    new["choices"] = lang_choices(ui_)
                updates.append(gr.update(**new))
            extra = [header_html(ui_), hero_html(ui_), tg_html(ui_), footer_html(ui_)]
            if kind == "base":
                extra.append(steps_html(ui_))
            return extra + updates

        fixed = [header, hero, tg, footer] + ([steps] if kind == "base" else [])
        ui.change(switch, ui, fixed + [c for c, _ in translated])

    return demo


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.checkpoint and not args.checkpoint_pos:
        parser.print_help()
        return 0

    ckpt = _resolve_checkpoint(args)

    dtype = _dtype_from_str(args.dtype)
    attn_impl = "flash_attention_2" if args.flash_attn else None

    tts = Qwen3TTSModel.from_pretrained(
        ckpt,
        device_map=args.device,
        dtype=dtype,
        attn_implementation=attn_impl,
    )

    gen_kwargs_default = _collect_gen_kwargs(args)
    demo = build_demo(tts, ckpt, gen_kwargs_default)

    launch_kwargs: Dict[str, Any] = dict(
        server_name=args.ip,
        server_port=args.port,
        share=args.share,
        ssl_verify=True if args.ssl_verify else False,
    )
    if args.ssl_certfile is not None:
        launch_kwargs["ssl_certfile"] = args.ssl_certfile
    if args.ssl_keyfile is not None:
        launch_kwargs["ssl_keyfile"] = args.ssl_keyfile

    demo.queue(default_concurrency_limit=int(args.concurrency)).launch(**launch_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
