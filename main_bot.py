#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QVoice Bot — Telegram-бот: MP3 → голосовое сообщение (OGG/Opus)

Эксклюзивно для софта QVoice (Qwile Software)
Канал: https://t.me/Qwile_Games

Запуск: двойной клик по файлу.
"""

import os
import sys
import time
import json
import subprocess
import traceback
from pathlib import Path

# ============================================================
#  БРЕНДИНГ
# ============================================================
APP_NAME      = "QVoice Bot"
AUTHOR        = "Qwile Software"
CHANNEL_URL   = "https://t.me/Qwile_Games"
CHANNEL_TAG   = "@Qwile_Games"
INFO_LINE     = f"{APP_NAME} — эксклюзивно для софта QVoice от {AUTHOR}"

# ============================================================
#  Автоустановка зависимостей
# ============================================================
REQUIRED = [
    ("requests",       "requests"),
    ("imageio_ffmpeg", "imageio-ffmpeg"),
]


def _ensure_pip():
    try:
        import pip  # noqa
        return True
    except ImportError:
        return False


def _pip_install(pkg: str) -> bool:
    print(f"  ⏳ Устанавливаю {pkg} ...")
    try:
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--upgrade", pkg],
            capture_output=True, text=True,
        )
        if r.returncode == 0:
            print(f"  ✅ {pkg} установлен")
            return True
        print(f"  ❌ Не удалось установить {pkg}")
        print("     " + (r.stderr or r.stdout or "").strip()[-400:])
        return False
    except Exception as e:
        print(f"  ❌ Ошибка pip: {e}")
        return False


def ensure_dependencies():
    """Проверяет и при необходимости доустанавливает зависимости."""
    missing = []
    for mod, pkg in REQUIRED:
        try:
            __import__(mod)
        except ImportError:
            missing.append((mod, pkg))

    if not missing:
        return True

    print("\n🔧 Первый запуск — доустанавливаю зависимости...\n")
    if not _ensure_pip():
        print("  ❌ pip не найден. Установи Python с python.org (галочка Add to PATH).")
        return False

    ok = True
    for mod, pkg in missing:
        if not _pip_install(pkg):
            ok = False
    return ok


# ============================================================
#  Конфиг (токен) — хранится у пользователя в системе
# ============================================================
def config_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home())
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    d = Path(base) / "QVoice"
    d.mkdir(parents=True, exist_ok=True)
    return d


CONFIG_FILE = config_dir() / "bot_config.json"


def load_token() -> str:
    try:
        if CONFIG_FILE.exists():
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            return (data.get("token") or "").strip()
    except Exception:
        pass
    return ""


def save_token(token: str) -> None:
    data = {"token": token.strip(), "app": APP_NAME, "author": AUTHOR}
    CONFIG_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                           encoding="utf-8")


def delete_token() -> bool:
    if CONFIG_FILE.exists():
        try:
            CONFIG_FILE.unlink()
            return True
        except Exception:
            try:
                CONFIG_FILE.write_text("{}", encoding="utf-8")
                return True
            except Exception:
                return False
    return True


# ============================================================
#  UI / helpers
# ============================================================
LINE = "═" * 60
THIN = "─" * 60


def clear():
    os.system("cls" if os.name == "nt" else "clear")


def pause(msg="Enter — в меню..."):
    try:
        input(msg)
    except (EOFError, KeyboardInterrupt):
        pass


def header():
    print(LINE)
    print(f"  🎙  {APP_NAME}")
    print(f"  {INFO_LINE}")
    print(f"  Канал: {CHANNEL_URL}")
    print(LINE)


def main_menu():
    token = load_token()
    status = "✅ ТОКЕН СОХРАНЁН" if token else "❌ токен не задан"
    print()
    print(f"  Статус: {status}")
    print(THIN)
    print("  1 — 🔑 Вставить / изменить токен бота (с мини-гайдом)")
    print("  2 — 🚀 Запустить бота")
    print("  3 — 🗑  Удалить токен навсегда")
    print("  0 — 🚪 Выход")
    print(THIN)


# ============================================================
#  Мини-гайд для новичков
# ============================================================
GUIDE = f"""
{LINE}
  📚  МИНИ-ГАЙД: как создать своего бота в Telegram
{LINE}

  Шаг 1.  Открой Telegram и найди официального бота:
          @BotFather   (ссылкой: https://t.me/BotFather)

  Шаг 2.  Нажми «Start» и отправь команду:
          /newbot

  Шаг 3.  Придумай имя бота (то, что видят люди), например:
          QVoice My Bot

  Шаг 4.  Придумай username бота. Он обязан заканчиваться на «bot»,
          например:  qvoice_my_bot
          Если ник занят — попробуй другой.

  Шаг 5.  В ответ придёт сообщение вида:
          Use this token to access the HTTP API:
          1234567890:AAxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
          Это и есть ТОКЕН. Скопируй его ПОЛНОСТЬЮ
          (вся строка с двоеточием, без пробелов).

  Шаг 6.  Вернись сюда и вставь токен в пункт 1 меню.
          Он сохранится в файл на этом компьютере —
          и больше вводить не придётся.

  Шаг 7.  Пункт 2 меню — запуск бота.
          Открой в Telegram своего бота и нажми Start.
          Отправь ему mp3 — вернёт голосовое.

  ⚠️  ВАЖНО:
      • Никому не показывай свой токен — это ключ доступа к боту.
      • Пункт 3 меню — навсегда удалить токен с этого компьютера.
      • Телефон/компьютер должны иметь интернет, пока бот запущен.

  💡  Если Python не открывается двойным кликом — открой cmd и:
          python qvoice_bot.py
      или переименуй файл в  qvoice_bot.pyw  (запуск без окна).

  🎮  Больше проектов и обновлений: {CHANNEL_URL}
{LINE}
"""


def show_guide():
    clear()
    print(GUIDE)
    pause("Enter — назад в меню...")


# ============================================================
#  Работа с токеном
# ============================================================
def ask_token():
    clear()
    header()
    print()
    print("  🔑 Вставь токен своего бота и нажми Enter.")
    print("  (токен выглядит как  1234567890:AAxxxx...  )")
    print()
    print(f"  Не знаешь откуда взять токен? Открой пункт «1» ещё раз,")
    print(f"  там полный мини-гайд. Или сразу: https://t.me/BotFather")
    print()
    print("  Пустой ввод или 0 — отмена и возврат в меню.")
    print(THIN)
    try:
        tok = input("  Токен: ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    if not tok or tok == "0":
        print("\n  Отменено.")
        pause()
        return
    if ":" not in tok or len(tok) < 25:
        print("\n  ⚠️  Токен выглядит подозрительно коротким/неполным.")
        print("     Всё равно сохранить? [y/N]")
        if input("  > ").strip().lower() != "y":
            print("  Не сохранил.")
            pause()
            return
    save_token(tok)
    print(f"\n  ✅ Токен сохранён в:\n     {CONFIG_FILE}")
    print("     Теперь пункт «2» — запуск бота.")
    pause()


def cmd_delete_token():
    clear()
    header()
    print()
    print("  🗑  Удалить токен бота НАВСЕГДА с этого компьютера?")
    print("     Бот перестанет запускаться, пока не вставишь новый токен.")
    print("     Файл конфига будет удалён.")
    print()
    if input("  Точно удалить? Введи  ДА  для подтверждения: ").strip().upper() != "ДА":
        print("\n  Отменено.")
        pause()
        return
    if delete_token():
        print("\n  ✅ Токен удалён навсегда.")
    else:
        print("\n  ❌ Не получилось удалить файл. Удали вручную:")
        print(f"     {CONFIG_FILE}")
    pause()


# ============================================================
#  Telegram-бот (запуск из пункта 2)
# ============================================================
def run_bot():
    token = load_token()
    if not token:
        clear()
        header()
        print("\n  ❌ Токен не задан. Сначала пункт «1» в меню.")
        pause()
        return

    clear()
    header()

    try:
        import requests
    except ImportError:
        print("\n  ❌ Модуль requests не установлен.")
        pause()
        return

    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ffmpeg = None
    if not ffmpeg:
        import shutil
        ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("\n  ❌ ffmpeg не найден (imageio-ffmpeg не установился).")
        print("     Попробуй:  pip install imageio-ffmpeg")
        pause()
        return

    API = f"https://api.telegram.org/bot{token}"
    try:
        me = requests.get(f"{API}/getMe", timeout=30).json()
    except Exception as e:
        print(f"\n  ❌ Нет связи с Telegram: {e}")
        pause()
        return
    if not me.get("ok"):
        print(f"\n  ❌ Токен невалиден: {me.get('description')}")
        pause()
        return

    bot_username = me["result"]["username"]

    # рабочая папка
    workdir = Path(os.environ.get("TEMP") or os.environ.get("TMP") or "/tmp") / "qvoice_bot"
    workdir.mkdir(exist_ok=True)

    print()
    print(f"  ✅ Бот запущен: @{bot_username}")
    print(f"     Ссылка: https://t.me/{bot_username}")
    print(f"     ffmpeg: {ffmpeg}")
    print(THIN)
    print("  Отправь боту mp3 — вернёт голосовым (OGG/Opus).")
    print("  Ctrl+C или закрой окно — остановить бота и вернуться в систему.")
    print(THIN)

    # ------ внутренние функции бота ------
    def send_message(chat_id, text):
        try:
            requests.post(
                f"{API}/sendMessage",
                data={
                    "chat_id": chat_id,
                    "text": text,
                    "disable_web_page_preview": True,
                },
                timeout=30,
            )
        except Exception:
            pass

    def convert_to_voice(src: Path) -> Path:
        dst = src.with_suffix(".ogg")
        cmd = [
            ffmpeg, "-y", "-i", str(src),
            "-c:a", "libopus",
            "-b:a", "32k",
            "-vbr", "on",
            "-compression_level", "10",
            "-application", "voip",
            "-ac", "1",
            "-ar", "48000",
            "-frame_duration", "60",
            str(dst),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or "").strip()[-500:] or "ffmpeg error")
        return dst

    def handle_update(update):
        msg = update.get("message")
        if not msg:
            return
        chat_id = msg["chat"]["id"]
        msg_id = msg["message_id"]
        text = (msg.get("text") or "").strip()

        if text.startswith("/start") or text.startswith("/help"):
            send_message(
                chat_id,
                "Привет! Я — бот QVoice 🎙\n\n"
                "Отправь мне mp3 (или любой аудиофайл) — верну его "
                "голосовым сообщением (OGG/Opus, как в Telegram/WhatsApp).\n\n"
                "Можно присылать несколько файлов подряд. "
                "Аудио можно отправлять и как «файл».\n\n"
                f"Проект QVoice от {AUTHOR}\n"
                f"Канал: {CHANNEL_URL}",
            )
            return

        if msg.get("voice"):
            try:
                requests.post(
                    f"{API}/sendVoice",
                    data={
                        "chat_id": chat_id,
                        "voice": msg["voice"]["file_id"],
                        "reply_to_message_id": msg_id,
                    },
                    timeout=60,
                )
            except Exception as e:
                send_message(chat_id, f"❌ {e}")
            return

        media = msg.get("audio") or msg.get("document") or msg.get("video_note")
        if not media:
            if text:
                send_message(chat_id, "Отправь mp3 / аудиофайл — сконвертирую в голосовое.")
            return

        file_id = media.get("file_id")
        if not file_id:
            send_message(chat_id, "Не вижу файла 🤔")
            return

        file_name = media.get("file_name") or "audio.mp3"
        duration = media.get("duration")

        ext = Path(file_name).suffix.lower() or ".mp3"
        if len(ext) > 6:
            ext = ".mp3"
        local = workdir / f"{update['update_id']}{ext}"

        try:
            info = requests.get(
                f"{API}/getFile", params={"file_id": file_id}, timeout=60
            ).json()
            if not info.get("ok"):
                send_message(chat_id,
                             f"Не смог получить файл: {info.get('description','?')}")
                return
            file_path = info["result"]["file_path"]

            r = requests.get(
                f"https://api.telegram.org/file/bot{token}/{file_path}",
                timeout=600,
            )
            r.raise_for_status()
            local.write_bytes(r.content)

            send_message(chat_id, "⏳ Конвертирую...")
            ogg = convert_to_voice(local)

            with open(ogg, "rb") as f:
                files = {"voice": (ogg.name, f, "audio/ogg")}
                data = {
                    "chat_id": str(chat_id),
                    "reply_to_message_id": str(msg_id),
                }
                if duration:
                    data["duration"] = str(duration)
                resp = requests.post(
                    f"{API}/sendVoice", files=files, data=data, timeout=600
                ).json()

            if not resp.get("ok"):
                with open(ogg, "rb") as f:
                    files = {"document": (ogg.name, f, "audio/ogg")}
                    data = {
                        "chat_id": str(chat_id),
                        "reply_to_message_id": str(msg_id),
                    }
                    r2 = requests.post(
                        f"{API}/sendDocument", files=files, data=data, timeout=600
                    ).json()
                if r2.get("ok"):
                    send_message(chat_id,
                                 f"⚠️ Голосовым не вышло ({resp.get('description')}), "
                                 "отправил файлом .ogg.")
                else:
                    send_message(chat_id,
                                 f"❌ Не смог отправить: {r2.get('description')}")
        except Exception as e:
            send_message(chat_id, f"❌ Ошибка: {e}")
            traceback.print_exc()
        finally:
            for p in workdir.glob(f"{update['update_id']}*"):
                try:
                    p.unlink()
                except Exception:
                    pass
            try:
                if local.exists():
                    local.unlink()
            except Exception:
                pass

    # ------ цикл long-polling ------
    offset = 0
    try:
        while True:
            try:
                r = requests.get(
                    f"{API}/getUpdates",
                    params={"timeout": 50, "offset": offset,
                            "allowed_updates": ["message"]},
                    timeout=70,
                ).json()
            except requests.exceptions.Timeout:
                continue
            except Exception as e:
                print(f"  ⚠️ Сеть: {e}")
                time.sleep(3)
                continue

            if not r.get("ok"):
                print(f"  ⚠️ API: {r.get('description')}")
                time.sleep(3)
                continue

            for upd in r.get("result", []):
                offset = max(offset, upd["update_id"] + 1)
                try:
                    handle_update(upd)
                except Exception:
                    traceback.print_exc()
    except KeyboardInterrupt:
        print("\n  🛑 Бот остановлен.")
        pause()


# ============================================================
#  Точка входа
# ============================================================
def main():
    clear()
    print(LINE)
    print(f"  🎙  {APP_NAME}")
    print(f"  {INFO_LINE}")
    print(f"  Канал: {CHANNEL_URL}")
    print(LINE)
    print("  Проверяю окружение...")

    if not ensure_dependencies():
        print("\n  ❌ Не удалось подготовить зависимости.")
        pause("Enter для выхода...")
        return

    clear()
    header()
    print("\n  👋 Добро пожаловать в QVoice Bot!")
    print("     Это бот для QVoice: mp3 → голосовое сообщение.")
    print(f"     Разработчик: {AUTHOR}  •  Канал: {CHANNEL_TAG}")
    print("\n  При первом использовании загляни в пункт «1» —")
    print("  там мини-гайд, как создать бота и получить токен.")
    pause()

    while True:
        clear()
        header()
        main_menu()
        try:
            choice = input("  Выбор: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Пока!")
            return

        if choice == "1":
            show_guide()
            ask_token()
        elif choice == "2":
            run_bot()
        elif choice == "3":
            cmd_delete_token()
        elif choice == "0":
            print("\n  Пока! Спасибо, что пользуешься QVoice.")
            time.sleep(0.8)
            return
        else:
            print("  ⚠️ Нет такого пункта.")
            pause()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nОстановлено.")