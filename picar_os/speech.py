"""Voice I/O: text-to-speech through the Robot HAT speaker and a hands-free
wake-word listener on the USB microphone (offline, Vosk).

  Speech     queue of utterances; Piper neural TTS (en_US-ryan-low), espeak fallback.
  Listener   continuous Vosk recognition; "hey car <command>" -> callback(command).
             Muted while the car is speaking so it doesn't hear itself.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path

log = logging.getLogger(__name__)

PIPER_MODEL = Path.home() / ".piper_models" / "en_US-ryan-low.onnx"
VOSK_MODEL_GLOB = "vosk-model-small-en-us*"
# Vosk writes "okay car", Azure writes "OK car" / "Hey, car" - accept all spellings
WAKE_PATTERNS = [r"\bhey,? car\b", r"\bhey,? pi ?car\b", r"\bok(?:ay)?,? car\b", r"\bhi,? car\b",
                 r"\bhello,? (?:pi ?)?car\b", r"\bpi ?car\b"]
# The small free-form model often mishears "hey car" ("a car", "hi car", "hey carl"). A
# grammar-restricted recogniser spots the wake word reliably; this looser pattern then strips
# the mis-heard wake word from the start of the free-form or Azure transcript.
LOOSE_WAKE = re.compile(r"^\W*(?:hey|hi|hay|a|okay|ok|hello|hallo)\W+"
                        r"(?:(?:pi|pai|pie|py|bi)\W*)?(?:car|cars|carl|kar|gar|car's|core)\b\W*"
                        r"|^\W*(?:hey|hi|hello|hallo|okay|ok)?\W*(?:picar|paikar|paigar|pikar|pycar)\b\W*", re.I)
VOICES = ("azure", "piper", "espeak")       # per-utterance override for Speech.say(voice=...)
WAKE_GRAMMAR = json.dumps(["hey car", "okay car", "hi car", "hey pi car", "pi car", "hello car",
                           "hello pi car", "[unk]"])


def loose_strip(text: str) -> tuple[bool, str]:
    m = LOOSE_WAKE.match(text)
    return (True, text[m.end():].strip(" ,.")) if m else (False, text)


CARLIKE = re.compile(r"^(?:(?:pi|pai|pie|py)-?)?(?:car|cars|carl|kar|gar|core|car's|kaa|ka)\W*$", re.I)


def drop_misheard_wake(text: str) -> str:
    """Azure misheard the wake word ("Pay car.", "Mummy, how is your battery?"): keep only the command."""
    words = text.split()
    for i, w in enumerate(words[:3]):
        if CARLIKE.match(w):
            return " ".join(words[i + 1:]).strip(" ,.")
    for i, w in enumerate(words[:2]):              # vocative comma: "Mummy, how is ..."
        if w.endswith(","):
            return " ".join(words[i + 1:]).strip(" ,.")
    return text.strip(" ,.")


def rms_dbfs(chunk: bytes) -> float:
    import numpy as np
    x = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
    if x.size == 0:
        return -120.0
    return float(20 * np.log10(max(1e-9, np.sqrt(np.mean(x * x)) / 32768.0)))


class Speech:
    def __init__(self, store, enable_speaker=None, simulate: bool = False) -> None:
        self.store = store
        self.enable_speaker = enable_speaker
        self.simulate = simulate
        self.q: queue.Queue[tuple[str, str | None]] = queue.Queue(maxsize=6)   # (text, voice override)
        self.speaking = threading.Event()
        self.last_spoken_end = 0.0
        self._piper = None
        self._piper_failed = False
        self._speaker_on = False
        self._running = False
        self.listeners: list = []      # callbacks(text) for UI echo
        self.azure = None              # AzureServices, set by the server
        self.engine = "offline"        # which voice spoke last: azure | piper | espeak
        self._proc: subprocess.Popen | None = None
        self._azure_warned = False

    def start(self) -> None:
        # The worker always runs and idles while voice_enabled is off: the switch is changed live in
        # the app, and a worker that never started (or exited) would keep the car mute until a restart.
        if self._running:
            return
        self._running = True
        threading.Thread(target=self._run, name="speech", daemon=True).start()

    def stop(self) -> None:
        self._running = False

    @property
    def busy(self) -> bool:
        return self.speaking.is_set() or not self.q.empty()

    def say(self, text: str, interrupt: bool = False, voice: str | None = None) -> None:
        """Queue an utterance. `voice` (azure | piper | espeak) overrides settings.voice for this
        utterance only; None uses the configured voice."""
        if not self.store.s.voice_enabled:
            return
        if voice is not None and voice not in VOICES:
            raise ValueError(f"unknown voice {voice!r} (use one of {', '.join(VOICES)})")
        text = " ".join(str(text).split())[:600]
        if not text:
            return
        if interrupt:
            self.clear()
        try:
            self.q.put_nowait((text, voice))
        except queue.Full:
            pass

    def clear(self) -> None:
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass

    def interrupt(self) -> None:
        """Stop talking now: drop queued speech and cut the sentence being played."""
        self.clear()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()

    def _run(self) -> None:
        preloaded = False
        while self._running:
            if not self.store.s.voice_enabled:
                self.clear()              # nothing queued before the switch went off is spoken later
                time.sleep(0.5)
                continue
            if not preloaded:
                preloaded = True
                if not self.simulate and self.store.s.voice == "piper" and PIPER_MODEL.exists():
                    self._piper_wav("ready")  # load the voice model now (~4 s) so the first reply isn't delayed
            try:
                text, voice = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            for cb in list(self.listeners):        # listeners only ever get the text
                try:
                    cb(text)
                except Exception:  # noqa: BLE001
                    pass
            if self.simulate or not self.store.s.speak_on_car:
                continue
            self.speaking.set()
            try:
                self._speak(text, voice)
            except Exception as exc:  # noqa: BLE001
                log.warning("speech failed: %s", exc)
            finally:
                self.speaking.clear()
                self.last_spoken_end = time.monotonic()

    def _ensure_speaker(self) -> None:
        if not self._speaker_on and self.enable_speaker:
            self.enable_speaker()
            self._speaker_on = True

    def _speak(self, text: str, voice: str | None = None) -> None:
        self._ensure_speaker()
        wav = None
        voice = voice or self.store.s.voice
        if voice == "azure" and self.azure and self.azure.speech_ready():
            try:
                wav, self.engine = self.azure.tts(text), "azure"
                self._azure_warned = False
            except Exception as exc:  # noqa: BLE001 - network/quota: fall back to offline voices
                if not self._azure_warned:
                    log.warning("Azure TTS failed (%s); using the offline voice", exc)
                    self._azure_warned = True
        if wav is None and voice in ("piper", "azure") and not self._piper_failed:
            wav = self._piper_wav(text)
            if wav:
                self.engine = "piper"
        if wav is None and shutil.which("espeak"):
            # "--" ends the options: text starting with "-" ("-wfoo") must not be parsed as one
            wav = subprocess.run(["espeak", "-s", "155", "-a", "170", "--stdout", "--", text],
                                 capture_output=True, timeout=20).stdout
            self.engine = "espeak"
        if wav:
            proc = self._proc = subprocess.Popen(["aplay", "-q"], stdin=subprocess.PIPE)
            try:
                proc.communicate(wav, timeout=60)
            except (subprocess.TimeoutExpired, BrokenPipeError):
                proc.kill()
                try:
                    proc.wait(timeout=2)       # reap it: no zombie aplay holding the sound card
                except subprocess.TimeoutExpired:
                    pass
            finally:
                self._proc = None

    def _piper_wav(self, text: str) -> bytes | None:
        try:
            if self._piper is None:
                if not PIPER_MODEL.exists():
                    raise FileNotFoundError(PIPER_MODEL)
                from piper import PiperVoice
                self._piper = PiperVoice.load(str(PIPER_MODEL))
            with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                with wave.open(tmp.name, "wb") as wf:
                    self._piper.synthesize_wav(text, wf)
                return Path(tmp.name).read_bytes()
        except Exception as exc:  # noqa: BLE001
            log.warning("Piper TTS unavailable (%s); using espeak", exc)
            self._piper_failed = True
            return None


def strip_wake_word(text: str) -> tuple[bool, str]:
    """Return (woke, remainder) for a transcript."""
    t = text.lower().strip()
    for pat in WAKE_PATTERNS:
        m = re.search(pat, t)
        if m:
            return True, t[m.end():].strip(" ,.")
    return False, t


class Listener:
    """Hands-free voice commands: say "hey car, explore the room"."""

    def __init__(self, store, speech: Speech, on_command, simulate: bool = False) -> None:
        self.store = store
        self.speech = speech
        self.on_command = on_command
        self.simulate = simulate
        self.state = "off"          # off | unavailable | listening | awake | hearing
        self.partial = ""
        self.last_heard = ""
        self.error: str | None = None
        self._running = False
        self._awake_until = 0.0
        self.device = None
        self.azure = None              # AzureServices, set by the server
        self.engine = "vosk"           # which recogniser produced the last command
        self._ptt = threading.Event()  # push-to-talk request
        self.level = -120.0            # mic level, dBFS (smoothed)
        self.peak = -120.0             # loudest level in the last ~2 s
        self._peak_t = 0.0
        self.wake_conf = 0.0

    def start(self) -> None:
        if self.simulate:
            self.state, self.error = "unavailable", "simulation"
            return
        if self._running:
            return
        # Started even while voice_enabled is off so the app's switch works live; the thread touches
        # neither the microphone nor the recogniser until the switch is on (see _run).
        self._running = True
        threading.Thread(target=self._run, name="listener", daemon=True).start()

    def stop(self) -> None:
        self._running = False

    @staticmethod
    def _find_model() -> str | None:
        # ~/.vosk_models is where SunFounder's voice assistant downloads models
        for root in (Path.home() / ".vosk_models", Path.home() / ".cache" / "vosk", Path("/opt/vosk_models")):
            if root.exists():
                candidates = sorted(p for p in root.glob(VOSK_MODEL_GLOB) if p.is_dir())
                if candidates:
                    return str(candidates[-1])
        return None

    def apply_gain(self) -> None:
        """Set the USB microphone's capture gain (ALSA mixer) from settings.mic_gain."""
        card = getattr(self, "_card", None)
        if card is None or not shutil.which("amixer"):
            return
        try:
            subprocess.run(["amixer", "-q", "-c", str(card), "sset", "Mic", str(int(self.store.s.mic_gain))],
                           capture_output=True, timeout=5)
            self._gain_applied = self.store.s.mic_gain
        except Exception as exc:  # noqa: BLE001
            log.warning("could not set mic gain: %s", exc)

    def _find_device(self):
        import sounddevice as sd
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0 and "usb" in d["name"].lower():
                m = re.search(r"\(hw:(\d+),", d["name"])
                self._card = int(m.group(1)) if m else None
                return i, int(d["default_samplerate"])
        info = sd.query_devices(kind="input")
        return None, int(info["default_samplerate"])

    def _run(self) -> None:
        while self._running and not self.store.s.voice_enabled:
            self.state = "off"
            self._ptt.clear()
            self._ptt.wait(0.5)
        if not self._running:
            return
        try:
            import sounddevice as sd
            from vosk import KaldiRecognizer, Model, SetLogLevel
            SetLogLevel(-1)
            model_path = self._find_model()
            if not model_path:
                raise FileNotFoundError("Vosk English model not found")
            model = Model(model_path)
            self.device, rate = self._find_device()
            self.apply_gain()
        except Exception as exc:  # noqa: BLE001
            self.state, self.error = "unavailable", str(exc)
            log.warning("voice listener unavailable: %s", exc)
            return

        q: queue.Queue[bytes] = queue.Queue(maxsize=50)
        utter: list[bytes] = []        # audio of the current utterance (for Azure re-transcription)
        max_chunks = int(15 * rate / 4000)

        def callback(indata, frames, t, status):  # noqa: ARG001
            try:
                q.put_nowait(bytes(indata))
            except queue.Full:
                pass

        while self._running:
            if not self.store.s.voice_enabled:     # master switch off: microphone closed, PTT ignored
                self.state = "off"
                self._ptt.clear()
                self._ptt.wait(0.5)
                continue
            if not self.store.s.wake_word:
                if self._ptt.is_set():
                    self._ptt.clear()
                    self._listen_once(sd, KaldiRecognizer, model, rate)
                self.state = "off"
                self._ptt.wait(0.5)
                continue
            try:
                rec = KaldiRecognizer(model, rate)                 # free-form: command text + end of utterance
                rec_wake = KaldiRecognizer(model, rate, WAKE_GRAMMAR)  # only wake phrases or [unk]
                rec_wake.SetWords(True)
                wake_hit = False
                wake_conf = 0.0
                with sd.RawInputStream(samplerate=rate, blocksize=4000, device=self.device,
                                       dtype="int16", channels=1, callback=callback):
                    self.state, self.error = "listening", None
                    while self._running and self.store.s.wake_word and self.store.s.voice_enabled:
                        try:
                            data = q.get(timeout=0.5)
                        except queue.Empty:
                            continue
                        # don't listen to ourselves
                        if self.speech.speaking.is_set() or time.monotonic() - self.speech.last_spoken_end < 0.4:
                            rec.Reset()
                            rec_wake.Reset()
                            wake_hit, wake_conf = False, 0.0
                            utter.clear()
                            continue
                        if rec_wake.AcceptWaveform(data):
                            res = json.loads(rec_wake.Result())
                            w = res.get("text", "")
                            if "car" in w:   # confidence of the wake phrase words
                                confs = [x.get("conf", 0) for x in res.get("result", []) if x.get("word") != "[unk]"]
                                wake_conf = max(wake_conf, sum(confs) / len(confs) if confs else 0.5)
                        else:
                            w = json.loads(rec_wake.PartialResult()).get("partial", "")
                            if "car" in w:
                                wake_conf = max(wake_conf, 0.5)
                        if "car" in w and not wake_hit:
                            wake_hit = True
                            if self.state == "listening":
                                self.state = "hearing"
                        if getattr(self, "_gain_applied", None) != self.store.s.mic_gain:
                            self.apply_gain()        # setting changed in the app
                        lvl = rms_dbfs(data)
                        self.level = 0.7 * self.level + 0.3 * lvl if self.level > -119 else lvl
                        nowm = time.monotonic()
                        if lvl > self.peak or nowm - self._peak_t > 2.0:
                            self.peak, self._peak_t = lvl, nowm
                        utter.append(data)
                        if len(utter) > max_chunks:
                            del utter[0]
                        if rec.AcceptWaveform(data):
                            text = json.loads(rec.Result()).get("text", "")
                            audio = b"".join(utter)
                            utter.clear()
                            self.partial = ""
                            if text:
                                self._handle_final(text, audio, rate, wake_hint=wake_hit, wake_conf=wake_conf)
                            wake_hit, wake_conf = False, 0.0
                            rec_wake.Reset()
                        else:
                            self.partial = json.loads(rec.PartialResult()).get("partial", "")
                            if self.partial and self.state == "listening" and strip_wake_word(self.partial)[0]:
                                self.state = "hearing"
                        if self.state in ("awake", "hearing") and time.monotonic() > self._awake_until \
                                and not self.partial:
                            self.state = "listening"
            except Exception as exc:  # noqa: BLE001
                self.state, self.error = "unavailable", str(exc)
                log.warning("microphone error: %s", exc)
                time.sleep(3)

    def listen_once(self) -> bool:
        """Push-to-talk: capture exactly one sentence from the car microphone, then stop."""
        if not self.store.s.voice_enabled:
            self.state = "off"
            return False
        if self.state in ("unavailable",) or not self._running:
            return False
        if self.store.s.wake_word:          # already listening all the time
            self.state, self._awake_until = "awake", time.monotonic() + 8
            return True
        self._ptt.set()
        return True

    def _listen_once(self, sd, KaldiRecognizer, model, rate: int) -> None:
        q: queue.Queue[bytes] = queue.Queue(maxsize=100)

        def callback(indata, frames, t, status):  # noqa: ARG001
            try:
                q.put_nowait(bytes(indata))
            except queue.Full:
                pass
        rec = KaldiRecognizer(model, rate)
        chunks: list[bytes] = []
        text, started = "", time.monotonic()
        heard_speech = False
        try:
            with sd.RawInputStream(samplerate=rate, blocksize=4000, device=self.device,
                                   dtype="int16", channels=1, callback=callback):
                self.state, self.partial = "ptt", ""
                while self._running and self.store.s.voice_enabled:
                    elapsed = time.monotonic() - started
                    if elapsed > 12 or (elapsed > 6 and not heard_speech):
                        break                      # nothing said, or talking too long
                    try:
                        data = q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    chunks.append(data)
                    self.level = rms_dbfs(data)
                    if rec.AcceptWaveform(data):
                        text = json.loads(rec.Result()).get("text", "")
                        if text:
                            break                  # end of the sentence
                    else:
                        self.partial = json.loads(rec.PartialResult()).get("partial", "")
                        heard_speech = heard_speech or bool(self.partial)
                if not self.store.s.voice_enabled:
                    return                         # switched off mid-sentence: drop what was heard
                if not text:
                    text = json.loads(rec.FinalResult()).get("text", "")
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
            log.warning("push-to-talk failed: %s", exc)
            return
        finally:
            self.partial = ""
        audio = b"".join(chunks)
        self.engine = "vosk"
        if text and self.azure and self.store.s.cloud_stt and self.azure.speech_ready():
            try:
                better = self.azure.stt(audio, rate)
                if better:
                    text, self.engine = better, "azure"
            except Exception as exc:  # noqa: BLE001
                log.warning("Azure STT failed (%s); using the offline transcript", exc)
        woke, rest = strip_wake_word(text)
        if not woke:
            woke, rest = loose_strip(text)
        command = (rest if woke else text).strip(" ,.")
        if command:
            self._dispatch(command)
        else:
            self.last_heard = ""
            self.speech.say("Sorry, I didn't hear anything.")

    def _handle_final(self, text: str, audio: bytes = b"", rate: int = 16000, wake_hint: bool = False,
                      wake_conf: float = 0.0) -> None:
        self.wake_conf = wake_conf
        woke, rest = strip_wake_word(text)
        if not woke:
            woke, rest = loose_strip(text)
        if not woke and wake_hint:            # grammar recogniser heard the wake word; text is garbled
            woke, rest = True, text
        now = time.monotonic()
        followup = now < self._awake_until
        self.engine = "vosk"
        # Vosk (offline) spots the wake word; only then is the utterance sent to Azure
        # Speech for an accurate transcript - nothing is uploaded otherwise.
        if (woke or followup) and audio and self.azure and self.store.s.cloud_stt and self.azure.speech_ready():
            try:
                better = self.azure.stt(audio, rate)
                if better:
                    self.engine = "azure"
                    w2, r2 = strip_wake_word(better)
                    if not w2:
                        w2, r2 = loose_strip(better)      # "Hey Carl, ..." / "A car, ..."
                    if w2:
                        woke, rest = True, r2
                    elif followup:
                        text = better
                    elif wake_hint and wake_conf >= 0.8:
                        # confident local wake word, Azure misheard it ("Pay car.", "Mummy, ...")
                        woke, rest = True, drop_misheard_wake(better)
                        log.info("wake word heard locally (conf %.2f); Azure: %r -> %r", wake_conf, better, rest)
                    else:
                        # weak local hit and no wake word in the accurate transcript: false trigger
                        log.info("ignored (weak wake %.2f, none in Azure transcript): %r", wake_conf, better)
                        woke, rest = False, ""
            except Exception as exc:  # noqa: BLE001 - keep the offline transcript
                log.warning("Azure STT failed (%s); using the offline transcript", exc)
        if woke and rest:
            self._dispatch(rest)
        elif woke:
            self.state, self._awake_until = "awake", now + 7
            self.speech.say("Yes?")
        elif followup:
            self._dispatch(text)
        else:
            self.state = "listening"

    def _dispatch(self, command: str) -> None:
        self.last_heard = command
        self.state, self._awake_until = "listening", 0.0
        try:
            self.on_command(command)
        except Exception:  # noqa: BLE001
            log.exception("voice command failed")

    def status(self) -> dict:
        return {"state": self.state, "partial": self.partial, "last": self.last_heard, "error": self.error,
                "engine": self.engine, "level_db": round(self.level, 1), "peak_db": round(self.peak, 1),
                "wake_conf": round(self.wake_conf, 2),
                "enabled": bool(self.store.s.voice_enabled and self.store.s.wake_word)}
