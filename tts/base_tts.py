from threading import Thread
from threading import Lock
import queue
from queue import Queue
from io import BytesIO
from enum import Enum
import time
import numpy as np

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from avatars.base_avatar import BaseAvatar

from utils.logger import logger
from .voice_profile_store import VoiceProfileRegistry

class State(Enum):
    RUNNING = 0
    PAUSE = 1

class BaseTTS:
    def __init__(self, opt, parent: "BaseAvatar"):
        self.opt = opt
        self.parent = parent
        self.voice_profiles = VoiceProfileRegistry()
        self.plugin_name = getattr(opt, "tts", self.__class__.__name__)

        # Every provider eventually emits the same fixed-size PCM chunks so
        # the avatar pipeline never needs provider-specific playback logic.

        # TTS 最终也要落到“20ms 音频块”这个统一接口上。
        self.sample_rate = 16000
        self.chunk = self.sample_rate // (opt.fps*2) # 320 samples per chunk (20ms * 16000 / 1000)
        self.input_stream = BytesIO()

        self.msgqueue = Queue()
        self.state = State.RUNNING
        self._request_lock = Lock()
        self._generation = 0
        self._request_seq = 0
        self._active_request: dict | None = None

    def _update_defined(self, target: dict, source: dict):
        for key, value in source.items():
            if value is not None:
                target[key] = value

    def _build_request_meta(self):
        # 每一句播报都分配一个稳定 request_id，并记录它所属的“代次”。
        # flush_talk() 会提升 generation，用来让旧句自动失效。
        with self._request_lock:
            self._request_seq += 1
            return {
                "request_id": f"{self.plugin_name}-{self._request_seq:06d}",
                "generation": self._generation,
                "created_at": time.time(),
            }

    def _get_request_meta(self, textevent: dict | None):
        textevent = textevent or {}
        return dict(textevent.get("_tts_meta") or {})

    def _set_active_request(self, text: str, textevent: dict):
        # active_request 用于处理中断：
        # 当外部调用 flush_talk() 时，需要知道“当前正在说哪一句”，
        # 才能补一个带 interrupted 标记的 end 事件。
        with self._request_lock:
            self._active_request = {
                "text": text,
                "textevent": dict(textevent),
            }

    def _clear_active_request(self, textevent: dict):
        request_id = self._get_request_meta(textevent).get("request_id")
        with self._request_lock:
            active_request = self._active_request or {}
            active_meta = self._get_request_meta(active_request.get("textevent"))
            if active_meta.get("request_id") == request_id:
                self._active_request = None

    def _sanitize_text(self, text: str):
        text = (text or "").replace("\r", " ").replace("\n", " ").strip()
        if len(text) <= 48:
            return text
        return text[:45] + "..."

    def _log_tts(self, phase: str, text: str, textevent: dict | None = None, **kwargs):
        # 统一日志格式，方便后续按 request_id 串起：
        # 入队 -> resolve -> begin -> start -> end / error / flush
        meta = self._get_request_meta(textevent)
        fields = [
            f"plugin={self.plugin_name}",
            f"phase={phase}",
            f"request_id={meta.get('request_id', '-')}",
            f"generation={meta.get('generation', '-')}",
            f"voice_id={((textevent or {}).get('tts') or {}).get('voice_id', '-')}",
            f"text={self._sanitize_text(text)}",
        ]
        for key, value in kwargs.items():
            if value is not None:
                fields.append(f"{key}={value}")
        logger.info("[tts] " + " ".join(fields))

    def resolve_tts_request(self, textevent: dict | None):
        # Normalize request overrides, voice profile defaults and startup
        # defaults into one runtime-ready TTS config.
        # 统一做“请求级参数 + profile 默认值 + 启动参数默认值”的合并。
        # 这样各个 TTS 插件只关心最终可用配置，不重复写解析逻辑。
        textevent = dict(textevent or {})
        textevent.setdefault("tts", dict(textevent.get("tts") or {}))
        if "_tts_meta" not in textevent:
            textevent["_tts_meta"] = self._build_request_meta()
        request_tts = dict(textevent.get("tts") or {})

        if textevent.get("voice_id") and "voice_id" not in request_tts:
            request_tts["voice_id"] = textevent["voice_id"]
        if textevent.get("source_lang") and "source_lang" not in request_tts:
            request_tts["source_lang"] = textevent["source_lang"]
        if textevent.get("target_lang") and "target_lang" not in request_tts:
            request_tts["target_lang"] = textevent["target_lang"]

        profile = self.voice_profiles.resolve(request_tts.get("voice_id"), getattr(self.opt, "tts", None))
        resolved_tts = {}
        if profile:
            self._update_defined(resolved_tts, profile.get("tts", {}))
            resolved_tts.setdefault("voice_id", profile.get("id"))
            resolved_tts.setdefault("profile_dir", profile.get("profile_dir"))
            if profile.get("preferred_tts"):
                resolved_tts.setdefault("preferred_tts", profile["preferred_tts"])
            if profile.get("translation"):
                resolved_tts.setdefault("translation", profile["translation"])

        self._update_defined(resolved_tts, request_tts)
        if "ref_file" not in resolved_tts and "expected_ref_file" not in resolved_tts:
            resolved_tts.setdefault("ref_file", self.opt.REF_FILE)
        resolved_tts.setdefault("ref_text", self.opt.REF_TEXT)
        resolved_tts.setdefault("tts_server", self.opt.TTS_SERVER)

        merged_event = dict(textevent)
        merged_event["tts"] = resolved_tts
        if profile and profile.get("translation") and "translation" not in merged_event:
            merged_event["translation"] = profile["translation"]
        request_id = self._get_request_meta(merged_event).get("request_id")
        with self._request_lock:
            active_request = self._active_request or {}
            active_meta = self._get_request_meta(active_request.get("textevent"))
            if active_meta.get("request_id") == request_id:
                self._active_request = {
                    "text": merged_event.get("text", active_request.get("text", "")),
                    "textevent": dict(merged_event),
                }
        self._log_tts(
            "resolve",
            merged_event.get("text", ""),
            merged_event,
            profile=profile.get("id") if profile else "-",
            ref_file=resolved_tts.get("ref_file") or resolved_tts.get("expected_ref_file"),
        )
        return resolved_tts, merged_event, profile

    def list_voice_profiles(self):
        return self.voice_profiles.list_profiles(getattr(self.opt, "tts", None))

    def ensure_required_tts_fields(self, tts_cfg: dict, textevent: dict, text: str, *required_fields: str):
        # 训练型/克隆型 TTS 缺少 ref.wav、ref.txt 时，直接在这里打清晰日志，
        # 避免插件继续往下跑，最后把问题藏到远端服务报错里。
        missing_fields = [field for field in required_fields if not tts_cfg.get(field)]
        if not missing_fields:
            return True
        self._log_tts(
            "missing_config",
            text,
            textevent,
            missing=",".join(missing_fields),
            expected_ref_file=tts_cfg.get("expected_ref_file"),
        )
        return False

    def is_request_active(self, textevent: dict | None):
        meta = self._get_request_meta(textevent)
        return (
            self.state == State.RUNNING
            and meta.get("generation") == self._generation
        )

    def _public_event(self, textevent: dict | None):
        textevent = dict(textevent or {})
        meta = textevent.pop("_tts_meta", None) or {}
        if meta.get("request_id") and "request_id" not in textevent:
            textevent["request_id"] = meta["request_id"]
        return textevent

    def emit_status_frame(self, textevent: dict, text: str, status: str, interrupted: bool = False):
        # start/end 之外，中断场景也统一走这里，保证上层看到的生命周期一致。
        if not hasattr(self.parent, "put_audio_frame"):
            return False
        eventpoint = self._public_event(textevent)
        eventpoint.update({
            "status": status,
            "text": text,
        })
        if interrupted:
            eventpoint["interrupted"] = True
        self.parent.put_audio_frame(np.zeros(self.chunk, np.float32), eventpoint)
        self._log_tts(status, text, textevent, interrupted=interrupted)
        return True

    def emit_audio_frame(self, frame: np.ndarray, textevent: dict, text: str, status: str | None = None):
        # 真正下发音频块之前，先做“代次检查”。
        # 一旦 flush_talk() 已经让这句过期，就立刻停止旧句输出。
        if not self.is_request_active(textevent):
            return False
        eventpoint = self._public_event(textevent)
        if status:
            eventpoint["status"] = status
            eventpoint["text"] = text
            self._log_tts(status, text, textevent)
        self.parent.put_audio_frame(frame.astype(np.float32), eventpoint)
        return True

    def push_audio_samples(self, stream: np.ndarray, textevent: dict, text: str,
        # Shared chunker used by every provider after it decodes raw audio into
        # float32 waveform samples.
                           first_chunk: bool, remainder: np.ndarray | None = None):
        # 统一的切块逻辑：
        # - remainder 保存上一次不足 20ms 的尾巴；
        # - first_chunk 负责只发一次 start 事件；
        # - 各插件只需要负责把自己的原始音频解码成 float32 波形。
        if remainder is not None and remainder.shape[0] > 0:
            stream = np.concatenate((remainder, stream))
        idx = 0
        total = stream.shape[0]
        while total - idx >= self.chunk and self.is_request_active(textevent):
            status = "start" if first_chunk else None
            if not self.emit_audio_frame(stream[idx:idx+self.chunk], textevent, text, status):
                return first_chunk, stream[idx:]
            first_chunk = False
            idx += self.chunk
        if idx >= total:
            return first_chunk, np.array([], dtype=np.float32)
        return first_chunk, stream[idx:]

    def finalize_audio_samples(self, remainder: np.ndarray, textevent: dict, text: str, first_chunk: bool):
        # 句子结束时，把不足一个 chunk 的尾包补零送出，
        # 然后统一补一个 end 事件，避免末字被吞或生命周期缺尾。
        if remainder.shape[0] > 0 and self.is_request_active(textevent):
            padded = np.zeros(self.chunk, dtype=np.float32)
            padded[:remainder.shape[0]] = remainder
            status = "start" if first_chunk else None
            if self.emit_audio_frame(padded, textevent, text, status):
                first_chunk = False
        if self.is_request_active(textevent):
            self.emit_status_frame(textevent, text, "end")
        return first_chunk

    def flush_talk(self):
        # 清空还没处理的文本，并把状态切到暂停。
        active_request = None
        with self._request_lock:
            self._generation += 1
            self.msgqueue.queue.clear()
            self.state = State.PAUSE
            active_request = self._active_request
            self._active_request = None
        if active_request:
            self.emit_status_frame(
                active_request["textevent"],
                active_request["text"],
                "end",
                interrupted=True,
            )
        self._log_tts("flush", "", None)

    def put_msg_txt(self, msg: str, datainfo: dict = {}): 
        if len(msg) > 0:
            datainfo = dict(datainfo or {})
            datainfo["text"] = msg
            datainfo.setdefault("tts", dict(datainfo.get("tts") or {}))
            datainfo.setdefault("_tts_meta", self._build_request_meta())
            datainfo.setdefault("request_id", datainfo["_tts_meta"]["request_id"])
            self.msgqueue.put((msg, datainfo))
            self._log_tts("queued", msg, datainfo)

    def render(self, quit_event):
        # TTS 作为独立线程运行，持续消费文本队列。
        process_thread = Thread(target=self.process_tts, args=(quit_event,))
        process_thread.start()
    
    def process_tts(self, quit_event):        
        # Queueing, interruption handling and request lifecycle are unified
        # here; subclasses only implement txt_to_audio().
        while not quit_event.is_set():
            try:
                msg: tuple[str, dict] = self.msgqueue.get(block=True, timeout=1)
                self.state = State.RUNNING
            except queue.Empty:
                continue
            # 具体的文本转音频逻辑由子类实现。
            text, textevent = msg
            self._set_active_request(text, textevent)
            self._log_tts("begin", text, textevent)
            try:
                self.txt_to_audio(msg)
            except Exception:
                self._log_tts("error", text, textevent)
                raise
            finally:
                self._clear_active_request(textevent)
        self.stop_tts()
        logger.info('ttsreal thread stop')
    
    def txt_to_audio(self, msg: tuple[str, dict]):
        pass

    def stop_tts(self):
        pass
