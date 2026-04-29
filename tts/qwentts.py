import os
import base64
import time
import threading
import numpy as np
import resampy

from utils.logger import logger
from .base_tts import BaseTTS, State
from registry import register

try:
    import dashscope
    from dashscope.audio.qwen_tts_realtime import (
        QwenTtsRealtime,
        QwenTtsRealtimeCallback,
        AudioFormat,
    )
except ImportError:
    logger.error("QwenTTS 需要安装 dashscope SDK: pip install dashscope>=1.25.11")
    raise


SRC_SR = 24000   # Qwen TTS 只支持 24kHz 输出
DST_SR = 16000   # 项目标准采样率


@register("tts", "qwentts")
class QwenTTS(BaseTTS):
    # QwenTTS keeps one long-lived WebSocket session open and commits text into
    # that session repeatedly, which reduces connection setup overhead.
    """
    阿里云通义千问实时语音合成 (Qwen TTS Realtime)
    基于 DashScope Python SDK (dashscope >= 1.25.11)
    使用 commit 模式：只建立一次 WebSocket 连接，每次合成通过 append_text + commit 触发。

    需要设置环境变量 DASHSCOPE_API_KEY。
    用法:
        python app.py --tts qwentts --REF_FILE Cherry
    其中 REF_FILE 用作音色名称 (voice)，如 Cherry / Ethan 等系统音色。
    """

    def __init__(self, opt, parent):
        super().__init__(opt, parent)

        # 这里复用通用配置字段 REF_FILE 作为 Qwen TTS 的 voice 名称。
        self.voice = opt.REF_FILE if opt.REF_FILE else 'Cherry'
        # 模型名
        self.model = getattr(opt, 'qwen_tts_model', 'qwen3-tts-flash-realtime')
        # WebSocket URL
        self.ws_url = getattr(opt, 'qwen_tts_url',
                              'wss://dashscope.aliyuncs.com/api-ws/v1/realtime')

        # 设置 DashScope API Key
        api_key = getattr(opt, 'dashscope_api_key', None) or os.environ.get('DASHSCOPE_API_KEY')
        if api_key:
            dashscope.api_key = api_key
        else:
            logger.warning("QwenTTS: DASHSCOPE_API_KEY 未设置，请设置环境变量或通过参数传入")

        # ---------- 内部状态 ----------
        # _remainder:
        #   上一次收到的音频里不足 20ms 的尾巴，下一次拼上继续发。
        # _response_event:
        #   用来等待本次 commit 模式合成结束。
        self._remainder = np.array([], dtype=np.float32)  # 上次重采样后不足一 chunk 的 16kHz 样本
        self._response_event = threading.Event()
        self._first_chunk = True          # 当前合成的一句话里的第一个音频包
        self._current_text = ''
        self._current_textevent = {}

        # ---------- 回调类 ----------
        tts_ref = self

        class _Callback(QwenTtsRealtimeCallback):
            def on_open(self) -> None:
                logger.info("QwenTTS WebSocket 连接已建立")

            def on_close(self, close_status_code, close_msg) -> None:
                logger.info(f"QwenTTS WebSocket 关闭: code={close_status_code}, msg={close_msg}")
                tts_ref._response_event.set()

            def on_event(self, response: dict) -> None:
                try:
                    event_type = response.get('type', '')

                    if event_type == 'session.created':
                        logger.info(f"QwenTTS session: {response.get('session', {}).get('id', '')}")

                    elif event_type == 'response.audio.delta':
                        audio_b64 = response.get('delta', '')
                        if audio_b64:
                            pcm_data = base64.b64decode(audio_b64)
                            tts_ref._on_audio_data(pcm_data)

                    elif event_type == 'response.done':
                        logger.info("QwenTTS response done")
                        tts_ref._flush_remainder()
                        tts_ref._response_event.set()

                    elif event_type == 'error':
                        logger.error(f"QwenTTS 错误: {response}")
                        tts_ref._response_event.set()

                except Exception as e:
                    logger.exception(f"QwenTTS 回调处理异常: {e}")

        # ---------- 建立唯一连接 ----------
        # QwenTTS 采用“长连接 + 多次 append_text/commit”的模式，
        # 不需要每次说一句都重新建 WebSocket。
        self._callback = _Callback()
        self._tts_client = QwenTtsRealtime(
            model=self.model,
            callback=self._callback,
            url=self.ws_url,
        )
        self._tts_client.connect()
        self._tts_client.update_session(
            voice=self.voice,
            response_format=AudioFormat.PCM_24000HZ_MONO_16BIT,  # Qwen TTS 只支持 24kHz 输出
            sample_rate=16000,
            mode='commit',
        )
        logger.info(f"QwenTTS 初始化完成: model={self.model}, voice={self.voice}")

    # ========================== 核心方法 ==========================

    def txt_to_audio(self, msg: tuple[str, dict]):
        # Each synthesis request resets only per-utterance state, while the
        # underlying provider session stays alive across multiple requests.
        text, textevent = msg
        t_start = time.perf_counter()

        tts_cfg, textevent, _ = self.resolve_tts_request(textevent)
        ref_file = tts_cfg.get('ref_file', self.opt.REF_FILE)

        # 每合成一句新文本前，都把上一次的流式状态清干净。
        self._remainder = np.array([], dtype=np.float32)
        self._first_chunk = True
        self._current_text = text
        self._current_textevent = textevent
        self._response_event.clear()

        try:
            # 如果本次 voice 与当前会话 voice 不一致，就重设一次连接参数。
            if ref_file != self.voice:
                logger.info(f'ref_file:{ref_file},self.voice:{self.voice}')
                self.voice=ref_file
                self._tts_client.close()
                self._tts_client.connect()
                self._tts_client.update_session(
                    voice=self.voice,
                    response_format=AudioFormat.PCM_24000HZ_MONO_16BIT,  # Qwen TTS 只支持 24kHz 输出
                    sample_rate=16000,
                    mode='commit',
                )
            self._tts_client.append_text(text)
            self._tts_client.commit()

            # 主线程只等待“本句结束”；真正的音频数据在回调里边到边处理。
            self._response_event.wait(timeout=60)

            t_end = time.perf_counter()
            logger.info(f"QwenTTS 合成完成，耗时: {t_end - t_start:.2f}s")

        except Exception as e:
            logger.exception(f"QwenTTS txt_to_audio 异常: {e}")

    # ========================== 流式音频处理（回调中调用）==========================

    def _on_audio_data(self, pcm_data: bytes):
        """收到 PCM 24kHz 16bit mono 音频，一次性 resample 到 16kHz 后分块推送"""
        if not self.is_request_active(self._current_textevent):
            self._remainder = np.array([], dtype=np.float32)
            return

        # DashScope 返回的是 PCM 24kHz，需要标准化成项目统一的 16kHz。
        samples_16k = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / 32768.0
        # 按项目统一节拍 20ms 一块往下游推，尾包留给下一次拼接。
        self._first_chunk, self._remainder = self.push_audio_samples(
            samples_16k, self._current_textevent, self._current_text, self._first_chunk, self._remainder
        )

    def _flush_remainder(self):
        """合成完毕，推送剩余样本并发送 end 事件"""
        if not self.is_request_active(self._current_textevent):
            self._remainder = np.array([], dtype=np.float32)
            return
        self._first_chunk = self.finalize_audio_samples(
            self._remainder, self._current_textevent, self._current_text, self._first_chunk
        )
        self._remainder = np.array([], dtype=np.float32)

    def stop_tts(self):
        self._tts_client.close()
        logger.info("QwenTTS 已关闭")
