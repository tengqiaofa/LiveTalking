import time
import numpy as np
import resampy
import soundfile as sf
import requests
import threading
from io import BytesIO
from typing import Iterator

from utils.logger import logger
from .base_tts import BaseTTS, State
from registry import register

_WEIGHTS_LOCK = threading.Lock()
_ACTIVE_WEIGHTS = {
    "gpt_model": None,
    "sovits_model": None,
}

@register("tts", "gpt-sovits")
class SovitsTTS(BaseTTS):
    def _ensure_runtime_weights(self, tts_cfg: dict):
        # The shared GPT-SoVITS API can serve multiple voice profiles, so we
        # hot-swap it to the profile's latest trained weights before synthesis.
        gpt_model = tts_cfg.get("trained_gpt_model")
        sovits_model = tts_cfg.get("trained_sovits_model")
        server_url = tts_cfg.get("tts_server", self.opt.TTS_SERVER)
        if not gpt_model or not sovits_model:
            return

        with _WEIGHTS_LOCK:
            if _ACTIVE_WEIGHTS["gpt_model"] != gpt_model:
                res = requests.get(
                    f"{server_url}/set_gpt_weights",
                    params={"weights_path": gpt_model},
                    timeout=120,
                )
                res.raise_for_status()
                _ACTIVE_WEIGHTS["gpt_model"] = gpt_model
            if _ACTIVE_WEIGHTS["sovits_model"] != sovits_model:
                res = requests.get(
                    f"{server_url}/set_sovits_weights",
                    params={"weights_path": sovits_model},
                    timeout=120,
                )
                res.raise_for_status()
                _ACTIVE_WEIGHTS["sovits_model"] = sovits_model

    def txt_to_audio(self,msg:tuple[str, dict]): 
        text,textevent = msg
        tts_cfg, textevent, _ = self.resolve_tts_request(textevent)
        # GPT-SoVITS 一般依赖参考音频 + 参考文本做语音克隆。
        ref_file = tts_cfg.get('ref_file', self.opt.REF_FILE)
        ref_text = tts_cfg.get('ref_text', self.opt.REF_TEXT)
        if not self.ensure_required_tts_fields(tts_cfg, textevent, text, "ref_file", "ref_text"):
            return
        self._ensure_runtime_weights(tts_cfg)
        self.stream_tts(
            self.gpt_sovits(
                text=text,
                reffile=ref_file,
                reftext=ref_text,
                language=tts_cfg.get("language", "zh"),
                server_url=tts_cfg.get("tts_server", self.opt.TTS_SERVER),
            ),
            (text, textevent)
        )

    def gpt_sovits(self, text, reffile, reftext,language, server_url) -> Iterator[bytes]:
        # Request streaming audio so the first spoken chunk can reach the avatar
        # pipeline without waiting for the full sentence to finish synthesizing.
        start = time.perf_counter()
        req={
            'text':text,
            'text_lang':language,
            'ref_audio_path':reffile,
            'prompt_text':reftext,
            'prompt_lang':language,
            'media_type':'ogg',
            'streaming_mode':True
        }
        # req["text"] = text
        # req["text_language"] = language
        # req["character"] = character
        # req["emotion"] = emotion
        # #req["stream_chunk_size"] = stream_chunk_size  # you can reduce it to get faster response, but degrade quality
        # req["streaming_mode"] = True
        try:
            # 这里请求外部 GPT-SoVITS 服务的流式接口。
            res = requests.post(
                f"{server_url}/tts",
                json=req,
                stream=True,
            )
            end = time.perf_counter()
            logger.info(f"gpt_sovits Time to make POST: {end-start}s")

            if res.status_code != 200:
                logger.error("Error:%s", res.text)
                return
                
            first = True
        
            for chunk in res.iter_content(chunk_size=None): #12800 1280 32K*20ms*2
                logger.info('chunk len:%d',len(chunk))
                if first:
                    end = time.perf_counter()
                    logger.info(f"gpt_sovits Time to first chunk: {end-start}s")
                    first = False
                if chunk and self.state==State.RUNNING:
                    yield chunk
            #print("gpt_sovits response.elapsed:", res.elapsed)
        except Exception as e:
            logger.exception('sovits')

    def __create_bytes_stream(self,byte_stream):
        #byte_stream=BytesIO(buffer)
        stream, sample_rate = sf.read(byte_stream) # [T*sample_rate,] float64
        logger.info(f'[INFO]tts audio stream {sample_rate}: {stream.shape}')
        stream = stream.astype(np.float32)

        if stream.ndim > 1:
            logger.info(f'[WARN] audio has {stream.shape[1]} channels, only use the first.')
            stream = stream[:, 0]
    
        if sample_rate != self.sample_rate and stream.shape[0]>0:
            logger.info(f'[WARN] audio sample rate is {sample_rate}, resampling into {self.sample_rate}.')
            stream = resampy.resample(x=stream, sr_orig=sample_rate, sr_new=self.sample_rate)

        return stream

    def stream_tts(self,audio_stream,msg:tuple[str, dict]):
        text,textevent = msg
        first = True
        remainder = np.array([], dtype=np.float32)
        for chunk in audio_stream:
            if not self.is_request_active(textevent):
                # Abort old speech immediately after flush_talk() changes the
                # active generation for this TTS worker.
                break
            if chunk is not None and len(chunk)>0:
                # 每个 chunk 都是一小段音频文件片段，需要先解码成波形。
                byte_stream=BytesIO(chunk)
                stream = self.__create_bytes_stream(byte_stream)
                first, remainder = self.push_audio_samples(
                    stream, textevent, text, first, remainder
                )
        # 最后补一个 end 事件，方便前端或业务层知道本句播报完成。
        self.finalize_audio_samples(remainder, textevent, text, first)
