import time
import asyncio
import numpy as np
import resampy
import soundfile as sf
import edge_tts
from io import BytesIO

from utils.logger import logger
from .base_tts import BaseTTS, State
from registry import register

@register("tts", "edgetts")
class EdgeTTS(BaseTTS):
    # EdgeTTS is the lightest provider in this repo: cloud synthesis in, local
    # decode/resample/chunking out through the shared BaseTTS pipeline.
    def txt_to_audio(self,msg:tuple[str, dict]):
        text,textevent = msg
        tts_cfg, textevent, _ = self.resolve_tts_request(textevent)
        # EdgeTTS 里 REF_FILE 被当成 voice 名称使用。
        voicename = tts_cfg.get('ref_file', self.opt.REF_FILE)
        t = time.time()
        asyncio.new_event_loop().run_until_complete(self.__main(voicename,text))
        logger.info(f'-------edge tts time:{time.time()-t:.4f}s')
        if self.input_stream.getbuffer().nbytes<=0: #edgetts err
            logger.error('edgetts err!!!!!')
            return
        
        self.input_stream.seek(0)
        stream = self.__create_bytes_stream(self.input_stream)
        first_chunk = True
        remainder = np.array([], dtype=np.float32)
        # 合成完的一整段音频再次切成 20ms 小块，统一喂给下游。
        first_chunk, remainder = self.push_audio_samples(
            stream, textevent, text, first_chunk, remainder
        )
        self.finalize_audio_samples(remainder, textevent, text, first_chunk)
        self.input_stream.seek(0)
        self.input_stream.truncate() 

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
    
    async def __main(self,voicename: str, text: str):
        # edge_tts returns compressed audio chunks asynchronously, which we
        # collect into memory before converting them into 16kHz PCM chunks.
        try:
            communicate = edge_tts.Communicate(text, voicename)

            #with open(OUTPUT_FILE, "wb") as file:
            first = True
            async for chunk in communicate.stream():
                if first:
                    first = False
                if chunk["type"] == "audio" and self.state==State.RUNNING:
                    # EdgeTTS 是流式返回字节，这里先写到内存流，再统一解码/重采样。
                    self.input_stream.write(chunk["data"])
                    #file.write(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    pass
        except Exception as e:
            logger.exception('edgetts')
