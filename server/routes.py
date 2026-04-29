###############################################################################
#  服务器路由 — 统一异常处理的 API 路由
###############################################################################

import json
import numpy as np
import asyncio
from aiohttp import web

from utils.logger import logger
from tts.voice_profile_store import VoiceProfileRegistry


# ─── 路由工具函数 ──────────────────────────────────────────────────────────

def json_ok(data=None):
    """返回成功 JSON 响应"""
    body = {"code": 0, "msg": "ok"}
    if data is not None:
        body["data"] = data
    return web.Response(
        content_type="application/json",
        text=json.dumps(body),
    )


def json_error(msg: str, code: int = -1):
    """返回错误 JSON 响应"""
    return web.Response(
        content_type="application/json",
        text=json.dumps({"code": code, "msg": str(msg)}),
    )


from server.session_manager import session_manager

def get_session(request, sessionid: str):
    """从 app 中获取 session 实例"""
    # 这里单独包一层，是为了以后你如果想切换成
    # “按平台/业务线路由到不同 session 仓库”，改动面更小。
    return session_manager.get_session(sessionid)


# ─── 路由处理函数 ──────────────────────────────────────────────────────────

async def human(request):
    """文本输入（echo/chat 模式），支持 voice/emotion 参数"""
    try:
        params: dict = await request.json()

        sessionid: str = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")

        if params.get('interrupt'):
            # 新消息到来时先打断旧播报，适合直播互动场景。
            avatar_session.flush_talk()

        datainfo = {}
        if params.get('tts'):  # tts 参数透传（voice, emotion 等）
            # Keep the route layer thin. Request-level TTS normalization
            # happens inside BaseTTS so all providers share one contract.
            # tts 子参数不会在这里解析，而是一路透传给具体 TTS 插件。
            datainfo['tts'] = params.get('tts')

        if params['type'] == 'echo':
            # echo 模式：直接朗读用户输入，不调用大模型。
            avatar_session.put_msg_txt(params['text'], datainfo)
        elif params['type'] == 'chat':
            # chat 模式：把输入交给大模型，后续边生成边播报。
            llm_response = request.app.get("llm_response")
            if llm_response:
                asyncio.get_event_loop().run_in_executor(
                    None, llm_response, params['text'], avatar_session, datainfo
                )

        return json_ok()
    except Exception as e:
        logger.exception('human route exception:')
        return json_error(str(e))


async def interrupt_talk(request):
    """打断当前说话"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        avatar_session.flush_talk()
        return json_ok()
    except Exception as e:
        logger.exception('interrupt_talk exception:')
        return json_error(str(e))


async def humanaudio(request):
    """上传音频文件"""
    try:
        form = await request.post()
        sessionid = str(form.get('sessionid', ''))
        fileobj = form["file"]
        filebytes = fileobj.file.read()

        datainfo = {}

        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        # 上传的是整段音频文件，后续会被切成 20ms 一块的 PCM 数据进入驱动链路。
        avatar_session.put_audio_file(filebytes, datainfo)
        return json_ok()
    except Exception as e:
        logger.exception('humanaudio exception:')
        return json_error(str(e))


async def set_audiotype(request):
    """设置自定义状态（动作编排）"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        # audiotype 是动作编排状态号。
        # 比如你未来可以定义：
        # 1 = 静默待机
        # 2 = 欢迎新观众
        # 3 = 礼物反馈动作
        avatar_session.set_custom_state(params['audiotype'])
        return json_ok()
    except Exception as e:
        logger.exception('set_audiotype exception:')
        return json_error(str(e))


async def record(request):
    """录制控制"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        if params['type'] == 'start_record':
            avatar_session.start_recording()
        elif params['type'] == 'end_record':
            avatar_session.stop_recording()
        return json_ok()
    except Exception as e:
        logger.exception('record exception:')
        return json_error(str(e))


async def is_speaking(request):
    """查询是否正在说话"""
    params = await request.json()
    sessionid = params.get('sessionid', '')
    avatar_session = get_session(request, sessionid)
    if avatar_session is None:
        return json_error("session not found")
    return json_ok(data=avatar_session.is_speaking())


async def list_voices(request):
    """列出当前 TTS 可用音色"""
    try:
        sessionid = request.query.get('sessionid', '0')
        # Prefer the active session's TTS instance so the frontend sees
        # the same resolved voice list that runtime is using.
        avatar_session = get_session(request, sessionid)
        if avatar_session is not None and hasattr(avatar_session, 'tts') and hasattr(avatar_session.tts, 'list_voice_profiles'):
            profiles = avatar_session.tts.list_voice_profiles()
        else:
            profiles = VoiceProfileRegistry().list_profiles("gpt-sovits")
        data = []
        for profile in profiles:
            data.append({
                "id": profile.get("id"),
                "display_name": profile.get("display_name", profile.get("id")),
                "description": profile.get("description", ""),
                "language": (profile.get("tts") or {}).get("language"),
                "preferred_tts": profile.get("preferred_tts"),
                "trained_ready": profile.get("trained_ready", False),
            })
        return json_ok(data=data)
    except Exception as e:
        logger.exception('list_voices exception:')
        return json_error(str(e))


# ─── 路由注册 ──────────────────────────────────────────────────────────────

def setup_routes(app):
    # This is the project's public control surface. New platform adapters
    # should ideally map into these routes instead of bypassing session logic.
    """注册所有路由到 aiohttp app"""
    # 这里就是项目当前所有对外业务入口的总表。
    # 快手适配时很可能会新增一层“平台 webhook -> 内部统一接口”的转换。
    app.router.add_post("/human", human)
    app.router.add_post("/humanaudio", humanaudio)
    app.router.add_post("/set_audiotype", set_audiotype)
    app.router.add_post("/record", record)
    app.router.add_post("/interrupt_talk", interrupt_talk)
    app.router.add_post("/is_speaking", is_speaking)
    app.router.add_get("/voices", list_voices)
    app.router.add_static('/', path='web')
