###############################################################################
# 閰嶇疆瑙ｆ瀽锛圕onfig锛?
#
# 杩欎釜鏂囦欢鍙仛涓€浠朵簨锛?
#   鎶婂懡浠よ鍙傛暟瑙ｆ瀽鎴?opt 瀵硅薄锛屼氦缁?app.py 鍜屽悇涓?avatar/ASR/TTS 妯″潡銆?
#
# 浣犲彲浠ユ妸瀹冪悊瑙ｆ垚 Go 鐨?config struct锛氬畾涔夆€滅郴缁熷惎鍔ㄦ椂鐨勫紑鍏斥€濓紝
# 澶у鏁板弬鏁板湪鏈嶅姟杩愯鏈熼棿鍑犱箮涓嶄細鍐嶅彉鏇淬€?
###############################################################################

import argparse
import json


def str_or_int(value):
    """灏濊瘯鎶婂瓧绗︿覆杞垚 int锛屽け璐ュ垯淇濈暀鍘熷瓧绗︿覆銆?""
    try:
        return int(value)
    except ValueError:
        return value


def parse_args():
    """瑙ｆ瀽鍛戒护琛屽弬鏁帮紝杩斿洖缁熶竴鐨勮繍琛屾椂閰嶇疆瀵硅薄銆?""
    parser = argparse.ArgumentParser(description="LiveTalking Digital Human Server")

    # 鈹€鈹€鈹€ 瀹炴椂閾捐矾鏃跺簭鍙傛暟锛坒ps / ASR context锛夆攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    # fps 鍐冲畾鈥滄瘡绉掔敾闈㈠抚鏁扳€濓紝涔熷喅瀹氶煶棰?chunk 澶у皬锛坆ase_avatar 鍐?chunk = 16000 // (fps*2)锛夈€?
    # 闊抽 chunk 閲屾瘡涓€甯ч粯璁ゆ寜 20ms 璁＄畻锛屽洜姝?fps=25 鏃?chunk=320 鏍锋湰銆?
    # l/r 鏄?ASR 宸﹀彸涓婁笅鏂囩獥鍙ｅぇ灏忥紙鎸夆€滅害20ms闊抽甯р€濅负鍗曚綅锛夛紝褰卞搷璇嗗埆寤惰繜/鍑嗙‘鎬с€?
    # m 鍦ㄥ綋鍓嶄富骞蹭腑淇濈暀浣嗘湭瀹為檯娑堣垂锛坙egacy 鍙傛暟锛屽吋瀹规棫鑴氭湰锛夈€?
    parser.add_argument('--fps', type=int, default=25,
                        help="video fps (also controls audio chunk size); current pipeline expects 25")
    parser.add_argument('-l', type=int, default=10,
                        help="left context size for ASR feature window (in ~20ms audio frames)")
    parser.add_argument('-m', type=int, default=8,
                        help="legacy reserved arg; currently unused by runtime")
    parser.add_argument('-r', type=int, default=10,
                        help="right context size for ASR feature window (in ~20ms audio frames)")

    # 鈹€鈹€鈹€ GUI 鍙傛暟锛堟殏鏃舵敞閲婏級鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    # 褰撳墠榛樿璧板墠鍚庣 HTTP/WebRTC锛屼笉闇€瑕佷粠鍛戒护琛屼紶 W/H锛涗唬鐮佷繚鐣欐槸涓轰簡鍏煎鍘嗗彶鍏ュ彛銆?
    # parser.add_argument('--W', type=int, default=450, help="GUI width")
    # parser.add_argument('--H', type=int, default=450, help="GUI height")

    # 鈹€鈹€鈹€ 鏁板瓧浜烘ā鍨嬪弬鏁帮紙涓绘ā鍨嬮€夋嫨锛夆攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    # model: avatar 鎺ㄧ悊閾捐矾
    #   - musetalk / wav2lip / ultralight / wav2lipls
    # avatar_id: 瀵瑰簲 data/avatars/<avatar_id> 涓嬬殑绱犳潗鐩綍
    # batch_size: 鎺ㄧ悊 batch锛屽€艰秺澶у悶鍚愯秺楂樸€佹樉瀛樺帇鍔涜秺楂?
    # modelres: 妯″瀷杈撳叆鍒嗚鲸鐜囷紙濡?160/192/256/384锛屽綋鍓嶉儴鍒嗛摼璺湭鐢熸晥锛?
    # modelfile: 缁?wav2lip/wav2lipls 鐩存帴鎸囧畾 ckpt 璺緞鏂囦欢鍚嶏紙濡?--modelfile my.pth锛?
    parser.add_argument('--model', type=str, default='wav2lip',
                        help="avatar model: musetalk/wav2lip/ultralight/wav2lipls")
    parser.add_argument('--avatar_id', type=str, default='wav2lip256_avatar1',
                        help="avatar id in data/avatars")
    parser.add_argument('--batch_size', type=int, default=16, help="infer batch")
    parser.add_argument('--modelres', type=int, default=192)
    parser.add_argument('--modelfile', type=str, default='')

    # 鈹€鈹€鈹€ 鑷畾涔夊姩浣滅紪鎺掆攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    # customvideo_config 鏄?JSON 鏂囦欢璺緞锛屾枃浠跺唴瀹瑰湪 BaseAvatar.__loadcustom 閲岃锛堟敮鎸侀鍏堝畾涔夊姩浣滃簭鍒楋級銆?
    parser.add_argument('--customvideo_config', type=str, default='',
                        help="custom action json")

    # 鈹€鈹€鈹€ TTS 鍙傛暟鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    # REF_FILE / REF_TEXT锛氬綋鍓嶄細璇濆弬鑰冮煶鑹插弬鏁帮紝閮ㄥ垎 TTS 瀹炵幇浼氫娇鐢ㄥ埌瀹冧滑銆?
    # 涓嶅悓 TTS 鎻掍欢浼氳В閲婃柟寮忎笉鍚岋紙EdgeTTS 鐢?voice锛実pt-sovits 閫氬父缁勫悎 text+voice锛夈€?
    parser.add_argument('--tts', type=str, default='edgetts',
                        help="tts plugin: edgetts/gpt-sovits/cosyvoice/fishtts/tencent/doubao/indextts2/azuretts/qwentts")
    parser.add_argument('--REF_FILE', type=str, default="zh-CN-YunxiaNeural",
                        help="reference audio / voice id")
    parser.add_argument('--REF_TEXT', type=str, default=None)
    parser.add_argument('--TTS_SERVER', type=str, default='http://127.0.0.1:9880')

    # 鈹€鈹€鈹€ LLM Chat 鍙傛暟鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    # 榛樿璧版湰鏈虹嫭绔?Chat 鏈嶅姟锛?
    #   D:\gemma-local\scripts\start_llama_server.ps1
    # 瀵瑰鎻愪緵 OpenAI 鍏煎鎺ュ彛 http://127.0.0.1:8020/v1/chat/completions銆?
    # 濡傛灉鍚庣画涓存椂鍒囧洖杩滅▼妯″瀷锛屽彧闇€瑕佸惎鍔ㄦ椂瑕嗙洊杩欏嚑涓弬鏁帮紝涓嶉渶瑕佹敼 llm.py銆?
    parser.add_argument('--llm_base_url', type=str, default='http://127.0.0.1:8020/v1',
                        help="OpenAI-compatible LLM base url")
    parser.add_argument('--llm_model', type=str, default='gemma-local',
                        help="OpenAI-compatible LLM model name")
    parser.add_argument('--llm_api_key', type=str, default='local-not-needed',
                        help="OpenAI-compatible LLM api key; local llama.cpp accepts any non-empty value")
    parser.add_argument(
        '--llm_system_prompt',
        type=str,
        default='浣犲湪涓烘暟瀛椾汉鐩存挱鐢熸垚鍙ｆ挱鍥炲銆傝浼樺厛鏍规嵁褰撳墠浼氳瘽鍘嗗彶鍜屽綋鍓嶇洿鎾笂涓嬫枃鍥炵瓟銆傚彧杈撳嚭鍙互鐩存帴鏈楄鐨勭畝鐭腑鏂囪瘽鏈紝涓嶈杈撳嚭鍔ㄤ綔鎻忚堪銆佹嫭鍙疯鏄庛€佽〃鎯呯鍙锋垨 Markdown銆?,
        help="base system prompt for chat replies",
    )
    parser.add_argument(
        '--llm_persona_prompt',
        type=str,
        default='浜鸿锛氫綘鏄竴涓腑鏂囩洿鎾暟瀛椾汉鍔╂墜锛岃〃杈句翰鍜屻€佷笓涓氾紝璇€熼€備腑銆?,
        help="persona prompt injected before live context and session memory",
    )
    parser.add_argument(
        '--llm_live_context',
        type=str,
        default='',
        help="current product/script/live context injected before session memory",
    )
    parser.add_argument('--llm_memory_rounds', type=int, default=10,
                        help="short-term chat memory rounds per session; set 0 to disable")
    parser.add_argument('--llm_sensitive_words_path', type=str, default='data/sensitive_words',
                        help="custom sensitive words file or directory; one word per line")
    parser.add_argument('--llm_filter_reply', type=str,
                        default='',
                        help="optional reply when user input or model output hits sensitive words; empty means ignore")

    # 鈹€鈹€鈹€ 杈撳叆杈撳嚭涓庣綉缁溾攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    # transport 鍐冲畾鏈嶅姟鍑哄彛锛?
    #   webrtc / rtcpush / rtmp / virtualcam
    # max_session 鏄細璇濅笂闄愶紱listenport 鏄?HTTP 鎺у埗闈㈢鍙ｃ€?
    parser.add_argument('--transport', type=str, default='webrtc',
                        help="output: rtcpush/webrtc/rtmp/virtualcam")
    parser.add_argument('--push_url', type=str,
                        default='http://localhost:1985/rtc/v1/whip/?app=live&stream=livestream')
    parser.add_argument('--max_session', type=int, default=1)
    parser.add_argument('--listenport', type=int, default=8010,
                        help="web listen port")

    opt = parser.parse_args()

    # 瑙ｆ瀽 customvideo_config锛氭妸 JSON 鏂囦欢鍐呭娉ㄥ叆鍒?opt.customopt锛?
    # 渚?BaseAvatar.__loadcustom 浣跨敤锛屽舰鎴愪細璇濆彲澶嶇敤鐨勨€滃姩浣滄ā鏉库€濄€?
    opt.customopt = []
    if opt.customvideo_config:
        with open(opt.customvideo_config, 'r', encoding='utf-8') as f:
            opt.customopt = json.load(f)

    return opt

