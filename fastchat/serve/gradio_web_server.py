"""
The gradio demo server for chatting with a single model.
"""

import argparse
from collections import defaultdict
import datetime
import hashlib
import json
import os
import random
import time
import uuid
from typing import List, Dict, Tuple

import gradio as gr
import requests

# 导入文档处理相关库
try:
    import PyPDF2
    from docx import Document
    import markdown
    DOCUMENT_PROCESSING_AVAILABLE = True
except ImportError as e:
    print(f"Document processing unavailable: {e}")
    DOCUMENT_PROCESSING_AVAILABLE = False

# 添加性能监控相关导入
try:
    import psutil
    import pandas as pd
    from plotly import graph_objects as go
    PERFORMANCE_MONITOR_AVAILABLE = True
except ImportError as e:
    print(f"Performance monitor unavailable: {e}")
    PERFORMANCE_MONITOR_AVAILABLE = False

# 全局变量存储历史任务记录
history_records = []

# 性能监控数据
performance_data = {
    'cpu': [],
    'memory': [],
    'disk': [],
    'timestamp': []
}

from fastchat.constants import (
    LOGDIR,
    WORKER_API_TIMEOUT,
    ErrorCode,
    MODERATION_MSG,
    CONVERSATION_LIMIT_MSG,
    RATE_LIMIT_MSG,
    SERVER_ERROR_MSG,
    INPUT_CHAR_LEN_LIMIT,
    CONVERSATION_TURN_LIMIT,
    SESSION_EXPIRATION_TIME,
    SURVEY_LINK,
)
from fastchat.model.model_adapter import (
    get_conversation_template,
)
from fastchat.model.model_registry import get_model_info, model_info
from fastchat.serve.api_provider import get_api_provider_stream_iter
from fastchat.serve.gradio_global_state import Context
from fastchat.serve.remote_logger import get_remote_logger
from fastchat.utils import (
    build_logger,
    get_window_url_params_js,
    get_window_url_params_with_tos_js,
    moderation_filter,
    parse_gradio_auth_creds,
    load_image,
)

logger = build_logger("gradio_web_server", "gradio_web_server.log")

headers = {"User-Agent": "FastChat Client"}

no_change_btn = gr.Button()
enable_btn = gr.Button(interactive=True, visible=True)
disable_btn = gr.Button(interactive=False)
invisible_btn = gr.Button(interactive=False, visible=False)
enable_text = gr.Textbox(
    interactive=True, visible=True, placeholder="👉 Enter your prompt and press ENTER"
)
disable_text = gr.Textbox(
    interactive=False,
    visible=True,
    placeholder='Press "🎲 New Round" to start over👇 (Note: Your vote shapes the leaderboard, please vote RESPONSIBLY!)',
)

controller_url = None
enable_moderation = False
use_remote_storage = False

acknowledgment_md = """
### Terms of Service

Users are required to agree to the following terms before using the service:

The service is a research preview. It only provides limited safety measures and may generate offensive content.
It must not be used for any illegal, harmful, violent, racist, or sexual purposes.
Please do not upload any private information.
The service collects user dialogue data, including both text and images, and reserves the right to distribute it under a Creative Commons Attribution (CC-BY) or a similar license.

#### Please report any bug or issue to our [Discord](https://discord.gg/6GXcFg3TH8)/arena-feedback.

### Acknowledgment
We thank [UC Berkeley SkyLab](https://sky.cs.berkeley.edu/), [Kaggle](https://www.kaggle.com/), [MBZUAI](https://mbzuai.ac.ae/), [a16z](https://www.a16z.com/), [Together AI](https://www.together.ai/), [Hyperbolic](https://hyperbolic.xyz/), [RunPod](https://runpod.io), [Anyscale](https://www.anyscale.com/), [HuggingFace](https://huggingface.co/) for their generous [sponsorship](https://lmsys.org/donations/).

<div class="sponsor-image-about">
    <img src="https://storage.googleapis.com/public-arena-asset/skylab.png" alt="SkyLab">
    <img src="https://storage.googleapis.com/public-arena-asset/kaggle.png" alt="Kaggle">
    <img src="https://storage.googleapis.com/public-arena-asset/mbzuai.jpeg" alt="MBZUAI">
    <img src="https://storage.googleapis.com/public-arena-asset/a16z.jpeg" alt="a16z">
    <img src="https://storage.googleapis.com/public-arena-asset/together.png" alt="Together AI">
    <img src="https://storage.googleapis.com/public-arena-asset/hyperbolic_logo.png" alt="Hyperbolic">
    <img src="https://storage.googleapis.com/public-arena-asset/runpod-logo.jpg" alt="RunPod">
    <img src="https://storage.googleapis.com/public-arena-asset/anyscale.png" alt="AnyScale">
    <img src="https://storage.googleapis.com/public-arena-asset/huggingface.png" alt="HuggingFace">
</div>
"""

# JSON file format of API-based models:
# {
#   "gpt-3.5-turbo": {
#     "model_name": "gpt-3.5-turbo",
#     "api_type": "openai",
#     "api_base": "https://api.openai.com/v1",
#     "api_key": "sk-******",
#     "anony_only": false
#   }
# }
#
#  - "api_type" can be one of the following: openai, anthropic, gemini, or mistral. For custom APIs, add a new type and implement it accordingly.
#  - "anony_only" indicates whether to display this model in anonymous mode only.

api_endpoint_info = {}


class State:
    def __init__(self, model_name, is_vision=False):
        self.conv = get_conversation_template(model_name)
        self.conv_id = uuid.uuid4().hex
        self.skip_next = False
        self.model_name = model_name
        self.oai_thread_id = None
        self.is_vision = is_vision
        self.ans_models = []
        self.router_outputs = []

        # NOTE(chris): This could be sort of a hack since it assumes the user only uploads one image. If they can upload multiple, we should store a list of image hashes.
        self.has_csam_image = False

        self.regen_support = True
        if "browsing" in model_name:
            self.regen_support = False
        self.init_system_prompt(self.conv, is_vision)
        
        # 自定义系统提示词和用户身份
        self.custom_system_prompt = None
        self.custom_user_identity = None
        
        # 存储上传的文档内容
        self.documents = []

    def update_ans_models(self, ans: str) -> None:
        self.ans_models.append(ans)

    def update_router_outputs(self, outputs: Dict[str, float]) -> None:
        self.router_outputs.append(outputs)

    def init_system_prompt(self, conv, is_vision):
        system_prompt = conv.get_system_message(is_vision)
        if len(system_prompt) == 0:
            return
        current_date = datetime.datetime.now().strftime("%Y-%m-%d")
        system_prompt = system_prompt.replace("{{currentDateTime}}", current_date)

        current_date_v2 = datetime.datetime.now().strftime("%d %b %Y")
        system_prompt = system_prompt.replace("{{currentDateTimev2}}", current_date_v2)

        current_date_v3 = datetime.datetime.now().strftime("%B %Y")
        system_prompt = system_prompt.replace("{{currentDateTimev3}}", current_date_v3)
        
        # 如果有自定义系统提示词，使用自定义的
        if self.custom_system_prompt:
            system_prompt = self.custom_system_prompt
            
        conv.set_system_message(system_prompt)

    def to_gradio_chatbot(self):
        return self.conv.to_gradio_chatbot()

    def dict(self):
        base = self.conv.dict()
        base.update(
            {
                "conv_id": self.conv_id,
                "model_name": self.model_name,
            }
        )

        if self.ans_models:
            base.update(
                {
                    "ans_models": self.ans_models,
                }
            )

        if self.router_outputs:
            base.update(
                {
                    "router_outputs": self.router_outputs,
                }
            )

        if self.is_vision:
            base.update({"has_csam_image": self.has_csam_image})
        return base


def set_global_vars(
    controller_url_,
    enable_moderation_,
    use_remote_storage_,
):
    global controller_url, enable_moderation, use_remote_storage
    controller_url = controller_url_
    enable_moderation = enable_moderation_
    use_remote_storage = use_remote_storage_


def get_conv_log_filename(is_vision=False, has_csam_image=False):
    t = datetime.datetime.now()
    conv_log_filename = f"{t.year}-{t.month:02d}-{t.day:02d}-conv.json"
    if is_vision and not has_csam_image:
        name = os.path.join(LOGDIR, f"vision-tmp-{conv_log_filename}")
    elif is_vision and has_csam_image:
        name = os.path.join(LOGDIR, f"vision-csam-{conv_log_filename}")
    else:
        name = os.path.join(LOGDIR, conv_log_filename)

    return name


def get_model_list(controller_url, register_api_endpoint_file, vision_arena):
    global api_endpoint_info

    # Add models from the controller
    if controller_url:
        ret = requests.post(controller_url + "/refresh_all_workers")
        assert ret.status_code == 200

        if vision_arena:
            ret = requests.post(controller_url + "/list_multimodal_models")
            models = ret.json()["models"]
        else:
            ret = requests.post(controller_url + "/list_language_models")
            models = ret.json()["models"]
    else:
        models = []

    # Add models from the API providers
    if register_api_endpoint_file:
        api_endpoint_info = json.load(open(register_api_endpoint_file))
        for mdl, mdl_dict in api_endpoint_info.items():
            mdl_vision = mdl_dict.get("vision-arena", False)
            mdl_text = mdl_dict.get("text-arena", True)
            if vision_arena and mdl_vision:
                models.append(mdl)
            if not vision_arena and mdl_text:
                models.append(mdl)

    # Remove anonymous models
    models = list(set(models))
    visible_models = models.copy()
    for mdl in models:
        if mdl not in api_endpoint_info:
            continue
        mdl_dict = api_endpoint_info[mdl]
        if mdl_dict["anony_only"]:
            visible_models.remove(mdl)

    # Sort models and add descriptions
    priority = {k: f"___{i:03d}" for i, k in enumerate(model_info)}
    models.sort(key=lambda x: priority.get(x, x))
    visible_models.sort(key=lambda x: priority.get(x, x))
    logger.info(f"All models: {models}")
    logger.info(f"Visible models: {visible_models}")
    return visible_models, models


def load_demo_single(context: Context, query_params):
    # default to text models
    models = context.text_models

    selected_model = models[0] if len(models) > 0 else ""
    if "model" in query_params:
        model = query_params["model"]
        if model in models:
            selected_model = model

    all_models = context.models

    dropdown_update = gr.Dropdown(
        choices=all_models, value=selected_model, visible=True
    )
    state = None
    return [state, dropdown_update]


def load_demo(url_params, request: gr.Request):
    global models

    ip = get_ip(request)
    logger.info(f"load_demo. ip: {ip}. params: {url_params}")

    if args.model_list_mode == "reload":
        models, all_models = get_model_list(
            controller_url, args.register_api_endpoint_file, vision_arena=False
        )

    return load_demo_single(models, url_params)


def vote_last_response(state, vote_type, model_selector, request: gr.Request):
    filename = get_conv_log_filename()
    if "llava" in model_selector:
        filename = filename.replace("2024", "vision-tmp-2024")

    with open(filename, "a") as fout:
        data = {
            "tstamp": round(time.time(), 4),
            "type": vote_type,
            "model": model_selector,
            "state": state.dict(),
            "ip": get_ip(request),
        }
        fout.write(json.dumps(data) + "\n")
    get_remote_logger().log(data)


def upvote_last_response(state, model_selector, request: gr.Request):
    ip = get_ip(request)
    logger.info(f"upvote. ip: {ip}")
    vote_last_response(state, "upvote", model_selector, request)
    return ("",) + (disable_btn,) * 3


def downvote_last_response(state, model_selector, request: gr.Request):
    ip = get_ip(request)
    logger.info(f"downvote. ip: {ip}")
    vote_last_response(state, "downvote", model_selector, request)
    return ("",) + (disable_btn,) * 3


def flag_last_response(state, model_selector, request: gr.Request):
    ip = get_ip(request)
    logger.info(f"flag. ip: {ip}")
    vote_last_response(state, "flag", model_selector, request)
    return ("",) + (disable_btn,) * 3


def regenerate(state, request: gr.Request):
    ip = get_ip(request)
    logger.info(f"regenerate. ip: {ip}")
    if not state.regen_support:
        state.skip_next = True
        return (state, state.to_gradio_chatbot(), "", None) + (no_change_btn,) * 5
    state.conv.update_last_message(None)
    return (state, state.to_gradio_chatbot(), "") + (disable_btn,) * 5


def clear_history(request: gr.Request):
    ip = get_ip(request)
    logger.info(f"clear_history. ip: {ip}")
    state = None
    return (state, [], "") + (disable_btn,) * 5


def get_ip(request: gr.Request):
    if "cf-connecting-ip" in request.headers:
        ip = request.headers["cf-connecting-ip"]
    elif "x-forwarded-for" in request.headers:
        ip = request.headers["x-forwarded-for"]
        if "," in ip:
            ip = ip.split(",")[0]
    else:
        ip = request.client.host
    return ip


def read_file_content(file_path):
    """读取不同类型文件的内容"""
    if not DOCUMENT_PROCESSING_AVAILABLE:
        return "文档处理功能不可用，请安装必要的依赖库: python-docx, PyPDF2, markdown"
        
    file_ext = os.path.splitext(file_path)[1].lower()
    content = ""
    
    try:
        if file_ext == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        elif file_ext == ".pdf":
            with open(file_path, "rb") as f:
                pdf_reader = PyPDF2.PdfReader(f)
                for page in pdf_reader.pages:
                    content += page.extract_text() or ""
        elif file_ext == ".docx":
            doc = Document(file_path)
            for para in doc.paragraphs:
                content += para.text + "\n"
        elif file_ext == ".md":
            with open(file_path, "r", encoding="utf-8") as f:
                md_content = f.read()
                # 将markdown转换为纯文本
                html = markdown.markdown(md_content)
                # 简单的HTML转纯文本
                from html.parser import HTMLParser
                
                class PlainTextParser(HTMLParser):
                    def __init__(self):
                        super().__init__()
                        self.text = []
                    
                    def handle_data(self, data):
                        self.text.append(data)
                    
                    def get_text(self):
                        return "".join(self.text)
                
                parser = PlainTextParser()
                parser.feed(html)
                content = parser.get_text()
        else:
            content = f"不支持的文件类型: {file_ext}"
    except Exception as e:
        content = f"读取文件失败: {e}"
    
    return content


def process_uploaded_files(state, files, request: gr.Request):
    """处理上传的文件"""
    ip = get_ip(request)
    logger.info(f"process_uploaded_files. ip: {ip}. files: {[f.name for f in files]}")
    
    if state is None:
        return None, "请先选择一个模型"
        
    if not files:
        return state, "未上传任何文件"
        
    for file in files:
        # 读取文件内容
        content = read_file_content(file.name)
        
        # 存储文档信息
        state.documents.append({
            "filename": file.name,
            "content": content[:10000]  # 限制最大内容长度，避免过大
        })
    
    return state, f"成功上传 {len(files)} 个文件"


def clear_documents(state, request: gr.Request):
    """清除已上传的文档"""
    ip = get_ip(request)
    logger.info(f"clear_documents. ip: {ip}")
    
    if state is None:
        return None, ""
        
    state.documents = []
    return state, "已清除所有文档"


def add_text(state, model_selector, text, system_prompt, user_identity, request: gr.Request):
    ip = get_ip(request)
    logger.info(f"add_text. ip: {ip}. len: {len(text)}")

    if state is None:
        state = State(model_selector)
    
    # 更新自定义系统提示词和用户身份
    if system_prompt:
        state.custom_system_prompt = system_prompt
    if user_identity:
        state.custom_user_identity = user_identity
    
    # 重新初始化系统提示词
    state.init_system_prompt(state.conv, state.is_vision)
    
    # 更新用户角色名称
    if state.custom_user_identity and len(state.conv.roles) > 0:
        state.conv.roles[0] = state.custom_user_identity

    if len(text) <= 0:
        state.skip_next = True
        return (state, state.to_gradio_chatbot(), "", None) + (no_change_btn,) * 5

    # 如果有上传的文档，将文档内容添加到提示中
    if state.documents:
        doc_content = "\n\n参考文档:\n"
        for doc in state.documents:
            doc_content += f"\n{doc['filename']}:\n{doc['content']}\n"
        
        # 限制总提示长度
        max_prompt_len = INPUT_CHAR_LEN_LIMIT * 2  # 适当增加限制
        if len(text) + len(doc_content) > max_prompt_len:
            # 如果超过限制，只保留最新的文档
            remaining_len = max_prompt_len - len(text)
            doc_content = "\n\n参考文档:\n"
            for doc in reversed(state.documents):
                if len(doc_content) + len(doc['filename']) + len(doc['content']) + 5 < remaining_len:
                    doc_content = f"\n{doc['filename']}:\n{doc['content']}\n" + doc_content
                else:
                    break
        
        text = doc_content + "\n\n用户问题: " + text

    all_conv_text = state.conv.get_prompt()
    all_conv_text = all_conv_text[-2000:] + "\nuser: " + text
    flagged = moderation_filter(all_conv_text, [state.model_name])
    # flagged = moderation_filter(text, [state.model_name])
    if flagged:
        logger.info(f"violate moderation. ip: {ip}. text: {text}")
        # overwrite the original text
        text = MODERATION_MSG

    if (len(state.conv.messages) - state.conv.offset) // 2 >= CONVERSATION_TURN_LIMIT:
        logger.info(f"conversation turn limit. ip: {ip}. text: {text}")
        state.skip_next = True
        return (state, state.to_gradio_chatbot(), CONVERSATION_LIMIT_MSG, None) + (
            no_change_btn,
        ) * 5

    text = text[:INPUT_CHAR_LEN_LIMIT]  # Hard cut-off
    state.conv.append_message(state.conv.roles[0], text)
    state.conv.append_message(state.conv.roles[1], None)
    return (state, state.to_gradio_chatbot(), "") + (disable_btn,) * 5


def model_worker_stream_iter(
    conv,
    model_name,
    worker_addr,
    prompt,
    temperature,
    repetition_penalty,
    top_p,
    max_new_tokens,
    images,
    top_k=50,
    presence_penalty=0.0,
    frequency_penalty=0.0,
    stop_sequences=None,
):
    # Make requests
    gen_params = {
        "model": model_name,
        "prompt": prompt,
        "temperature": temperature,
        "repetition_penalty": repetition_penalty,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens,
        "stop": conv.stop_str,
        "stop_token_ids": conv.stop_token_ids,
        "echo": False,
    }
    
    # 添加高级参数
    if top_k is not None:
        gen_params["top_k"] = top_k
    if presence_penalty is not None:
        gen_params["presence_penalty"] = presence_penalty
    if frequency_penalty is not None:
        gen_params["frequency_penalty"] = frequency_penalty
    if stop_sequences:
        gen_params["stop"] = list(set(conv.stop_str + stop_sequences.split(',')))

    logger.info(f"==== request ====\n{gen_params}")

    if len(images) > 0:
        gen_params["images"] = images

    # Stream output
    response = requests.post(
        worker_addr + "/worker_generate_stream",
        headers=headers,
        json=gen_params,
        stream=True,
        timeout=WORKER_API_TIMEOUT,
    )
    for chunk in response.iter_lines(decode_unicode=False, delimiter=b"\0"):
        if chunk:
            data = json.loads(chunk.decode())
            yield data


def is_limit_reached(model_name, ip):
    monitor_url = "http://localhost:9090"
    try:
        ret = requests.get(
            f"{monitor_url}/is_limit_reached?model={model_name}&user_id={ip}", timeout=1
        )
        obj = ret.json()
        return obj
    except Exception as e:
        logger.info(f"monitor error: {e}")
        return None


def record_history(state, temperature, top_p, max_new_tokens, start_time, end_time, status, output_len):
    """记录历史推理任务"""
    record = {
        'id': uuid.uuid4().hex,
        'model': state.model_name,
        'temperature': temperature,
        'top_p': top_p,
        'max_new_tokens': max_new_tokens,
        'start_time': start_time.strftime('%Y-%m-%d %H:%M:%S'),
        'end_time': end_time.strftime('%Y-%m-%d %H:%M:%S'),
        'duration': round((end_time - start_time).total_seconds(), 2),
        'status': status,
        'output_length': output_len
    }
    history_records.append(record)
    # 限制历史记录数量
    if len(history_records) > 100:
        history_records.pop(0)


def update_performance_data():
    """更新性能监控数据"""
    if not PERFORMANCE_MONITOR_AVAILABLE:
        return
    
    cpu_percent = psutil.cpu_percent(interval=0.1)
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage('/')
    timestamp = datetime.datetime.now()
    
    performance_data['cpu'].append(cpu_percent)
    performance_data['memory'].append(memory.percent)
    performance_data['disk'].append(disk.percent)
    performance_data['timestamp'].append(timestamp)
    
    # 限制数据点数量
    if len(performance_data['cpu']) > 60:
        for key in performance_data:
            performance_data[key].pop(0)


def get_performance_figures() -> Tuple[go.Figure, go.Figure, go.Figure]:
    """获取性能监控图表"""
    if not PERFORMANCE_MONITOR_AVAILABLE or not performance_data['timestamp']:
        # 创建空图表
        empty_fig = go.Figure()
        empty_fig.update_layout(title='性能监控不可用', xaxis_title='时间', yaxis_title='百分比')
        return empty_fig, empty_fig, empty_fig
    
    # CPU使用率图表
    cpu_fig = go.Figure()
    cpu_fig.add_trace(go.Scatter(x=performance_data['timestamp'], y=performance_data['cpu'], name='CPU使用率'))
    cpu_fig.update_layout(title='CPU使用率监控', xaxis_title='时间', yaxis_title='使用率(%)', yaxis_range=[0, 100])
    
    # 内存使用率图表
    memory_fig = go.Figure()
    memory_fig.add_trace(go.Scatter(x=performance_data['timestamp'], y=performance_data['memory'], name='内存使用率'))
    memory_fig.update_layout(title='内存使用率监控', xaxis_title='时间', yaxis_title='使用率(%)', yaxis_range=[0, 100])
    
    # 磁盘使用率图表
    disk_fig = go.Figure()
    disk_fig.add_trace(go.Scatter(x=performance_data['timestamp'], y=performance_data['disk'], name='磁盘使用率'))
    disk_fig.update_layout(title='磁盘使用率监控', xaxis_title='时间', yaxis_title='使用率(%)', yaxis_range=[0, 100])
    
    return cpu_fig, memory_fig, disk_fig


def bot_response(
    state: State,
    temperature,
    top_p,
    max_new_tokens,
    request: gr.Request,
    apply_rate_limit=True,
    use_recommended_config=False,
    repetition_penalty=1.0,
    top_k=50,
    presence_penalty=0.0,
    frequency_penalty=0.0,
    stop_sequences=None,
):
    ip = get_ip(request)
    logger.info(f"bot_response. ip: {ip}")
    start_time = datetime.datetime.now()
    start_tstamp = time.time()
    temperature = float(temperature)
    top_p = float(top_p)
    max_new_tokens = int(max_new_tokens)
    repetition_penalty = float(repetition_penalty)
    top_k = int(top_k)
    presence_penalty = float(presence_penalty)
    frequency_penalty = float(frequency_penalty)
    
    # 更新性能监控数据
    update_performance_data()

    if state.skip_next:
        # This generate call is skipped due to invalid inputs
        state.skip_next = False
        yield (state, state.to_gradio_chatbot()) + (no_change_btn,) * 5
        return

    if apply_rate_limit:
        ret = is_limit_reached(state.model_name, ip)
        if ret is not None and ret["is_limit_reached"]:
            error_msg = RATE_LIMIT_MSG + "\n\n" + ret["reason"]
            logger.info(f"rate limit reached. ip: {ip}. error_msg: {ret['reason']}")
            state.conv.update_last_message(error_msg)
            yield (state, state.to_gradio_chatbot()) + (no_change_btn,) * 5
            return

    conv, model_name = state.conv, state.model_name
    model_api_dict = (
        api_endpoint_info[model_name] if model_name in api_endpoint_info else None
    )
    images = conv.get_images()

    if model_api_dict is None:
        # Query worker address
        ret = requests.post(
            controller_url + "/get_worker_address", json={"model": model_name}
        )
        worker_addr = ret.json()["address"]
        logger.info(f"model_name: {model_name}, worker_addr: {worker_addr}")

        # No available worker
        if worker_addr == "":
            conv.update_last_message(SERVER_ERROR_MSG)
            yield (
                state,
                state.to_gradio_chatbot(),
                disable_btn,
                disable_btn,
                disable_btn,
                enable_btn,
                enable_btn,
            )
            return

        # Construct prompt.
        # We need to call it here, so it will not be affected by "▌".
        prompt = conv.get_prompt()
        # Set repetition_penalty
        if "t5" in model_name:
            repetition_penalty = 1.2
        else:
            repetition_penalty = 1.0

        stream_iter = model_worker_stream_iter(
            conv,
            model_name,
            worker_addr,
            prompt,
            temperature,
            repetition_penalty,
            top_p,
            max_new_tokens,
            images,
            top_k=top_k,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            stop_sequences=stop_sequences,
        )
    else:
        # Remove system prompt for API-based models unless specified
        custom_system_prompt = model_api_dict.get("custom_system_prompt", False)
        if not custom_system_prompt:
            conv.set_system_message("")

        extra_body = None

        if use_recommended_config:
            recommended_config = model_api_dict.get("recommended_config", None)
            if recommended_config is not None:
                temperature = recommended_config.get("temperature", temperature)
                top_p = recommended_config.get("top_p", top_p)
                max_new_tokens = recommended_config.get(
                    "max_new_tokens", max_new_tokens
                )
                extra_body = recommended_config.get("extra_body", None)

        stream_iter = get_api_provider_stream_iter(
            conv,
            model_name,
            model_api_dict,
            temperature,
            top_p,
            max_new_tokens,
            state,
            extra_body=extra_body,
        )

    html_code = ' <span class="cursor"></span> '

    # conv.update_last_message("▌")
    conv.update_last_message(html_code)
    yield (state, state.to_gradio_chatbot()) + (disable_btn,) * 5

    try:
        data = {"text": ""}
        for i, data in enumerate(stream_iter):
            # Change for P2L:
            if i == 0:
                if "ans_model" in data:
                    ans_model = data.get("ans_model")

                    state.update_ans_models(ans_model)

                if "router_outputs" in data:
                    router_outputs = data.get("router_outputs")

                    state.update_router_outputs(router_outputs)

            if data["error_code"] == 0:
                output = data["text"].strip()
                conv.update_last_message(output + "▌")
                # conv.update_last_message(output + html_code)
                yield (state, state.to_gradio_chatbot()) + (disable_btn,) * 5
            else:
                output = data["text"] + f"\n\n(error_code: {data['error_code']})"
                conv.update_last_message(output)
                yield (state, state.to_gradio_chatbot()) + (
                    disable_btn,
                    disable_btn,
                    disable_btn,
                    enable_btn,
                    enable_btn,
                )
                return
        output = data["text"].strip()
        conv.update_last_message(output)
        yield (state, state.to_gradio_chatbot()) + (enable_btn,) * 5
    except requests.exceptions.RequestException as e:
        finish_time = datetime.datetime.now()
        conv.update_last_message(
            f"{SERVER_ERROR_MSG}\n\n"
            f"(error_code: {ErrorCode.GRADIO_REQUEST_ERROR}, {e})"
        )
        yield (state, state.to_gradio_chatbot()) + (
            disable_btn,
            disable_btn,
            disable_btn,
            enable_btn,
            enable_btn,
        )
        # 记录失败的任务
        record_history(state, temperature, top_p, max_new_tokens, start_time, finish_time, f'失败: {e}', 0)
        return
    except Exception as e:
        finish_time = datetime.datetime.now()
        conv.update_last_message(
            f"{SERVER_ERROR_MSG}\n\n"
            f"(error_code: {ErrorCode.GRADIO_STREAM_UNKNOWN_ERROR}, {e})"
        )
        yield (state, state.to_gradio_chatbot()) + (
            disable_btn,
            disable_btn,
            disable_btn,
            enable_btn,
            enable_btn,
        )
        # 记录失败的任务
        record_history(state, temperature, top_p, max_new_tokens, start_time, finish_time, f'失败: {e}', 0)
        return

    finish_time = datetime.datetime.now()
    finish_tstamp = time.time()
    logger.info(f"{output}")
    
    # 记录历史任务
    record_history(state, temperature, top_p, max_new_tokens, start_time, finish_time, '成功', len(output))
    
    # 更新性能监控数据
    update_performance_data()

    conv.save_new_images(
        has_csam_images=state.has_csam_image, use_remote_storage=use_remote_storage
    )

    filename = get_conv_log_filename(
        is_vision=state.is_vision, has_csam_image=state.has_csam_image
    )

    with open(filename, "a") as fout:
        data = {
            "tstamp": round(finish_tstamp, 4),
            "type": "chat",
            "model": model_name,
            "gen_params": {
                "temperature": temperature,
                "top_p": top_p,
                "max_new_tokens": max_new_tokens,
            },
            "start": round(start_tstamp, 4),
            "finish": round(finish_tstamp, 4),
            "state": state.dict(),
            "ip": get_ip(request),
        }
        fout.write(json.dumps(data) + "\n")
    get_remote_logger().log(data)


block_css = """
.prose {
    font-size: 105% !important;
}

#arena_leaderboard_dataframe table {
    font-size: 105%;
}
#full_leaderboard_dataframe table {
    font-size: 105%;
}

.tab-nav button {
    font-size: 18px;
}

.chatbot h1 {
    font-size: 130%;
}
.chatbot h2 {
    font-size: 120%;
}
.chatbot h3 {
    font-size: 110%;
}

#chatbot .prose {
    font-size: 90% !important;
}

.sponsor-image-about img {
    margin: 0 20px;
    margin-top: 20px;
    height: 40px;
    max-height: 100%;
    width: auto;
    float: left;
}

.cursor {
    display: inline-block;
    width: 7px;
    height: 1em;
    background-color: black;
    vertical-align: middle;
    animation: blink 1s infinite;
}

.dark .cursor {
    display: inline-block;
    width: 7px;
    height: 1em;
    background-color: white;
    vertical-align: middle;
    animation: blink 1s infinite;
}

@keyframes blink {
    0%, 50% { opacity: 1; }
    50.1%, 100% { opacity: 0; }
}

.app {
  max-width: 100% !important;
  padding-left: 5% !important;
  padding-right: 5% !important;
}

a {
    color: #1976D2; /* Your current link color, a shade of blue */
    text-decoration: none; /* Removes underline from links */
}
a:hover {
    color: #63A4FF; /* This can be any color you choose for hover */
    text-decoration: underline; /* Adds underline on hover */
}

.block {
  overflow-y: hidden !important;
}

.visualizer {
    overflow: hidden;
    height: 60vw;
    border: 1px solid lightgrey; 
    border-radius: 10px;
}

@media screen and (max-width: 769px) {
    .visualizer {
        height: 180vw;
        overflow-y: scroll;
        width: 100%;
        overflow-x: hidden;
    }
}
"""


# block_css = """
# #notice_markdown .prose {
#     font-size: 110% !important;
# }
# #notice_markdown th {
#     display: none;
# }
# #notice_markdown td {
#     padding-top: 6px;
#     padding-bottom: 6px;
# }
# #arena_leaderboard_dataframe table {
#     font-size: 110%;
# }
# #full_leaderboard_dataframe table {
#     font-size: 110%;
# }
# #model_description_markdown {
#     font-size: 110% !important;
# }
# #leaderboard_markdown .prose {
#     font-size: 110% !important;
# }
# #leaderboard_markdown td {
#     padding-top: 6px;
#     padding-bottom: 6px;
# }
# #leaderboard_dataframe td {
#     line-height: 0.1em;
# }
# #about_markdown .prose {
#     font-size: 110% !important;
# }
# #ack_markdown .prose {
#     font-size: 110% !important;
# }
# #chatbot .prose {
#     font-size: 105% !important;
# }
# .sponsor-image-about img {
#     margin: 0 20px;
#     margin-top: 20px;
#     height: 40px;
#     max-height: 100%;
#     width: auto;
#     float: left;
# }

# body {
#     --body-text-size: 14px;
# }

# .chatbot h1, h2, h3 {
#     margin-top: 8px; /* Adjust the value as needed */
#     margin-bottom: 0px; /* Adjust the value as needed */
#     padding-bottom: 0px;
# }

# .chatbot h1 {
#     font-size: 130%;
# }
# .chatbot h2 {
#     font-size: 120%;
# }
# .chatbot h3 {
#     font-size: 110%;
# }
# .chatbot p:not(:first-child) {
#     margin-top: 8px;
# }

# .typing {
#     display: inline-block;
# }

# """


def get_model_description_md(models):
    model_description_md = """
| | | |
| ---- | ---- | ---- |
"""
    ct = 0
    visited = set()
    for i, name in enumerate(models):
        minfo = get_model_info(name)
        if minfo.simple_name in visited:
            continue
        visited.add(minfo.simple_name)
        one_model_md = f"[{minfo.simple_name}]({minfo.link}): {minfo.description}"

        if ct % 3 == 0:
            model_description_md += "|"
        model_description_md += f" {one_model_md} |"
        if ct % 3 == 2:
            model_description_md += "\n"
        ct += 1
    return model_description_md


def build_about():
    about_markdown = """
# About Us
Chatbot Arena ([lmarena.ai](https://lmarena.ai)) is an open-source platform for evaluating AI through human preference, developed by researchers at UC Berkeley [SkyLab](https://sky.cs.berkeley.edu/) and [LMSYS](https://lmsys.org). We open-source the [FastChat](https://github.com/lm-sys/FastChat) project at GitHub and release open datasets. We always welcome contributions from the community. If you're interested in getting involved, we'd love to hear from you!

## Open-source contributors
- Leads: [Wei-Lin Chiang](https://infwinston.github.io/), [Anastasios Angelopoulos](https://people.eecs.berkeley.edu/~angelopoulos/)
- Contributors: [Lianmin Zheng](https://lmzheng.net/), [Ying Sheng](https://sites.google.com/view/yingsheng/home), [Lisa Dunlap](https://www.lisabdunlap.com/), [Christopher Chou](https://www.linkedin.com/in/chrisychou), [Tianle Li](https://codingwithtim.github.io/), [Evan Frick](https://efrick2002.github.io/), [Dacheng Li](https://dachengli1.github.io/), [Siyuan Zhuang](https://www.linkedin.com/in/siyuanzhuang)
- Advisors: [Ion Stoica](http://people.eecs.berkeley.edu/~istoica/), [Joseph E. Gonzalez](https://people.eecs.berkeley.edu/~jegonzal/), [Hao Zhang](https://cseweb.ucsd.edu/~haozhang/), [Trevor Darrell](https://people.eecs.berkeley.edu/~trevor/)

## Learn more
- Chatbot Arena [paper](https://arxiv.org/abs/2403.04132), [launch blog](https://blog.lmarena.ai/blog/2023/arena/), [dataset](https://github.com/lm-sys/FastChat/blob/main/docs/dataset_release.md), [policy](https://blog.lmarena.ai/blog/2024/policy/)
- LMSYS-Chat-1M dataset [paper](https://arxiv.org/abs/2309.11998), LLM Judge [paper](https://arxiv.org/abs/2306.05685)

## Contact Us
- Follow our [X](https://x.com/lmsysorg), [Discord](https://discord.gg/6GXcFg3TH8) or email us at `lmarena.ai@gmail.com`
- File issues on [GitHub](https://github.com/lm-sys/FastChat)
- Download our datasets and models on [HuggingFace](https://huggingface.co/lmsys)

## Acknowledgment
We thank [SkyPilot](https://github.com/skypilot-org/skypilot) and [Gradio](https://github.com/gradio-app/gradio) team for their system support.
We also thank [UC Berkeley SkyLab](https://sky.cs.berkeley.edu/), [Kaggle](https://www.kaggle.com/), [MBZUAI](https://mbzuai.ac.ae/), [a16z](https://www.a16z.com/), [Together AI](https://www.together.ai/), [Hyperbolic](https://hyperbolic.xyz/), [RunPod](https://runpod.io), [Anyscale](https://www.anyscale.com/), [HuggingFace](https://huggingface.co/) for their generous sponsorship. Learn more about partnership [here](https://lmsys.org/donations/).

<div class="sponsor-image-about">
    <img src="https://storage.googleapis.com/public-arena-asset/skylab.png" alt="SkyLab">
    <img src="https://storage.googleapis.com/public-arena-asset/kaggle.png" alt="Kaggle">
    <img src="https://storage.googleapis.com/public-arena-asset/mbzuai.jpeg" alt="MBZUAI">
    <img src="https://storage.googleapis.com/public-arena-asset/a16z.jpeg" alt="a16z">
    <img src="https://storage.googleapis.com/public-arena-asset/together.png" alt="Together AI">
    <img src="https://storage.googleapis.com/public-arena-asset/hyperbolic_logo.png" alt="Hyperbolic">
    <img src="https://storage.googleapis.com/public-arena-asset/runpod-logo.jpg" alt="RunPod">
    <img src="https://storage.googleapis.com/public-arena-asset/anyscale.png" alt="AnyScale">
    <img src="https://storage.googleapis.com/public-arena-asset/huggingface.png" alt="HuggingFace">
</div>
"""
    gr.Markdown(about_markdown, elem_id="about_markdown")


def build_parameter_panel():
    """构建参数可视化配置面板"""
    with gr.Accordion("参数配置", open=True) as parameter_panel:
        with gr.Row():
            with gr.Column(scale=2):
                temperature = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.7,
                    step=0.1,
                    interactive=True,
                    label="Temperature",
                    info="控制输出的随机性，值越高越随机"
                )
                top_p = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=1.0,
                    step=0.1,
                    interactive=True,
                    label="Top P",
                    info="核采样参数，控制生成文本的多样性"
                )
            with gr.Column(scale=1):
                max_output_tokens = gr.Slider(
                    minimum=16,
                    maximum=2048,
                    value=1024,
                    step=64,
                    interactive=True,
                    label="Max output tokens",
                    info="生成文本的最大长度"
                )
                repetition_penalty = gr.Slider(
                    minimum=0.0,
                    maximum=2.0,
                    value=1.0,
                    step=0.1,
                    interactive=True,
                    label="Repetition penalty",
                    info="控制重复生成的惩罚力度"
                )
        
        # 添加更多高级参数
        with gr.Row():
            with gr.Column():
                top_k = gr.Slider(
                    minimum=0,
                    maximum=100,
                    value=50,
                    step=5,
                    interactive=True,
                    label="Top K",
                    info="采样时考虑的前K个最可能的标记"
                )
                presence_penalty = gr.Slider(
                    minimum=-2.0,
                    maximum=2.0,
                    value=0.0,
                    step=0.1,
                    interactive=True,
                    label="Presence penalty",
                    info="增加新主题的出现概率"
                )
            with gr.Column():
                frequency_penalty = gr.Slider(
                    minimum=-2.0,
                    maximum=2.0,
                    value=0.0,
                    step=0.1,
                    interactive=True,
                    label="Frequency penalty",
                    info="降低重复标记的出现概率"
                )
                stop_sequences = gr.Textbox(
                    value="",
                    interactive=True,
                    label="Stop sequences",
                    info="逗号分隔的停止序列，生成到这些序列时停止"
                )
        
        # 添加自定义系统提示词和用户身份
        with gr.Row():
            with gr.Column(scale=3):
                system_prompt = gr.Textbox(
                    value="",
                    interactive=True,
                    label="自定义系统提示词",
                    info="输入自定义的系统提示词，为空则使用默认提示词",
                    lines=3
                )
            with gr.Column(scale=1):
                user_identity = gr.Textbox(
                    value="用户",
                    interactive=True,
                    label="自定义用户身份",
                    info="输入自定义的用户身份名称"
                )
    
    return (
        temperature, top_p, max_output_tokens, repetition_penalty,
        top_k, presence_penalty, frequency_penalty, stop_sequences,
        system_prompt, user_identity
    )


def build_history_table():
    """构建历史推理任务记录表格"""
    with gr.Accordion("历史任务记录", open=False) as history_panel:
        history_table = gr.Dataframe(
            headers=['ID', '模型', '温度', 'Top P', '最大 tokens', '开始时间', '结束时间', '持续时间(秒)', '状态', '输出长度'],
            datatype=['str', 'str', 'number', 'number', 'number', 'str', 'str', 'number', 'str', 'number'],
            elem_id="history_table",
            height=300,
            interactive=False
        )
        
        def update_history_table():
            if not history_records:
                return pd.DataFrame()
                
            df = pd.DataFrame(history_records)
            df = df.rename(columns={
                'id': 'ID',
                'model': '模型',
                'temperature': '温度',
                'top_p': 'Top P',
                'max_new_tokens': '最大 tokens',
                'start_time': '开始时间',
                'end_time': '结束时间',
                'duration': '持续时间(秒)',
                'status': '状态',
                'output_length': '输出长度'
            })
            return df
        
        # 定时更新历史记录
        gr.Timer(interval=5).tick(update_history_table, outputs=history_table)
    
    return history_table


def build_performance_dashboard():
    """构建电脑性能监控仪表盘"""
    with gr.Accordion("性能监控", open=False) as performance_panel:
        with gr.Row():
            cpu_plot = gr.Plot(elem_id="cpu_plot", label="CPU使用率")
            memory_plot = gr.Plot(elem_id="memory_plot", label="内存使用率")
        with gr.Row():
            disk_plot = gr.Plot(elem_id="disk_plot", label="磁盘使用率")
            
        def update_performance_plots():
            cpu_fig, memory_fig, disk_fig = get_performance_figures()
            return cpu_fig, memory_fig, disk_fig
            
        # 定时更新性能图表
        gr.Timer(interval=1).tick(update_performance_plots, outputs=[cpu_plot, memory_plot, disk_plot])
    
    return cpu_plot, memory_plot, disk_plot


def build_debug_console():
    """构建应用调试控制台，展示日志信息"""
    with gr.Accordion("调试控制台", open=False) as debug_panel:
        # 创建日志显示文本框
        log_text = gr.Textbox(
            value="",
            interactive=False,
            label="实时日志",
            lines=10,
            elem_id="debug_log"
        )
        
        # 日志级别选择器
        log_level = gr.Dropdown(
            choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
            value="INFO",
            interactive=True,
            label="日志级别",
            info="选择要显示的最低日志级别"
        )
        
        # 清空日志按钮
        clear_log_btn = gr.Button(value="清空日志", interactive=True)
        
        # 日志文件路径显示
        log_file_path = gr.Textbox(
            value=os.path.join(LOGDIR, "gradio_web_server.log"),
            interactive=False,
            label="日志文件路径"
        )
        
        # 读取日志文件的函数
        def read_log_file(level):
            log_path = os.path.join(LOGDIR, "gradio_web_server.log")
            if not os.path.exists(log_path):
                return "日志文件不存在"
                
            # 定义日志级别对应的优先级
            level_priority = {
                "DEBUG": 10,
                "INFO": 20,
                "WARNING": 30,
                "ERROR": 40,
                "CRITICAL": 50
            }
            
            selected_priority = level_priority.get(level, 20)
            
            try:
                with open(log_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                    
                # 过滤并显示符合级别的日志
                filtered_lines = []
                for line in reversed(lines):  # 从最新的日志开始显示
                    # 简单的日志级别匹配
                    if any(f"levelname={lvl}" in line for lvl in level_priority if level_priority[lvl] >= selected_priority):
                        filtered_lines.append(line.strip())
                        
                    # 限制显示的行数，避免过多内容
                    if len(filtered_lines) >= 100:
                        break
                
                # 反转回正常顺序
                filtered_lines.reverse()
                
                return "\n".join(filtered_lines)
            except Exception as e:
                return f"读取日志文件失败: {e}"
        
        # 定时更新日志
        gr.Timer(interval=2).tick(read_log_file, inputs=[log_level], outputs=[log_text])
        
        # 日志级别变化时更新日志
        log_level.change(read_log_file, inputs=[log_level], outputs=[log_text])
        
        # 清空日志按钮点击事件
        def clear_logs():
            log_path = os.path.join(LOGDIR, "gradio_web_server.log")
            if os.path.exists(log_path):
                try:
                    with open(log_path, "w", encoding="utf-8") as f:
                        f.write("")
                    return "日志已清空"
                except Exception as e:
                    return f"清空日志失败: {e}"
            return "日志文件不存在"
            
        clear_log_btn.click(clear_logs, outputs=[log_text])
    
    return debug_panel


def build_single_model_ui(models, add_promotion_links=False):
    promotion = (
        f"""
[Blog](https://blog.lmarena.ai/blog/2023/arena/) | [GitHub](https://github.com/lm-sys/FastChat) | [Paper](https://arxiv.org/abs/2403.04132) | [Dataset](https://github.com/lm-sys/FastChat/blob/main/docs/dataset_release.md) | [Twitter](https://twitter.com/lmsysorg) | [Discord](https://discord.gg/6GXcFg3TH8) | [Kaggle Competition](https://www.kaggle.com/competitions/lmsys-chatbot-arena)

{SURVEY_LINK}

## 👇 Choose any model to chat
"""
        if add_promotion_links
        else ""
    )

    notice_markdown = f"""
# 🏔️ Chatbot Arena (formerly LMSYS): Free AI Chat to Compare & Test Best AI Chatbots
{promotion}
"""

    state = gr.State()
    gr.Markdown(notice_markdown, elem_id="notice_markdown")

    with gr.Group(elem_id="share-region-named"):
        with gr.Row(elem_id="model_selector_row"):
            model_selector = gr.Dropdown(
                choices=models,
                value=models[0] if len(models) > 0 else "",
                interactive=True,
                show_label=False,
                container=False,
            )
        with gr.Row():
            with gr.Accordion(
                f"🔍 Expand to see the descriptions of {len(models)} models",
                open=False,
            ):
                model_description_md = get_model_description_md(models)
                gr.Markdown(model_description_md, elem_id="model_description_markdown")

        chatbot = gr.Chatbot(
            elem_id="chatbot",
            label="Scroll down and start chatting",
            height=500,
            show_copy_button=True,
            latex_delimiters=[
                {"left": "$", "right": "$", "display": False},
                {"left": "$$", "right": "$$", "display": True},
                {"left": r"\(", "right": r"\)", "display": False},
                {"left": r"\[", "right": r"\]", "display": True},
            ],
        )
    
    # 添加文档上传区域
    with gr.Row():
        with gr.Column(scale=3):
            textbox = gr.Textbox(
                show_label=False,
                placeholder="👉 Enter your prompt and press ENTER",
                elem_id="input_box",
            )
            send_btn = gr.Button(value="Send", variant="primary", scale=0)
        with gr.Column(scale=1):
            file_upload = gr.File(
                label="上传文档",
                file_types=[".txt", ".pdf", ".docx", ".md"],
                multiple=True,
                interactive=True
            )
            clear_docs_btn = gr.Button(value="清除文档", interactive=True)
            doc_status = gr.Textbox(
                value="",
                interactive=False,
                label="文档状态",
                lines=1
            )

    with gr.Row() as button_row:
        upvote_btn = gr.Button(value="👍  Upvote", interactive=False)
        downvote_btn = gr.Button(value="👎  Downvote", interactive=False)
        flag_btn = gr.Button(value="⚠️  Flag", interactive=False)
        regenerate_btn = gr.Button(value="🔄  Regenerate", interactive=False)
        clear_btn = gr.Button(value="🗑️  Clear history", interactive=False)

    # 构建参数可视化配置面板
    temperature, top_p, max_output_tokens, repetition_penalty, top_k, presence_penalty, frequency_penalty, stop_sequences, system_prompt, user_identity = build_parameter_panel()
    
    # 构建历史推理任务记录表格
    history_table = build_history_table()
    
    # 构建性能监控仪表盘
    if PERFORMANCE_MONITOR_AVAILABLE:
        cpu_plot, memory_plot, disk_plot = build_performance_dashboard()
    
    # 构建调试控制台
    debug_console = build_debug_console()

    if add_promotion_links:
        gr.Markdown(acknowledgment_md, elem_id="ack_markdown")

    # Register listeners
    btn_list = [upvote_btn, downvote_btn, flag_btn, regenerate_btn, clear_btn]
    upvote_btn.click(
        upvote_last_response,
        [state, model_selector],
        [textbox, upvote_btn, downvote_btn, flag_btn],
    )
    downvote_btn.click(
        downvote_last_response,
        [state, model_selector],
        [textbox, upvote_btn, downvote_btn, flag_btn],
    )
    flag_btn.click(
        flag_last_response,
        [state, model_selector],
        [textbox, upvote_btn, downvote_btn, flag_btn],
    )
    regenerate_btn.click(regenerate, state, [state, chatbot, textbox] + btn_list).then(
        bot_response,
        [state, temperature, top_p, max_output_tokens, gr.Request, True, False, repetition_penalty, top_k, presence_penalty, frequency_penalty, stop_sequences],
        [state, chatbot] + btn_list,
    )
    clear_btn.click(clear_history, None, [state, chatbot, textbox] + btn_list)

    model_selector.change(clear_history, None, [state, chatbot, textbox] + btn_list)

    textbox.submit(
        add_text,
        [state, model_selector, textbox, system_prompt, user_identity],
        [state, chatbot, textbox] + btn_list,
    ).then(
        bot_response,
        [state, temperature, top_p, max_output_tokens, gr.Request, True, False, repetition_penalty, top_k, presence_penalty, frequency_penalty, stop_sequences],
        [state, chatbot] + btn_list,
    )
    send_btn.click(
        add_text,
        [state, model_selector, textbox, system_prompt, user_identity],
        [state, chatbot, textbox] + btn_list,
    ).then(
        bot_response,
        [state, temperature, top_p, max_output_tokens, gr.Request, True, False, repetition_penalty, top_k, presence_penalty, frequency_penalty, stop_sequences],
        [state, chatbot] + btn_list,
    )
    
    # 文档上传和清除事件
    file_upload.change(
        process_uploaded_files,
        [state, file_upload, gr.Request],
        [state, doc_status]
    )
    
    clear_docs_btn.click(
        clear_documents,
        [state, gr.Request],
        [state, doc_status]
    )

    return [state, model_selector]


def build_demo(models):
    with gr.Blocks(
        title="Chatbot Arena (formerly LMSYS): Free AI Chat to Compare & Test Best AI Chatbots",
        theme=gr.themes.Default(),
        css=block_css,
    ) as demo:
        url_params = gr.JSON(visible=False)

        state, model_selector = build_single_model_ui(models)

        if args.model_list_mode not in ["once", "reload"]:
            raise ValueError(f"Unknown model list mode: {args.model_list_mode}")

        if args.show_terms_of_use:
            load_js = get_window_url_params_with_tos_js
        else:
            load_js = get_window_url_params_js

        demo.load(
            load_demo,
            [url_params],
            [
                state,
                model_selector,
            ],
            js=load_js,
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int)
    parser.add_argument(
        "--share",
        action="store_true",
        help="Whether to generate a public, shareable link",
    )
    parser.add_argument(
        "--controller-url",
        type=str,
        default="http://localhost:21001",
        help="The address of the controller",
    )
    parser.add_argument(
        "--concurrency-count",
        type=int,
        default=10,
        help="The concurrency count of the gradio queue",
    )
    parser.add_argument(
        "--model-list-mode",
        type=str,
        default="once",
        choices=["once", "reload"],
        help="Whether to load the model list once or reload the model list every time",
    )
    parser.add_argument(
        "--moderate",
        action="store_true",
        help="Enable content moderation to block unsafe inputs",
    )
    parser.add_argument(
        "--show-terms-of-use",
        action="store_true",
        help="Shows term of use before loading the demo",
    )
    parser.add_argument(
        "--register-api-endpoint-file",
        type=str,
        help="Register API-based model endpoints from a JSON file",
    )
    parser.add_argument(
        "--gradio-auth-path",
        type=str,
        help='Set the gradio authentication file path. The file should contain one or more user:password pairs in this format: "u1:p1,u2:p2,u3:p3"',
    )
    parser.add_argument(
        "--gradio-root-path",
        type=str,
        help="Sets the gradio root path, eg /abc/def. Useful when running behind a reverse-proxy or at a custom URL path prefix",
    )
    parser.add_argument(
        "--use-remote-storage",
        action="store_true",
        default=False,
        help="Uploads image files to google cloud storage if set to true",
    )
    args = parser.parse_args()
    logger.info(f"args: {args}")

    # Set global variables
    set_global_vars(args.controller_url, args.moderate, args.use_remote_storage)
    models, all_models = get_model_list(
        args.controller_url, args.register_api_endpoint_file, vision_arena=False
    )

    # Set authorization credentials
    auth = None
    if args.gradio_auth_path is not None:
        auth = parse_gradio_auth_creds(args.gradio_auth_path)

    # Launch the demo
    demo = build_demo(models)
    demo.queue(
        default_concurrency_limit=args.concurrency_count,
        status_update_rate=10,
        api_open=False,
    ).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        max_threads=200,
        auth=auth,
        root_path=args.gradio_root_path,
    )
