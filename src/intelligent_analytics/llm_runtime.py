"""Bounded Transformers inference using only verified local Safetensors snapshots."""

from dataclasses import dataclass
from gc import collect
from importlib import metadata
import json
from math import isfinite
import os
from pathlib import Path
import re
from threading import Lock
from time import perf_counter


MODEL_ROOT = Path(__file__).resolve().parents[2] / "models"
DEFAULT_MODEL = "Qwen2.5-1.5B-Instruct"
PROMPT_TEMPLATE_VERSION = "s14_chatml_v1"
SEED = 42
MODELS = {
    DEFAULT_MODEL: ("Qwen/Qwen2.5-1.5B-Instruct", "qwen2", "apache-2.0"),
    "Qwen2.5-3B-Instruct": ("Qwen/Qwen2.5-3B-Instruct", "qwen2", "qwen-research"),
    "Qwen3-1.7B": ("Qwen/Qwen3-1.7B", "qwen3", "apache-2.0"),
    "Qwen3-4B-Instruct-2507": ("Qwen/Qwen3-4B-Instruct-2507", "qwen3", "apache-2.0"),
    "Qwen3-8B-Instruct": ("Qwen/Qwen3-8B", "qwen3", "apache-2.0"),
}
MODEL_LOCK = Lock()
_RESIDENT = None


class ModelUnavailable(RuntimeError):
    """The local model cannot serve this request."""


class ModelBusy(ModelUnavailable):
    """A generation or model change owns the local model slot."""


class PromptTooLong(ModelUnavailable):
    """The complete prompt and output budget exceed the configured context."""


class InvalidModelJSON(ModelUnavailable):
    """The generated response did not contain one strict JSON object."""

    def __init__(self, generation):
        super().__init__("本地模型未返回合法 JSON 对象。")
        self.generation = generation


def configured_root():
    return Path(os.getenv("OLIST_AI_MODEL_ROOT") or os.getenv("OLIST_REVIEW_MODEL_ROOT") or MODEL_ROOT)


def revision(path):
    meta = path / ".cache/huggingface/download/config.json.metadata"
    try:
        commit = meta.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError, UnicodeError):
        return None
    return commit if re.fullmatch("[0-9a-f]{40,64}",commit,re.I) else None


def local_checkpoint(name, root=None):
    if name not in MODELS:
        raise ModelUnavailable("所选本地模型未登记。")
    path = (root or configured_root()) / name
    config = path / "config.json"
    if not config.is_file() or not (path / "tokenizer_config.json").is_file():
        raise ModelUnavailable("缺少已登记模型的本地配置或词元文件。")
    with config.open(encoding="utf-8") as stream:
        details = json.load(stream)
    if details.get("model_type") != MODELS[name][1] or details.get("auto_map"):
        raise ModelUnavailable("本地配置和登记模型架构不一致。")
    if not ((path/"tokenizer.json").is_file() or (path/"vocab.json").is_file() and (path/"merges.txt").is_file()):
        raise ModelUnavailable("本地词元文件不完整。")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        with index.open(encoding="utf8") as stream:
            filenames = set(json.load(stream)["weight_map"].values())
        if not all(re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors",part) for part in filenames):
            raise ModelUnavailable("模型权重索引不符合本地格式。")
    else:
        filenames = {"model.safetensors"}
    weights = [path / filename for filename in sorted(filenames)]
    if not weights or not all(item.is_file() and item.stat().st_size>32768 for item in weights):
        raise ModelUnavailable("本地 Safetensors 权重不完整。")
    return path.resolve(),details,weights


def _integer_env(name, default, lower, upper, value=None):
    try:
        value = int(os.getenv(name, str(default))) if value is None else value
    except (TypeError, ValueError):
        raise ModelUnavailable("本地模型环境变量需要整数。") from None
    if type(value) is not int or not lower <= value <= upper:
        raise ModelUnavailable("模型上下文或生成长度超出支持范围。")
    return value


@dataclass(frozen=True)
class Generation:
    text: str
    model_id: str
    model_revision: str | None
    device: str
    input_tokens: int
    output_tokens: int
    elapsed_seconds: float
    time_to_first_token_seconds: float | None
    tokens_per_second: float | None
    peak_gpu_allocated_mib: float | None
    peak_gpu_reserved_mib: float | None
    process_rss_mib: float
    reached_output_limit: bool


def strict_json(text):
    match = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```",text.strip(),re.I)
    payload = match.group(1) if match else text.strip()

    def pairs(sequence):
        result = dict(sequence)
        if len(result) != len(sequence):
            raise ValueError("Repeated JSON keys")
        return result

    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant {value}")

    def finite_float(value):
        parsed = float(value)
        if not isfinite(parsed):
            raise ValueError("Nonfinite JSON number")
        return parsed

    parsed = json.loads(payload,object_pairs_hook=pairs,parse_constant=reject_constant,parse_float=finite_float)
    if not isinstance(parsed,dict):
        raise ValueError("Expected one JSON object")
    return parsed


class LocalRuntime:
    def __init__(self, model_name=None, device=None, context_length=None, max_new_tokens=None):
        self.explicit_name = model_name
        self.explicit_device = device
        self.explicit_context = context_length
        self.explicit_output = max_new_tokens
        self._model = self._tokenizer = self._torch = None
        self._loaded = {}
        self.failures = 0
        self.oom_count = 0

    @property
    def model_name(self):
        return self.explicit_name or os.getenv("OLIST_AI_MODEL_NAME",DEFAULT_MODEL)

    @property
    def device_setting(self):
        selected = self.explicit_device or os.getenv("OLIST_AI_DEVICE","auto")
        if selected not in {"auto","cuda","cpu"}:
            raise ModelUnavailable("本地模型设备仅支持 auto、cuda 和 cpu。")
        return selected

    @property
    def context_length(self):
        return _integer_env("OLIST_AI_CONTEXT_LENGTH",2048,256,8192,self.explicit_context)

    @property
    def max_new_tokens(self):
        return _integer_env("OLIST_AI_MAX_NEW_TOKENS",256,8,512,self.explicit_output)

    def status(self):
        disabled = os.getenv("OLIST_AI_ENABLE_MODEL","1").lower() in {"0","false","off"}
        checkpoint = None
        message = None
        try:
            checkpoint,_,_ = local_checkpoint(self.model_name)
            device = self.device_setting
            context = self.context_length
            maximum = self.max_new_tokens
            for package in ("torch","transformers","accelerate","safetensors","psutil"):
                metadata.version(package)
        except (OSError, ValueError, KeyError, metadata.PackageNotFoundError, ModelUnavailable):
            status = "DISABLED" if disabled else "UNAVAILABLE"
            message = "本地模型目录、依赖或运行参数不可用。"
            device,context,maximum = None,None,None
        else:
            status = "DISABLED" if disabled else "LOADED" if self._model is not None else "AVAILABLE_LOCAL"
        if disabled:
            message = "本地模型推理已关闭。"
        return {"available":status in {"LOADED","AVAILABLE_LOCAL"},"status":status,"message":message,
                "model_id":MODELS.get(self.model_name,(None,))[0],"model_revision":revision(checkpoint) if checkpoint else None,
                "loaded":self._model is not None,"device_requested":device,"context_length":context,"max_new_tokens":maximum,
                "oom_count":self.oom_count,"failed_runs":self.failures,"inference_backend":"transformers_local_only",
                "prompt_template_version":PROMPT_TEMPLATE_VERSION,**self._loaded}

    def _load(self):
        global _RESIDENT
        if self._model is not None:
            return
        if _RESIDENT is not None and _RESIDENT is not self:
            raise ModelBusy("已有本地模型常驻。")
        if not self.status()["available"]:
            raise ModelUnavailable("本地模型未就绪。")
        import psutil
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path,config,weights = local_checkpoint(self.model_name)
        expected = sum(item.stat().st_size for item in weights)
        setting = self.device_setting
        cuda = torch.cuda.is_available()
        free = torch.cuda.mem_get_info()[0] if cuda else 0
        enough_gpu = cuda and free>expected+640*2**20
        device = "cuda" if setting!="cpu" and enough_gpu else "cpu"
        if setting == "cuda" and not enough_gpu:
            raise ModelUnavailable("当前 GPU 空余显存不足。")
        if device == "cpu" and psutil.virtual_memory().available < expected*2+2**30:
            raise ModelUnavailable("当前可用系统内存不足以安全加载 CPU 模型。")
        if self.context_length > config.get("max_position_embeddings",4096):
            raise ModelUnavailable("本地模型的位置编码容量小于配置上下文。")
        start = perf_counter()
        torch.manual_seed(SEED)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        else:
            torch.set_num_threads(2)
        dtype = torch.float16 if device=="cuda" else torch.float32
        self._torch = torch
        tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        if not tokenizer.chat_template:
            raise ModelUnavailable("本地 tokenizer 缺少聊天模板。")
        model = AutoModelForCausalLM.from_pretrained(
            path,local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=dtype,
            device_map={"":0 if device=="cuda" else "cpu"},
        ).eval()
        if device=="cuda":
            torch.cuda.synchronize()
        self._model,self._tokenizer,self._torch = model,tokenizer,torch
        _RESIDENT = self
        self._loaded = {"device":device,"load_seconds":perf_counter()-start,"dtype":"float16" if device=="cuda" else "float32",
                        "quantization":"none","parameter_count":sum(p.numel() for p in model.parameters()),
                        "model_revision":revision(path),"torch_version":str(torch.__version__),"cuda_version":torch.version.cuda,
                        "transformers_version":metadata.version("transformers"),"peak_gpu_load_mib":float(torch.cuda.max_memory_allocated()/2**20) if device=="cuda" else None}

    def _release(self):
        global _RESIDENT
        self._tokenizer,self._model = None,None
        self._loaded = {}
        if _RESIDENT is self:
            _RESIDENT = None
        collect()
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
        self._torch = None

    def release(self):
        with MODEL_LOCK:
            self._release()

    def _generate(self, system, prompt, maximum, context_limit):
        from psutil import Process
        from transformers import StoppingCriteria, StoppingCriteriaList

        torch,model,tokenizer = self._torch,self._model,self._tokenizer
        gpu = self._loaded["device"]=="cuda"
        messages = [{"role":"system","content":system},{"role":"user","content":prompt}]
        options = {"enable_thinking":False} if model.config.model_type=="qwen3" else {}
        encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True,tokenize=True,
                     return_dict=True,return_tensors="pt",**options)
        input_tokens = int(encoded.input_ids.shape[-1])
        if input_tokens+maximum > (context_limit or self.context_length):
            raise PromptTooLong("输入和预留输出 token 超出配置窗口。")
        encoded = encoded.to(model.device)
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        first = None
        start = perf_counter()

        class FirstToken(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                nonlocal first
                if first is None:
                    if gpu:
                        torch.cuda.synchronize()
                    first = perf_counter()-start
                return False

        with torch.inference_mode():
            generated = model.generate(**encoded,max_new_tokens=maximum,do_sample=False,num_beams=1,
                temperature=None,top_p=None,top_k=None,repetition_penalty=1.0,
                pad_token_id=tokenizer.pad_token_id,stopping_criteria=StoppingCriteriaList([FirstToken()]))
        if gpu:
            torch.cuda.synchronize()
        elapsed = perf_counter()-start
        output = generated[0,input_tokens:].tolist()
        eos = model.generation_config.eos_token_id
        eos_set = {eos} if isinstance(eos,int) else set(eos or [])
        complete = bool(output) and output[-1] in eos_set
        text = tokenizer.decode(output,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
        # Non-thinking Qwen3 uses an empty thinking block in its template.
        text = re.sub(r"^\s*<think>\s*</think>\s*","",text)
        count = len(output)
        speed = (count-1)/(elapsed-first) if first is not None and elapsed>first and count>1 else None
        return Generation(text,MODELS[self.model_name][0],self._loaded["model_revision"],self._loaded["device"],input_tokens,count,
            elapsed,first,speed,float(torch.cuda.max_memory_allocated()/2**20) if gpu else None,
            float(torch.cuda.max_memory_reserved()/2**20) if gpu else None,Process().memory_info().rss/2**20,
            count==maximum and not complete)

    def generate(self, system, prompt, *, max_new_tokens=None, context_limit=None):
        maximum = max_new_tokens if max_new_tokens is not None else self.max_new_tokens
        if type(maximum) is not int or not 1 <= maximum <= self.max_new_tokens:
            raise ModelUnavailable("生成 token 上限超出配置。")
        if context_limit is not None and (type(context_limit) is not int or not 256 <= context_limit <= self.context_length):
            raise ModelUnavailable("请求上下文超出配置。")
        if not isinstance(system,str) or not isinstance(prompt,str) or len(system)+len(prompt)>12*(context_limit or self.context_length):
            raise PromptTooLong("输入字符数超出配置。")
        if not MODEL_LOCK.acquire(blocking=False):
            raise ModelBusy("本地模型正处理另一推理请求。")
        try:
            self._load()
            return self._generate(system,prompt,maximum,context_limit)
        except (PromptTooLong,ModelBusy):
            raise
        except ModelUnavailable:
            self.failures += 1
            if self._model is None and self._torch is not None:
                self._release()
            raise
        except Exception as error:
            self.failures += 1
            is_oom = type(error).__name__ in {"OutOfMemoryError","MemoryError"} or "out of memory" in str(error).casefold()
            self.oom_count += int(is_oom)
            error.__traceback__ = None
            self._release()
            hint = "显存或内存不足，本地模型已释放。" if is_oom else "本地模型加载或推理失败。"
            raise ModelUnavailable(hint) from None
        finally:
            MODEL_LOCK.release()

    def generate_json(self, system, prompt, *, max_new_tokens=None):
        generated = self.generate(system,prompt,max_new_tokens=max_new_tokens)
        try:
            parsed = strict_json(generated.text)
        except ValueError:
            raise InvalidModelJSON(generated) from None
        return parsed,generated


runtime = LocalRuntime()
