"""Measure actual local LLM generation, context limits and resource use."""

import argparse
from dataclasses import asdict
from statistics import median
from time import perf_counter
import json
import re

import psutil

from scripts.check_ai_environment import write_json
from src.intelligent_analytics.llm_runtime import DEFAULT_MODEL, LocalRuntime, ModelUnavailable, local_checkpoint, strict_json


SYSTEM = "你正在执行本地推理验证。严格按要求返回一个 JSON 对象，不要解释。"
QUESTIONS = (
    '问题是“2018年6月圣保罗州GMV”，仅返回 {"intent":"METRIC_QUERY","state":"SP"}。',
    '将本地运行标签和计数写成 JSON，要求仅返回 {"status":"LOCAL","count":2}。',
    '这里需要实验样本量。仅返回 {"tool":"calculate_experiment_sample_size","experiment_id":"A"}。',
)
EXPECTED = (
    {"intent":"METRIC_QUERY","state":"SP"},
    {"status":"LOCAL","count":2},
    {"tool":"calculate_experiment_sample_size","experiment_id":"A"},
)


def bounded_prompt(local, target):
    from transformers import AutoTokenizer

    path,_,_ = local_checkpoint(local.model_name)
    tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    header = "以下为仅用于本地性能测试的占位材料。"
    tail = '\n请忽略占位材料，仅输出 {"state":"ok"}。'
    pattern = "复制这一行仅用于上下文性能测量 ABC 123。"
    def measure(n):
        prompt = header + pattern*n + tail
        options = {"enable_thinking":False} if local.model_name.startswith("Qwen3") else {}
        ids = tokenizer.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":prompt}],
            tokenize=True,add_generation_prompt=True,return_dict=False,**options)
        return prompt,len(ids)
    low,high=0,target
    while high-low>1:
        candidate=(low+high)//2
        if measure(candidate)[1] > target:
            high=candidate
        else:
            low=candidate
    return measure(low)[0]


def benchmark_one(name, contexts, repeats, device):
    local = LocalRuntime(model_name=name,device=device,context_length=max(contexts),max_new_tokens=96)
    data = {"model":name,"status":"PASS","device":device,"notes":"runtime resource probe, not general business task accuracy","runs":[]}
    try:
        for test,prompt in enumerate(QUESTIONS):
            start = perf_counter()
            generated = local.generate(SYSTEM,prompt,max_new_tokens=96)
            wall = perf_counter()-start
            try:
                value = strict_json(generated.text)
            except ValueError:
                value = None
            data["runs"].append({"probe":"structured_json","trial":test+1,"input":prompt,"expected":EXPECTED[test],
                                 "json_valid":value is not None,"exact":value==EXPECTED[test],"wall_seconds":wall,**asdict(generated)})
        data["loaded_configuration"] = local.status()
        for context in contexts:
            prompt = bounded_prompt(local,context-72)
            for test in range(repeats):
                generated = local.generate(SYSTEM,prompt,max_new_tokens=48,context_limit=context)
                try:
                    value = strict_json(generated.text)
                except ValueError:
                    value = None
                first = generated.time_to_first_token_seconds
                data["runs"].append({"probe":"context_resources","context_tokens":context,"trial":test+1,"json_valid":value is not None,
                                     "prompt_tokens_per_first_token_second_proxy":generated.input_tokens/first if first else None,
                                     **asdict(generated)})
    except ModelUnavailable as error:
        data.update(status="PARTIAL" if data["runs"] else "NOT_RUN",reason=str(error))
    finally:
        peak_rss = getattr(psutil.Process().memory_info(),"peak_wset",None)
        data["process_peak_working_set_mib"]=peak_rss/2**20 if peak_rss else None
        data["model_counters"]={"failed_runs":local.failures,"oom_count":local.oom_count}
        local.release()
    if data["runs"]:
        throughput = [run["tokens_per_second"] for run in data["runs"] if run["tokens_per_second"] is not None]
        gpu = [run["peak_gpu_allocated_mib"] for run in data["runs"] if run["peak_gpu_allocated_mib"] is not None]
        dispatch = [run for run in data["runs"] if run["probe"]=="structured_json"]
        data["summary"]={"runs":len(data["runs"]),"json_valid_count":sum(run["json_valid"] for run in data["runs"]),
                         "median_tokens_per_second":median(throughput) if throughput else None,
                         "peak_gpu_allocated_mib":max(gpu) if gpu else None,
                         "peak_sampled_rss_mib":max(run["process_rss_mib"] for run in data["runs"]),
                         "short_json_exact":sum(run["exact"] for run in dispatch),"short_json_total":len(dispatch)}
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",nargs="+",default=[DEFAULT_MODEL])
    parser.add_argument("--contexts",nargs="+",type=int,choices=(2048,4096,8192),default=[2048,4096,8192])
    parser.add_argument("--repeats",type=int,choices=(1,2,3),default=2)
    parser.add_argument("--device",choices=("auto","cuda","cpu"),default="auto")
    parser.add_argument("--output-name",default="model_benchmark.json")
    args = parser.parse_args()
    if not re.fullmatch(r"model_benchmark(?:_[A-Za-z0-9_-]+)?\.json",args.output_name):
        parser.error("--output-name must be a model_benchmark JSON filename")
    records = [(name,benchmark_one(name,args.contexts,args.repeats,args.device)) for name in args.models]
    payload = {"measurements":{name:result for name,result in records},
               "context_lengths":args.contexts,"context_repeats":args.repeats,"model_loading":"one model per process slot",
               "output_tokens_definition":"generated token IDs including a terminal token, if any",
               "input_speed_definition":"input tokens divided by time to first generated token, a proxy including first decode"}
    write_json(args.output_name,payload)
    print(json.dumps({name:{"status":row["status"],"summary":row.get("summary"),"reason":row.get("reason")}
                       for name,row in records},ensure_ascii=False))
    return 0 if any(row["status"]=="PASS" for _,row in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
