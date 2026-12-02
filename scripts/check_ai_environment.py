"""Record Phase 14 hardware, dependencies and actual local model fingerprints."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import psutil

from src.intelligent_analytics.llm_runtime import (
    DEFAULT_MODEL, MODELS, PROMPT_TEMPLATE_VERSION, SEED, ModelUnavailable, configured_root, local_checkpoint, revision, runtime,
)


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/intelligent_analytics"
MODEL_INPUTS = frozenset({
    "config.json","generation_config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json",
    "model.safetensors.index.json","vocab.json","merges.txt","sentencepiece.bpe.model","LICENSE",
})
PACKAGE_NAMES = ("torch","transformers","accelerate","tokenizers","safetensors","huggingface_hub","bitsandbytes","psutil","numpy","sqlglot")


def sha_file(path):
    with path.open("rb") as file:
        return file_digest(file,"sha256").hexdigest()


def pin(path, weights, *, fingerprint):
    files = {entry.name:entry for entry in weights}
    files.update({p.name:p for p in path.iterdir() if p.is_file() and (p.name in MODEL_INPUTS or p.suffix==".jinja")})
    inventory = {name:{"bytes":item.stat().st_size,**({"sha256":sha_file(item)} if fingerprint else {})}
                 for name,item in sorted(files.items())}
    bundle = sha256(json.dumps(inventory,sort_keys=True,separators=(",",":")).encode()).hexdigest() if fingerprint else None
    legacy = {name:info["sha256"] for name,info in inventory.items() if name not in {"LICENSE","sentencepiece.bpe.model"} and fingerprint}
    old_hash = sha256(json.dumps(legacy,sort_keys=True).encode()).hexdigest() if fingerprint else None
    return inventory,bundle,old_hash


def candidate_models(full_models):
    results = []
    for name,(model_id,architecture,license_id) in MODELS.items():
        base = {"name":name,"model_id":model_id,"architecture":architecture,"license":license_id,
                "official_source":f"https://huggingface.co/{model_id}"}
        try:
            path,config,weights = local_checkpoint(name)
        except (ModelUnavailable,OSError,ValueError,KeyError):
            located = configured_root()/name
            if located.is_dir():
                partial = [p.name for p in located.iterdir() if p.name.endswith(".incomplete")]
                weight_bytes = sum(p.stat().st_size for p in located.glob("*.safetensors"))
                results.append({**base,"status":"LOCAL_INCOMPLETE","path":str(located.resolve()),
                                "incomplete_files":sorted(partial),"weight_bytes":weight_bytes})
            else:
                results.append({**base,"status":"NOT_LOCAL"})
            continue
        files,bundle,old_hash = pin(path,weights,fingerprint=name in full_models)
        tokenizer_cfg = json.loads((path/"tokenizer_config.json").read_text(encoding="utf8"))
        template = tokenizer_cfg.get("chat_template")
        if template is None and (path/"chat_template.jinja").is_file():
            template = (path/"chat_template.jinja").read_text(encoding="utf8")
        template_hash = sha256(json.dumps(template,ensure_ascii=False).encode()).hexdigest() if template else None
        results.append({**base,"status":"LOCAL_COMPLETE","path":str(path),"revision":revision(path),
                        "format":"safetensors","stored_dtype":config.get("torch_dtype",config.get("dtype")),
                        "weight_bytes":sum(p.stat().st_size for p in weights),"files":files,"sha256":bundle,
                        "phase10_compatible_sha256":old_hash,"chat_template_sha256":template_hash})
    for folder,model_id,architecture,license_id in (("bge-m3","BAAI/bge-m3","xlm-roberta","mit"),
            ("bge-reranker-v2-m3","BAAI/bge-reranker-v2-m3","xlm-roberta","apache-2.0")):
        path = configured_root()/folder
        base = {"name":folder,"model_id":model_id,"architecture":architecture,"license":license_id,
                "official_source":f"https://huggingface.co/{model_id}"}
        weights = [p for p in (path/"model.safetensors",path/"pytorch_model.bin") if p.is_file()]
        if not weights or not (path/"config.json").is_file() or not (path/"tokenizer.json").is_file():
            results.append({**base,"status":"NOT_LOCAL"})
            continue
        files,bundle,old_hash = pin(path,weights,fingerprint=folder in full_models)
        results.append({**base,"status":"LOCAL_COMPLETE","path":str(path.resolve()),"revision":revision(path),
                        "format":weights[0].suffix.removeprefix("."),"weight_bytes":sum(p.stat().st_size for p in weights),
                        "files":files,"sha256":bundle,"phase10_compatible_sha256":old_hash})
    return results


def environment():
    versions = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    try:
        answer = subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,memory.free,driver_version","--format=csv,noheader,nounits"],
                               capture_output=True,text=True,timeout=5,check=True)
        gpu = []
        for line in answer.stdout.splitlines():
            name,total,free,driver = (part.strip() for part in line.split(","))
            gpu.append({"name":name,"total_mib":float(total),"available_mib":float(free),"driver":driver})
    except (OSError,subprocess.SubprocessError,ValueError):
        gpu = []
    try:
        import torch
        cuda = {"build":torch.version.cuda,"available":torch.cuda.is_available(),
                "architectures":torch.cuda.get_arch_list(),"capability":torch.cuda.get_device_capability() if torch.cuda.is_available() else None}
    except (ImportError,OSError,RuntimeError):
        cuda = {"available":False}
    mem = psutil.virtual_memory()
    return {"captured_at_utc":datetime.now(timezone.utc).isoformat(),"platform":platform.platform(),
            "python_path":sys.executable,"python_version":platform.python_version(),"total_memory_mib":mem.total/2**20,
            "available_memory_mib":mem.available/2**20,"logical_cpu_count":psutil.cpu_count(logical=True),
            "physical_cpu_count":psutil.cpu_count(logical=False),"dependencies":versions,"nvidia_gpu":gpu,"cuda_runtime":cuda}


def write_json(name, value):
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    target = ARTIFACTS/name
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf8",newline="\n")
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hash-models",nargs="+",default=[DEFAULT_MODEL,"bge-m3","Qwen3-1.7B"])
    args = parser.parse_args()
    observed = environment()
    models = candidate_models(set(args.hash_models))
    previous = json.loads((ROOT/"artifacts/customer_experience/local_review_llm/run.json").read_text(encoding="utf8"))
    chosen = next(model for model in models if model["name"]==DEFAULT_MODEL)
    manifest = {"registered_at_utc":observed["captured_at_utc"],"selected_model":runtime.status(),
                "generation":{"seed":SEED,"temperature":0,"top_p":None,"prompt_template_version":PROMPT_TEMPLATE_VERSION,
                              "sampling":"greedy","transport":"local_only","quantization":"none"},
                "models":models,"default_matches_phase10_weight_pin":chosen.get("phase10_compatible_sha256")==previous["model_sha256"],
                "source_documents":["https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct",
                    "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507","https://huggingface.co/Qwen/Qwen3-1.7B",
                    "https://huggingface.co/BAAI/bge-m3","https://huggingface.co/docs/transformers/main/installation"]}
    write_json("environment.json",observed)
    write_json("model_manifest.json",manifest)
    print(json.dumps({"gpu":observed["nvidia_gpu"],"ram_mib":observed["total_memory_mib"],"ram_available_mib":observed["available_memory_mib"],
           "phase10_match":manifest["default_matches_phase10_weight_pin"],"found":[model["name"] for model in models if model["status"]=="LOCAL_COMPLETE"]},
          ensure_ascii=False))


if __name__ == "__main__":
    main()
