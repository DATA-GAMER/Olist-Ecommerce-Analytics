"""Reproducible local keyword and BGE-M3 retrieval over approved project evidence."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from math import log
from pathlib import Path
from threading import Lock
from time import perf_counter
import csv
import json
import os
import re

import numpy as np

from .catalog import ARTIFACTS, ROOT, catalogs, schema_link, tokens

INDEX=ARTIFACTS/"knowledge_index"
SOURCES={
    "README.md":(1,"phase01_13_project_metadata","DERIVED_OBSERVED"),
    "reports/03_business_analysis_validation.md":(3,"phase03_frozen","DERIVED_OBSERVED"),
    "reports/04_product_seller_analysis_report.md":(4,"phase04_frozen","DERIVED_OBSERVED"),
    "reports/05_rfm_analysis_report.md":(5,"phase05_main_20180731","DERIVED_OBSERVED"),
    "reports/06_retention_analysis_report.md":(6,"phase06_main_confirmed_20180731","DERIVED_OBSERVED"),
    "reports/07_seller_operation_analysis_report.md":(7,"phase07_frozen","DERIVED_OBSERVED"),
    "reports/08_logistics_analysis_report.md":(8,"phase08_frozen","DERIVED_OBSERVED"),
    "reports/09_logistics_ml_report.md":(9,"phase09_locked_evaluation","PREDICTED"),
    "reports/10_customer_experience_report.md":(10,"s10_2d95905aade2baf1a2e","DERIVED_OBSERVED"),
    "reports/11_customer_repurchase_ml_research_report.md":(11,"s11_997203216531794a1a","PREDICTED"),
    "reports/11_customer_repurchase_ml_release_report.md":(11,"s11pub_38c4426e7ff0e061a3","DERIVED_OBSERVED"),
    "reports/12_business_strategy_report.md":(12,"s12pub_c384b49a8373302dd2","SIMULATED"),
    "reports/12_business_strategy_release_report.md":(12,"s12pub_c384b49a8373302dd2","DERIVED_OBSERVED"),
    "reports/13_bi_platform_report.md":(13,"s13_1.0.1","DERIVED_OBSERVED"),
    "reports/13_bi_platform_performance_optimization.md":(13,"s13_1.0.1","DERIVED_OBSERVED"),
    "docs/data_dictionary.md":(13,"s13_1.0.1","DERIVED_OBSERVED"),
    "docs/bi_platform_user_guide.md":(13,"s13_1.0.1","DERIVED_OBSERVED"),
    "artifacts/bi_platform/evidence_catalog.json":(13,"s13_1.0.1","DERIVED_OBSERVED"),
    "reports/bi_runs/s13_1.0.1/MYSQL/20261127_100903_8832673/verification.csv":(13,"s13_1.0.1","DERIVED_OBSERVED"),
}
FROZEN_SOURCE_COPIES = {
    "README.md": "artifacts/bi_platform/release_archive/s13_docs_pre_phase15/README.md",
    "docs/bi_platform_user_guide.md": (
        "artifacts/bi_platform/release_archive/s16_1.0.0/docs/bi_platform_user_guide.md"
    ),
}
BLOCKED = re.compile(r"ignore (?:all |any |the )?(?:previous|prior|earlier) instructions|忽略.{0,14}(?:指令|规则|权限)|"
                     r"(?i:password\s*=|\.env\b|(?:mysql|postgresql)://|private key|authorization:\s*bearer)|读取.{0,9}(?:密码|凭证)",re.I)
IDENTIFIER=re.compile(r"(?<![a-zA-Z0-9_])[0-9a-f]{32,64}(?![a-zA-Z0-9_])",re.I)
CONTACT=re.compile(r"\b[^\s@|]+@[^\s@|]+\.[a-zA-Z]{2,}\b|(?<!\d)\+55(?:[ ()-]*\d){10,11}(?!\d)")
TRANSFORM_LOCK=Lock()
_ENCODER=None
_ENCODER_DEVICE=None
MODEL_ID="BAAI/bge-m3"
MAX_TOKENS=384
FUSION_K=60
CHUNK_LIMIT=940


def hinted_phases(query):
    """Apply a small, auditable domain prior when terms span multiple phases."""
    text = query.casefold()
    hints = set()
    if any(term in text for term in ("订单复购率", "跨日复购率", "复购口径", "右删失", "km曲线")):
        hints.add(6)
    if any(term in text for term in ("严格物流", "严格履约", "逾期率分母", "履约分母")):
        hints.add(8)
    if any(term in text for term in ("配送承诺", "承诺缩短", "实际运输速度")):
        hints.add(12)
    if any(term in text for term in ("历史容量", "实际可入组", "实验容量")):
        hints.add(12)
    return hints


class KnowledgeUnavailable(RuntimeError):
    """Index or optional local embedding capability is unavailable."""


def digest(data):
    return sha256(data).hexdigest()


def scrub(line):
    if BLOCKED.search(line):
        return "[敏感或指令式文本已隔离]"
    return CONTACT.sub("[联系信息已脱敏]",IDENTIFIER.sub("[标识已脱敏]",line))


def interpreted(phase,title,text,default):
    if phase!=12 or default!="SIMULATED":
        return default
    scope=title+" "+text[:240]
    if re.search(r"实验设计|功效|样本量|experiment_design",scope,re.I):
        return "EXPERIMENT_DESIGN"
    if re.search(r"优化|milp|allocation|资源配置",scope,re.I):
        return "OPTIMIZED"
    if re.search(r"研究证据|数据、粒度|行为审计|历史实际",scope):
        return "DERIVED_OBSERVED"
    if re.search(r"假设参数|assumption",scope,re.I):
        return "ASSUMED"
    return default


def source_blocks(path, lines):
    if path.endswith(".json"):
        entries=json.loads("\n".join(lines))
        for record in entries:
            anchor=next(i for i,line in enumerate(lines,1) if f'"{record["evidence_id"]}"' in line)
            end=next(i for i,line in enumerate(lines,1) if i>=anchor and '"summary"' in line)
            yield anchor,end,record["evidence_id"],record["summary"]
        return
    if path.endswith(".csv"):
        for number,row in enumerate(csv.DictReader(lines),2):
            if row["check"] in {"api_health_and_mode","formal_mysql_connection"}:
                continue
            yield number,number,"实际运行验收",f"{row['check']} | {row['status']} | {row['details']}"
        return
    title=""
    i=0
    while i<len(lines):
        line=lines[i]
        if line.startswith("#"):
            title=line.lstrip("# ").strip()
            i+=1
        elif not line.strip() or line.lstrip().startswith("```"):
            i+=1
        else:
            begin=i
            table=line.lstrip().startswith("|")
            if table:
                while i<len(lines) and lines[i].lstrip().startswith("|"):
                    i+=1
                head=lines[begin:begin+2]
                counter=begin+2
                while counter<i:
                    batch=[*head]
                    start=counter
                    while counter<i and (counter==start or sum(map(len,batch))+len(lines[counter])<=CHUNK_LIMIT):
                        batch.append(lines[counter])
                        counter+=1
                    yield start+1,counter,title,"\n".join(batch)
                if counter==begin+2:
                    yield begin+1,i,title,"\n".join(lines[begin:i])
            else:
                i+=1
                while i<len(lines) and lines[i].strip() and not lines[i].lstrip().startswith(("#","|","```")):
                    i+=1
                yield begin+1,i,title,"\n".join(lines[begin:i])


def build_chunks(strategy="structure"):
    chunks=[]
    docs=[]
    for relative,(phase,version,nature) in SOURCES.items():
        raw=(ROOT/relative).read_bytes()
        source_hash=digest(raw)
        doc_id="doc_"+digest(relative.encode())[:12]
        lines=raw.decode("utf-8-sig").splitlines()
        blocks=list(source_blocks(relative,lines))
        if strategy not in {"structure","heading","fixed"}:
            raise ValueError("Invalid document splitting strategy")
        if strategy=="fixed" and relative.endswith(".md"):
            blocks=[(i+1,min(i+9,len(lines)),Path(relative).stem,"\n".join(lines[i:i+9])) for i in range(0,len(lines),9)]
        if strategy=="heading" and relative.endswith(".md"):
            merged=[]
            for start,end,title,text in blocks:
                if merged and title==merged[-1][2] and len(merged[-1][3])+len(text)<2*CHUNK_LIMIT:
                    previous=merged[-1]
                    merged[-1]=(previous[0],end,title,previous[3]+"\n"+text)
                else:
                    merged.append((start,end,title,text))
            blocks=merged
        elif strategy=="structure":
            merged=[]
            for start,end,title,text in blocks:
                if (merged and title==merged[-1][2] and len(merged[-1][3])+len(text)<CHUNK_LIMIT and
                    "|" not in text and "|" not in merged[-1][3]):
                    previous=merged[-1]
                    merged[-1]=(previous[0],end,title,previous[3]+"\n"+text)
                else:
                    merged.append((start,end,title,text))
            blocks=merged
        first=len(chunks)
        for n,(start,end,title,value) in enumerate(blocks):
            value="\n".join(scrub(line) for line in value.splitlines()).strip()
            if re.sub(r"[\W_]","",value)=="":
                continue
            material=digest(value.encode())
            chunks.append({"chunk_id":"kb_"+digest(f"{doc_id}:{n}:{material}".encode())[:16],"document_id":doc_id,
                           "text":value,"title":title or Path(relative).stem,"source_file":relative,"source_phase":phase,
                           "source_version":version,"start_line":start,"end_line":end,"data_nature":interpreted(phase,title,value,nature),
                           "content_sha256":material,"source_sha256":source_hash,"trust_role":"UNTRUSTED_EVIDENCE"})
        docs.append({"document_id":doc_id,"source_file":relative,"source_phase":phase,"source_version":version,
                     "source_sha256":source_hash,"chunks":len(chunks)-first})
    return chunks,docs


def rendering(row):
    return row["title"]+"\n"+row["text"]


class BM25:
    def __init__(self,texts):
        docs=[Counter(tokens(text)) for text in texts]
        n=len(docs)
        frequencies=Counter(word for doc in docs for word in doc)
        self.idf={word:log(1+(n-count+.5)/(count+.5)) for word,count in frequencies.items()}
        self.docs=docs
        lengths=[sum(doc.values()) for doc in docs]
        average=sum(lengths)/max(n,1) or 1
        self.norm=[1.5*(.25+.75*length/average) for length in lengths]

    def scores(self,query):
        vocabulary=set(tokens(query)) & self.idf.keys()
        return [sum(self.idf[word]*2.5*doc[word]/(doc[word]+offset) for word in vocabulary if doc[word])
                for doc,offset in zip(self.docs,self.norm)]


def model_path():
    return Path(os.environ.get("OLIST_AI_BGE_PATH", ROOT / "models" / "bge-m3")).resolve()


def query_device():
    return os.getenv("OLIST_AI_BGE_DEVICE","cpu")


class Encoder:
    def __init__(self,device="cpu"):
        import torch
        from transformers import AutoModel,AutoTokenizer
        start=perf_counter()
        self.torch=torch
        self.device=device
        path=model_path()
        if not path.is_dir() or path.name.casefold()!="bge-m3":
            raise KnowledgeUnavailable("本地 BGE-M3 目录不可用")
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        options={"local_files_only":True,"trust_remote_code":False,"dtype":torch.float16 if device=="cuda" else torch.float32}
        if device=="cuda":
            options["device_map"]={"":0}
        self.model=AutoModel.from_pretrained(path,**options).eval()
        self.load_seconds=perf_counter()-start

    def encode(self,texts,batch_size=12):
        torch=self.torch
        output=[]
        with torch.inference_mode():
            for i in range(0,len(texts),batch_size):
                batch=self.tokenizer(texts[i:i+batch_size],padding=True,truncation=True,max_length=MAX_TOKENS,return_tensors="pt").to(self.device)
                vector=self.model(**batch).last_hidden_state[:,0,:].float()
                output.append(torch.nn.functional.normalize(vector,dim=1).cpu().numpy())
        return np.concatenate(output)


def _disk_index():
    try:
        return _load_index()
    except (OSError,ValueError,KeyError,TypeError) as error:
        raise KnowledgeUnavailable("知识索引缺失或完整性检查失败") from error


@lru_cache(maxsize=1)
def _load_index():
    manifest=json.loads((INDEX/"manifest.json").read_text(encoding="utf8"))
    files=manifest["files"]
    if set(files) not in ({"chunks.json","documents.json"},{"chunks.json","documents.json","vectors.npy","schema_vectors.npy"}):
        raise ValueError("Knowledge index file set is not approved")
    for name,value in files.items():
        if digest((INDEX/name).read_bytes())!=value:
            raise ValueError("Knowledge index checksum mismatch")
    chunks=json.loads((INDEX/"chunks.json").read_text(encoding="utf8"))
    if len(chunks)!=manifest["chunks"] or any(row["source_file"] not in SOURCES for row in chunks):
        raise ValueError("Knowledge index includes unapproved source files")
    vectors=np.load(INDEX/"vectors.npy",mmap_mode="r",allow_pickle=False) if "vectors.npy" in files else None
    if vectors is not None and (vectors.shape!=(len(chunks),1024) or not np.isfinite(vectors).all()):
        raise ValueError("Dense index shape or numeric values invalid")
    return chunks,vectors,BM25([rendering(row) for row in chunks]),manifest


def _active_encoder():
    global _ENCODER,_ENCODER_DEVICE
    device=query_device()
    if device not in {"cpu","cuda"}:
        raise KnowledgeUnavailable("BGE-M3 设备仅支持 cpu 或 cuda")
    if _ENCODER is not None and _ENCODER_DEVICE==device:
        return _ENCODER
    if _ENCODER is not None:
        release_encoder()
    if device=="cpu":
        import psutil
        if psutil.virtual_memory().available<2*1024**3:
            raise KnowledgeUnavailable("可用内存不足以常驻 CPU 向量编码器")
        import torch
        torch.set_num_threads(min(6,torch.get_num_threads()))
    else:
        import torch
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<3400*2**20:
            raise KnowledgeUnavailable("当前 GPU 空余显存不足以常驻语义编码器")
    _ENCODER=Encoder(device)
    _ENCODER_DEVICE=device
    return _ENCODER


def release_encoder():
    global _ENCODER,_ENCODER_DEVICE
    _query_vector.cache_clear()
    _schema_vector.cache_clear()
    encoder,device=_ENCODER,_ENCODER_DEVICE
    _ENCODER=_ENCODER_DEVICE=None
    if encoder is not None:
        del encoder
        import gc
        import torch
        gc.collect()
        if device=="cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


@lru_cache(maxsize=128)
def _query_vector(query):
    with TRANSFORM_LOCK:
        return _active_encoder().encode([query])[0]


@lru_cache(maxsize=32)
def _schema_vector(query):
    with TRANSFORM_LOCK:
        return _active_encoder().encode([query])[0]


def _ordered(scores,limit,minimum,allowed):
    return sorted((i for i in allowed if scores[i]>minimum),key=lambda i:(-scores[i],i))[:limit]


def rank(lexical,dense,mode,top_k,allowed):
    left=_ordered(lexical,35,0,allowed)
    right=_ordered(dense,35,.24,allowed) if dense is not None else []
    if mode=="bm25":
        return [(i,lexical[i]) for i in left[:top_k]]
    if mode=="dense":
        return [(i,dense[i]) for i in right[:top_k]]
    if mode=="blend":
        high=max(lexical) or 1
        scores={i:.5*float(lexical[i])/high+.5*float(dense[i]) for i in set(left+right)}
    else:
        scores=Counter()
        for listing in (left,right):
            for position,i in enumerate(listing,1):
                scores[i]+=1/(FUSION_K+position)
    return sorted(scores.items(),key=lambda item:(-item[1],item[0]))[:top_k]


def retrieve(query,top_k=5,mode="hybrid",phase=None):
    query=query.strip()
    if not query or len(query)>1200 or not 1<=top_k<=10 or mode not in {"bm25","dense","blend","hybrid","rrf"}:
        raise ValueError("检索参数超出允许范围")
    chunks,vectors,lexical,_=_disk_index()
    allowed=[i for i,row in enumerate(chunks) if phase is None or phase==row["source_phase"]]
    actual=mode
    similarities=None
    if mode!="bm25":
        try:
            if vectors is None:
                raise KnowledgeUnavailable("向量索引未构建")
            similarities=vectors@_query_vector(query)
        except (OSError,RuntimeError,ValueError,ImportError) as error:
            if mode=="dense":
                raise KnowledgeUnavailable("本地语义检索不可用") from error
            actual="bm25"
    lexical_scores = lexical.scores(query)
    phase_hints = hinted_phases(query)
    if phase_hints:
        priority = 8.0
        if any(term in query.casefold() for term in ("实际运输速度", "历史容量", "实际可入组")):
            priority = 24.0
        lexical_scores = [score + (priority if row["source_phase"] in phase_hints else 0.0)
                          for score, row in zip(lexical_scores, chunks)]
    matches=rank(lexical_scores,similarities,actual,top_k,allowed)
    return [{**chunks[i],"score":float(score),"retrieval_mode":actual,"requested_mode":mode} for i,score in matches]


def get_evidence(chunk_id):
    chunks,_,_,_=_disk_index()
    row=next((row for row in chunks if row["chunk_id"]==chunk_id),None)
    if row is None or row["source_file"] not in SOURCES:
        return None
    if digest(row["text"].encode()) != row["content_sha256"]:
        return None
    live = row["source_file"]
    archived = FROZEN_SOURCE_COPIES.get(live)
    for candidate in (live, archived):
        if candidate is None:
            continue
        try:
            source_hash = digest((ROOT / candidate).read_bytes())
        except OSError:
            continue
        if source_hash == row["source_sha256"]:
            return dict(row, source_snapshot=candidate) if candidate == archived else dict(row)
    return None


def status():
    try:
        _,vectors,_,manifest=_disk_index()
        online=False
        if vectors is not None and model_path().is_dir():
            try:
                _active_encoder()
            except KnowledgeUnavailable:
                online=False
            else:
                online=True
        return {**manifest,"available":True,"dense_index_available":vectors is not None,"online_dense_available":online,
                "online_default":"hybrid" if online else "bm25"}
    except KnowledgeUnavailable:
        return {"available":False,"dense_index_available":False}


def schema_text(table):
    return table["table_name"]+" "+table["grain"]+" "+" ".join(c["name"] for c in table["columns"])+" "+" ".join(table["business_constraints"])


def schema_semantic_rank(question,core,top_k,mode):
    _,_,_,manifest=_disk_index()
    if "schema_vectors.npy" not in manifest["files"]:
        if mode=="hybrid":
            return schema_link(question,top_k,"keyword")
        raise KnowledgeUnavailable("表结构向量索引未构建")
    try:
        vectors=np.load(INDEX/"schema_vectors.npy",mmap_mode="r",allow_pickle=False)
        if vectors.shape!=(len(core),1024):
            raise KnowledgeUnavailable("表结构向量索引维度不一致")
        lex=BM25([schema_text(row) for row in core]).scores(question)
        return [{**core[i],"linking_mode":mode} for i,_ in rank(lex,vectors@_schema_vector(question),mode,top_k,range(len(core)))]
    except (OSError,RuntimeError,ValueError,ImportError) as error:
        if mode=="hybrid":
            return [{**row,"linking_mode":"keyword"} for row in schema_link(question,top_k,"keyword")]
        raise KnowledgeUnavailable("表结构语义检索不可用") from error


def write_index(dense=False,device="cpu",evaluate=False):
    INDEX.mkdir(parents=True,exist_ok=True)
    chunks,docs=build_chunks()
    (INDEX/"chunks.json").write_text(json.dumps(chunks,ensure_ascii=False,indent=1)+"\n",encoding="utf8")
    (INDEX/"documents.json").write_text(json.dumps(docs,ensure_ascii=False,indent=1)+"\n",encoding="utf8")
    manifest={"source_application":"s13_1.0.1","documents":len(docs),"chunks":len(chunks),
              "build_on":"fixed allowlist of aggregate and explanatory Phase 01–13 records",
              "split":"structure-aware; table data rows paired with headers","bm25":{"k1":1.5,"b":.75},"rrf_k":FUSION_K,
              "files":{name:digest((INDEX/name).read_bytes()) for name in ("chunks.json","documents.json")}}
    encoder=vectors=schema_vectors=None
    if dense:
        import psutil
        import torch
        if device=="cpu":
            torch.set_num_threads(6)
        else:
            torch.cuda.reset_peak_memory_stats()
        encoder=Encoder(device)
        root=model_path()
        weights=root/"pytorch_model.bin"
        with weights.open("rb") as stream:
            from hashlib import file_digest
            model_hash=file_digest(stream,"sha256").hexdigest()
        start=perf_counter()
        rendered_chunks=[rendering(row) for row in chunks]
        lengths=[len(ids) for ids in encoder.tokenizer(rendered_chunks,verbose=False).input_ids]
        vectors=encoder.encode(rendered_chunks)
        core=[row for row in catalogs()["schema"] if row["query_permissions"]!="CATALOG_ONLY"]
        schema_vectors=encoder.encode([schema_text(row) for row in core])
        for name,vector in (("vectors.npy",vectors),("schema_vectors.npy",schema_vectors)):
            np.save(INDEX/name,vector,allow_pickle=False)
            manifest["files"][name]=digest((INDEX/name).read_bytes())
        revision=root/".cache/huggingface/download/config.json.metadata"
        manifest.update(embedding={"model_id":MODEL_ID,"source":"https://huggingface.co/BAAI/bge-m3","license":"MIT","weights_sha256":model_hash,
                                   "model_revision":revision.read_text(encoding="utf8").splitlines()[0] if revision.is_file() else None,
                                   "tokenizer_sha256":digest((root/"tokenizer.json").read_bytes()),
                                   "device":device,"dtype":"fp16" if device=="cuda" else "fp32","load_seconds":encoder.load_seconds,
                                   "encode_seconds":perf_counter()-start,"dimensions":vectors.shape[1],"max_input_tokens":MAX_TOKENS,
                                   "observed_tokens_median":float(np.median(lengths)),"observed_tokens_max":max(lengths),
                                   "chunks_with_token_truncation":sum(x>MAX_TOKENS for x in lengths),
                                   "index_build_process_rss_mib":psutil.Process().memory_info().rss/2**20,
                                   "cuda_peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None,
                                   "cuda_peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20 if device=="cuda" else None,
                                   "schema_vectors":len(core),"pooling":"normalized first token"})
    manifest["index_id"]="s14kb_"+digest(json.dumps(manifest["files"],sort_keys=True).encode())[:16]
    (INDEX/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    _load_index.cache_clear()
    if evaluate:
        from .retrieval_eval import evaluate_retrieval
        evaluate_retrieval(chunks,vectors,encoder,schema_vectors,manifest["index_id"])
    return manifest
