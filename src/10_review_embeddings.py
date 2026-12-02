"""Offline BGE-M3 dense embeddings and comparable Portuguese text clustering."""

from hashlib import file_digest, sha256
from importlib import import_module
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import NMF, PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

SEED = 42
MODEL_LABEL = "BAAI/bge-m3"
MAX_LENGTH = 160
GPU_SAMPLE = 6000
CPU_SAMPLE = 800
MODULE = "semantic_embeddings"
RUN_KEY = "语义嵌入运行记录"


def model_directory(name):
    default_root = Path(__file__).resolve().parents[1] / "models"
    return Path(os.environ.get("OLIST_REVIEW_MODEL_ROOT", default_root)) / name


def file_sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def model_manifest(path):
    files = sorted(
        p for p in path.iterdir()
        if p.is_file()
        and (p.suffix in {".safetensors", ".bin", ".jinja"} or p.name in {
            "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "model.safetensors.index.json", "vocab.json", "merges.txt",
        })
    )
    if not any(p.suffix in {".bin", ".safetensors"} for p in files):
        raise FileNotFoundError("Local model parameter files are missing")
    return sha256(json.dumps({p.name: file_sha(p) for p in files}, sort_keys=True).encode()).hexdigest()


def model_revision(path):
    metadata = path / ".cache" / "huggingface" / "download" / "config.json.metadata"
    if metadata.is_file():
        return metadata.read_text(encoding="utf-8").splitlines()[0]
    return None


def select_docs(clean_docs, count):
    frame = clean_docs.loc[:, ["text_id", "clean_text"]].dropna().copy()
    frame["text_id"] = frame.text_id.astype(str)
    frame["clean_text"] = frame.clean_text.astype(str)
    frame = frame.loc[frame.clean_text.str.contains(r"[^\W_]", regex=True)]
    if frame.text_id.duplicated().any():
        raise ValueError("Ambiguous text identifiers")
    frame = frame.sort_values("text_id").drop_duplicates("clean_text")
    return frame.sample(n=min(count, len(frame)), random_state=SEED).sort_values("text_id").reset_index(drop=True)


def text_hashes(frame):
    return np.asarray([sha256(value.encode("utf-8")).hexdigest() for value in frame.clean_text], dtype="U64")


def gpu_details(torch):
    if not torch.cuda.is_available():
        return "cpu", "", None
    free, total = torch.cuda.mem_get_info()
    return ("cuda" if free >= 3500 * 2**20 else "cpu"), torch.cuda.get_device_name(0), total / 2**20


def _encode(torch, source, path, device):
    import transformers
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(SEED)
    gpu = device == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    dtype = torch.float16 if gpu else torch.float32
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(
        path, dtype=dtype, local_files_only=True, trust_remote_code=False,
    ).eval().to(device)
    if gpu:
        torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    actual_texts = source.clean_text.tolist()
    original_lengths = np.array([len(ids) for ids in tokenizer(actual_texts, verbose=False).input_ids], dtype=np.int32)
    batch = 24 if gpu else 8
    output = []
    # Bucketing avoids padding short reviews up to unrelated long reviews.
    order = np.argsort(original_lengths, kind="stable")
    started = perf_counter()
    with torch.inference_mode():
        for start in range(0, len(order), batch):
            selected = order[start:start+batch]
            item = tokenizer(
                [actual_texts[i] for i in selected], padding=True, truncation=True, max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)
            vector = model(**item).last_hidden_state[:, 0, :].float()
            output.append(torch.nn.functional.normalize(vector, p=2, dim=1).cpu().numpy())
    if gpu:
        torch.cuda.synchronize()
    elapsed = perf_counter() - started
    dense = np.concatenate(output, axis=0)[np.argsort(order)]
    metrics = {
        "parameters":sum(p.numel() for p in model.parameters()), "embedding_dim":dense.shape[1],
        "device":device,"precision":"FP16" if gpu else "FP32","quantization":"none",
        "batch_size":batch,"max_input_tokens":MAX_LENGTH,"truncated_reviews":int((original_lengths>MAX_LENGTH).sum()),
        "max_original_input_tokens":int(original_lengths.max()),"load_seconds":load_seconds,"inference_seconds":elapsed,
        "reviews_per_second":len(source)/elapsed,
        "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20 if gpu else None,
        "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20 if gpu else None,
        "torch_version":torch.__version__,"cuda_version":torch.version.cuda,"transformers_version":transformers.__version__,
    }
    del model
    if gpu:
        torch.cuda.empty_cache()
    return dense, metrics


def _silhouette(matrix, labels):
    keep = labels >= 0
    observed = labels[keep]
    if len(observed) < 3 or not 2 <= len(np.unique(observed)) < len(observed):
        return None
    return float(silhouette_score(
        matrix[keep], observed, metric="cosine", sample_size=min(1400,len(observed)), random_state=SEED,
    ))


def _topic_terms(vocabulary, weights):
    ordered = np.argsort(-weights, kind="stable")
    return [
        vocabulary[j] for j in ordered if weights[j] > 0 and not vocabulary[j].startswith("privacidade")
    ][:10]


def _cluster(source, dense, vectorizer=None):
    vectorizer = vectorizer or TfidfVectorizer(
        tokenizer=import_module("10_review_nlp").tokens,token_pattern=None,lowercase=False,
        min_df=3,max_df=.80,ngram_range=(1,2),max_features=10000,
    )
    sparse = vectorizer.fit_transform(source.clean_text)
    vocabulary = vectorizer.get_feature_names_out()
    tfidf_reduced = normalize(TruncatedSVD(
        n_components=min(60, min(sparse.shape)-1), random_state=SEED,
    ).fit_transform(sparse))
    dense_reduced = normalize(PCA(n_components=min(32,min(dense.shape)-1), random_state=SEED).fit_transform(dense))
    assignments, summaries, topics = [], [], []
    fitted = {}

    def record(representation, method, count, labels, repeat, matrix):
        key = f"{representation}_{method}_{count}"
        fitted[key] = labels
        nonnoise = labels >= 0
        n_noise = int((~nonnoise).sum())
        common = nonnoise & (repeat >= 0)
        stability = float(adjusted_rand_score(labels[common], repeat[common])) if (
            common.sum() > 2 and len(np.unique(labels[common])) > 1 and len(np.unique(repeat[common])) > 1
        ) else None
        summaries.append({
            "experiment":key,"representation":representation,"method":method,"requested_topics":count,
            "documents":len(labels),"observed_topics":len(np.unique(labels[nonnoise])),
            "outliers":n_noise,"outlier_share":n_noise/len(labels),
            "silhouette_cosine_retained":_silhouette(matrix,labels),
            "same_group_seed_ari_retained":stability,"seed_comparison_common_documents":int(common.sum()),
            "seed_comparison_outlier_jaccard":(
                float(((labels<0)&(repeat<0)).sum()/((labels<0)|(repeat<0)).sum())
                if ((labels<0)|(repeat<0)).any() else None
            ),
        })
        assignments.append(pd.DataFrame({"text_id":source.text_id, "experiment":key, "topic":labels,
                                          "is_outlier":(labels<0).astype("int8")}))
        for value in np.unique(labels[nonnoise]):
            rows = labels == value
            inside = np.asarray(sparse[rows].mean(axis=0)).ravel()
            outside = np.asarray(sparse[~rows].mean(axis=0)).ravel() if (~rows).any() else np.zeros_like(inside)
            topics.append({"experiment":key,"topic":int(value),"documents":int(rows.sum()),
                           "terms":", ".join(_topic_terms(vocabulary,inside-outside)),"validation":"candidate_unreviewed"})

    for representation, matrix in (("tfidf_svd",tfidf_reduced),("bge_m3",dense_reduced)):
        for count in (8,12):
            label = KMeans(n_clusters=count,n_init=5,random_state=SEED).fit_predict(matrix)
            repeat = KMeans(n_clusters=count,n_init=5,random_state=123).fit_predict(matrix)
            record(representation,"kmeans",count,label,repeat,matrix)
    nmf_args = dict(n_components=8, init="nndsvda", solver="mu", max_iter=160, tol=.003)
    primary = NMF(**nmf_args,random_state=SEED).fit_transform(sparse)
    # A genuinely different initialization checks topic-assignment stability.
    repeat = NMF(**{**nmf_args, "init":"random"},random_state=123).fit_transform(sparse)
    record("tfidf","nmf",8,primary.argmax(axis=1),repeat.argmax(axis=1),tfidf_reduced)
    args = dict(min_cluster_size=25,min_samples=10,metric="euclidean",n_jobs=2,allow_single_cluster=False)
    primary = HDBSCAN(**args).fit_predict(dense_reduced)
    repeat_projection = normalize(PCA(
        n_components=dense_reduced.shape[1], svd_solver="randomized",random_state=123,
    ).fit_transform(dense))
    repeat = HDBSCAN(**args).fit_predict(repeat_projection)
    record("bge_m3","hdbscan",0,primary,repeat,dense_reduced)
    comparison = []
    reference = fitted["tfidf_nmf_8"]
    for key, labels in fitted.items():
        mask = labels>=0
        comparison.append({"experiment":key,"paired_reference":"tfidf_nmf_8","pairs_retained":int(mask.sum()),
                           "ari_vs_nmf_retained":float(adjusted_rand_score(reference[mask],labels[mask]))
                           if mask.sum()>2 and len(np.unique(labels[mask]))>1 else None})
    return {
        "语义聚类比较":pd.DataFrame(summaries).merge(pd.DataFrame(comparison),on="experiment",validate="one_to_one"),
        "语义聚类分配":pd.concat(assignments,ignore_index=True),
        "语义主题候选":pd.DataFrame(topics,columns=["experiment","topic","documents","terms","validation"]),
    }


def _validated_vectors(source, archive, record):
    with np.load(archive,allow_pickle=False) as saved:
        dense = saved["vectors"]
        if not np.array_equal(source.text_id.to_numpy(dtype=str), saved["text_ids"]):
            raise ValueError("Semantic sample does not match the original deterministic selection")
        if not np.array_equal(text_hashes(source),saved["text_hashes"]):
            raise ValueError("Semantic source text does not match the published model input")
    if dense.shape != (len(source),record["embedding_dim"]) or not np.isfinite(dense).all():
        raise ValueError("Invalid embedding array")
    if not np.allclose(np.linalg.norm(dense,axis=1),1.,atol=2e-6,rtol=0.):
        raise ValueError("BGE dense vectors are not L2-normalized")
    return dense


def run_embeddings(clean_docs, logger, artifacts_dir, verify=False):
    folder = Path(artifacts_dir) / MODULE
    record_path = folder / "run.json"
    archive = folder / "vectors.npz"
    if verify:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["status"] != "completed":
            return {RUN_KEY:pd.DataFrame([record])}
        source = select_docs(clean_docs,record["sample_target"])
        if file_sha(archive)!=record["vectors_sha256"]:
            raise ValueError("Semantic embedding artifact failed its SHA-256 check")
        dense = _validated_vectors(source,archive,record)
        logger.info("EMBEDDINGS replay validated %d vectors: SHA-256, sample IDs, input text hashes and unit norm",len(dense))
    else:
        folder.mkdir(parents=True,exist_ok=True)
        path = model_directory("bge-m3")
        record = {"status":"unavailable","model":MODEL_LABEL,
                  "source":"https://huggingface.co/BAAI/bge-m3","inference_data":"local_redacted_reviews",
                  "sample_rule":"unique exact redacted text sampled with seed 42","seed":SEED}
        try:
            import torch

            device,name,total = gpu_details(torch)
            limit = GPU_SAMPLE if device=="cuda" else CPU_SAMPLE
            source = select_docs(clean_docs,limit)
            if len(source)<50:
                raise RuntimeError("Too few usable reviews for embedding clustering")
            fingerprint = model_manifest(path)
            dense, stats = _encode(torch,source,path,device)
            record.update(stats,model_sha256=fingerprint,model_revision=model_revision(path),
                          sample_target=limit,documents=len(source),
                          gpu_name=name,gpu_total_mib=total,
                          pooling="CLS token followed by L2 normalization",status="completed",verification="cached inference replay")
            np.savez_compressed(archive,vectors=dense,text_ids=source.text_id.to_numpy(dtype=str),text_hashes=text_hashes(source))
            record["vectors_sha256"] = file_sha(archive)
        except (ImportError,OSError,RuntimeError) as error:
            record["reason"] = f"{type(error).__name__}: {str(error)[:500]}"
            logger.warning("EMBEDDINGS unavailable: %s",record["reason"])
        record_path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        if record["status"]!="completed":
            return {RUN_KEY:pd.DataFrame([record])}
        dense = _validated_vectors(source,archive,record)
        logger.info("EMBEDDINGS %s n=%d d=%d %.2fs peak_allocated_mib=%s",
                    MODEL_LABEL,len(dense),dense.shape[1],record["inference_seconds"],record["peak_allocated_mib"])
    with threadpool_limits(limits=2):
        result = _cluster(source,dense)
    return {RUN_KEY:pd.DataFrame([record]), **result}
