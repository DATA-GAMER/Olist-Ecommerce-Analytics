"""Local Portuguese text governance, exploratory topic models and complaint rules."""

from collections import Counter
from hashlib import sha256
from html import unescape
from itertools import combinations
from pathlib import Path
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

SEED = 42
SEEDS = (42, 73)
TOPICS = (6, 9, 12)
TOPIC_TRAIN_LIMIT = 10000
TOPIC_AUDIT_LIMIT = 4500
TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)
TAG = re.compile(r"<(?:/?[a-zA-Z][^>]{0,150}|![^>]{0,150})>")
SPACE = re.compile(r"\s+")
NEGATIONS = frozenset("não nao nunca jamais nem sem nada ninguém ninguem tampouco sequer".split())
STOP = frozenset("""
a ao aos aquela aquelas aquele aqueles aquilo as até com como da das de dela delas dele deles
dessa dessas desse desses desta destas deste destes do dos e é ela elas ele eles em entre era essa
essas esse esses esta estas este estes eu foi fomos foram for fosse há isso isto lhe lhes mais mas me
mesma mesmas mesmo mesmos meu meus minha minhas muito muita muitas muitos na nas no nos nossa nossas
nosso nossos num numa o os ou para pela pelas pelo pelos por qual quais quando que quem se seu seus
sua suas são só também tem tinha toda todas todo todos um uma umas uns vai vão já ainda assim
então bem aí aqui ali lá eu você vocês vc vcs ser estar ter fui sido sou estou estamos
""".split()) - NEGATIONS
STRUCTURED_PII = {
    "email": re.compile(r"(?i)\b[\w.!#$%&'*+/=?^\x60{|}~-]+@[\w.-]+\.[a-z]{2,}\b"),
    "url": re.compile(r"(?i)(?:https?:(?:/{1,2})?|www\.)\S+"),
    "cpf_cnpj": re.compile(r"(?<!\d)(?:\d{3}[. ]?\d{3}[. ]?\d{3}[- ]?\d{2}|\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2})(?!\d)"),
    "phone": re.compile(r"(?<![\w\d])(?:\+?55\s*)?(?:\(\d{2}\)|\d{2})[ .-]*\d{4,5}[ .-]?\d{4}(?!\d)"),
    "postcode": re.compile(r"(?<!\d)\d{5}-\d{3}(?!\d)|(?i:\bCEP\s*[:#-]?\s*)\d{8}\b"),
    "cpf_id_or_payment": re.compile(r"(?i)\b(?:rg|cpf|cnpj|pix|protocolo|rastreio|pedido|nota fiscal)\s*(?:n[ºo°.]?\s*)?[:#-]?\s*[a-z]*\d[\w.-]{4,}\b"),
    "long_id": re.compile(r"(?<!\d)\d{6,}(?!\d)"),
    "tracking": re.compile(r"(?i)\b[a-z]{2}\d{9}[a-z]{2}\b"),
    "sensitive_address": re.compile(r"(?i)\b(?:rua|avenida|alameda|travessa|estrada|rodovia)\s+(?:[^\W\d_]+\s+){1,7}(?:n[ºo°.]?\s*)?\d{1,6}\b"),
}
NAME = re.compile(
    r"(?i:\b(?:me chamo|meu nome [eé]|nome do cliente|cliente\s*:|atenciosamente\s*[,.:]?|assinatura\s*:)\s+)"
    r"(?:[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ][a-záàâãéêíóôõúç]+(?:\s+(?:(?:da|de|do|das|dos)\s+)?[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ][a-záàâãéêíóôõúç]+){0,4})"
)
CAPITAL_NAME = re.compile(
    r"\b(?:Ana|Carlos|João|José|Maria|Marcos|Paulo|Pedro|Sandra|Fernanda|Rodrigo|Renata|Jorge|Francisco|"
    r"Patrícia|Claudia|Cláudia|Luciana|Ricardo|Roberto|Lucia|Lúcia|Bruno|Antonio|Antônio|Juliana)"
    r"(?:\s+(?:(?:da|de|do|das|dos)\s+)?[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ][a-záàâãéêíóôõúç]+){1,4}\b"
)
MASK = "[DADO REMOVIDO]"
MASK_RE = re.compile(re.escape(MASK), re.I)

# Patterns identify assertions in review text. They use no score, shipping or merchant metadata.
LABELS = {
    "delivery_delay": ("配送延迟", "明确抱怨送达或发货晚于承诺，或表示持续等待",
                       "仅出现 prazo 或 entrega，或表示提前、未延迟", "Chegou depois do prazo.", "Chegou antes do prazo.",
                       (r"\b(?:atras\w+|demor\w+)\b", r"\b(?:fora|depois|al[eé]m)\s+(?:do|da)\s+prazo\b",
                        r"\bn[aã]o\s+(?:chegou|recebi|entregaram)\s+no\s+prazo\b", r"\b(?:dias|semanas|meses)\s+de\s+espera\b")),
    "not_received": ("未收到商品", "明确表示从未收到整件订单或商品", "收到后发现部分缺少；否定延迟",
                     "Até hoje não recebi o produto.", "Não recebi no prazo, mas chegou hoje.",
                     (r"\b(?:n[aã]o|nunca|nem)\s+(?:(?:me|foi|ter|ainda)\s+){0,2}(?:receb\w+|entregu\w+|entregaram|chegou)\b",
                      r"\b(?:ainda\s+)?(?:n[aã]o\s+)?(?:estou\s+)?aguardando\s+(?:o\s+produto|a\s+entrega)\b",
                      r"\b(?:nada\s+(?:de\s+)?(?:chegou|entrega)|sem\s+receber|consta\s+como\s+entregue.{0,36}n[aã]o)\b")),
    "product_quality": ("商品质量问题", "明确陈述质量差、故障或无法工作", "包装破损但商品无故障",
                        "O aparelho não funciona.", "O aparelho funciona sem problemas.",
                        (r"\b(?:m[aá]|baixa|p[eé]ssima|ruim|fraca)\s+qualidade\b", r"\bqualidade\s+(?:m[aá]|baixa|p[eé]ssima|ruim|fraca)\b",
                         r"\b(?:com|apresenta\w*|veio\s+com)\s+defeito\w*\b",
                         r"\b(?:n[aã]o\s+(?:funcion\w+|lig\w+|carreg\w+)|parou\s+de\s+funcionar)\b",
                         r"\bproduto\s+(?:ruim|p[eé]ssimo|de\s+m[aá]\s+qualidade)\b")),
    "product_damaged": ("商品损坏", "商品本身破裂、受损或缺损", "仅外箱损坏",
                        "O produto chegou quebrado.", "A caixa rasgou, o produto veio intacto.",
                        (r"\b(?:produto|item|pe[cç]a|mercadoria)\b.{0,30}\b(?:quebrad\w+|amassad\w+|danificad\w+|avariad\w+|riscad\w+|rachad\w+)\b",
                         r"\b(?:chegou|veio|recebi)\s+(?:todo\s+|muito\s+)?(?:quebrad\w+|danificad\w+|avariad\w+|rachad\w+)\b")),
    "not_as_described": ("与描述不符", "指出商品与广告、照片、描述不一致", "明确错发别款，仅价格或大小预期不符且未提描述",
                         "O produto é diferente da foto.", "Produto conforme a descrição.",
                         (r"\b(?:diferente|divergente|inferior)\s+d[aoe]\s+(?:an[uú]ncio|descri[cç][aã]o|foto|imagem|propaganda)\b",
                          r"\b(?:n[aã]o\s+(?:corresponde|confere).{0,22}(?:descri[cç][aã]o|an[uú]ncio|foto)|n[aã]o\s+[eé]\s+(?:igual|como).{0,18}(?:anunciad\w+|foto|descri[cç][aã]o))\b")),
    "wrong_product": ("错发商品", "收到错误型号、颜色、商品或尺寸", "明确收到正确商品",
                      "Enviaram o produto errado.", "Recebi o produto certo.",
                      (r"\b(?:produto|cor|modelo|tamanho|item)\s+errad[oa]s?\b",
                       r"\b(?:enviaram|mandaram|recebi|veio)\s+(?:um\s+|uma\s+)?(?:outro\s+produto|outra\s+cor|outro\s+modelo)\b",
                       r"\b(?:diferente|outr\w+)\s+d[aoe]\s+(?:que\s+)?(?:comprei|pedi|pedido|escolhi)\b")),
    "missing_items": ("缺少商品或配件", "明确指出部分已购商品、件数或配件缺失", "整单未收到",
                      "Veio faltando uma peça.", "Recebi todas as peças.",
                      (r"\b(?:veio|chegou|recebi)\s+(?:faltando|incomplet\w+)\b",
                       r"\b(?:faltou|faltaram|faltando|falta de)\s+(?:[oa]s?\s+|uma?\s+)?(?:pe[cç]a\w*|parte\w*|produto\w*|item|itens|acess[oó]rio\w*|componente\w*|unidade\w*)\b",
                       r"\b(?:recebi|veio|chegou)\s+(?:apenas|s[oó]|somente)\s+(?:um|uma|dois|duas|\d+)\b")),
    "packaging": ("包装问题", "明确指出包装缺失、开封、损坏或不充分", "商品损坏且没有包装证据",
                  "A embalagem chegou rasgada.", "Muito bem embalado.",
                  (r"\b(?:mal|pessimamente)\s+embalad\w+\b", r"\bsem\s+(?:embalagem|prote[cç][aã]o)\b",
                   r"\b(?:embalagem|caixa|pacote)\b.{0,32}\b(?:rasgad\w+|amassad\w+|danificad\w+|abert\w+|violad\w+|p[eé]ssim\w+|ruim|fraca)\b")),
    "service_communication": ("服务沟通问题", "明确抱怨无人回复、沟通失效或服务态度", "未提及沟通渠道的配送问题",
                              "Ninguém respondeu às mensagens.", "O atendimento foi excelente.",
                              (r"\b(?:ningu[eé]m|n[aã]o)\s+(?:me\s+)?(?:responde\w+|retorn\w+|atend\w+)\b",
                               r"\bsem\s+(?:resposta|retorno|atendimento)\b",
                               r"\b(?:p[eé]ssimo|mau|ruim)\s+(?:atendimento|suporte)\b",
                               r"\b(?:atendimento|suporte)\s+(?:p[eé]ssimo|ruim|inexistente)\b")),
    "other_complaint": ("其他投诉", "明确表达不满意但无法落入上述具体标签", "空文本、含糊短语和纯赞美",
                        "Foi uma experiência péssima.", "Gostei da compra.",
                        (r"\b(?:decepcion\w+|arrepend\w+|insatisfeit\w+|revoltad\w+)\b",
                         r"\b(?:p[eé]ssim[oa]|horr[ií]vel|lament[aá]vel|absurdo|descaso)\b",
                         r"\b(?:n[aã]o\s+(?:recomendo|gostei)|muito\s+ruim|propaganda\s+enganosa)\b")),
}
ALLOWED_COMPLAINTS = tuple(LABELS)
COMPILED = {label: tuple(re.compile(x,re.I) for x in value[-1]) for label,value in LABELS.items()}
POSITIVE = re.compile(
    r"\b(?:recomendo|excelente|[oó]tim[oa]s?|perfeit[oa]s?|satisfeit[oa]s?|gostei|adorei|amei|tudo\s+certo|"
    r"sem\s+problemas|dentro\s+do\s+prazo|antes\s+do\s+prazo|bem\s+embalad[oa]|boa\s+qualidade)\b",re.I
)
DENIED = re.compile(r"(?:\bn[aã]o\b|\bnunca\b|\bsem\b|\bjamais\b|\bnem\b)\s+(?:(?:teve|houve|estava|foi|h[aá]|"
                    r"ficou|veio|reparei|notei|nenhum|nenhuma|qualquer|um|uma|muito|muita|mesmo|o|a)\s+){0,3}$",re.I)
ARRIVED = re.compile(r"\b(?:mas|por[eé]m|entretanto|finalmente)\b.{0,40}\b(?:chegou|recebi|foi\s+entregue)\b",re.I)
SENTENCE = re.compile(r"[^.!?;]+(?:[.!?;]+|$)")
TOPIC_ANCHORS = {
    "配送时效":("entrega","prazo","chegou","rápida","rápido","atraso","previsto","demorou"),
    "未收到或等待":("recebi","receber","aguardando","não recebi","até hoje"),
    "商品质量评价":("qualidade","defeito","funciona","funcionando","material","decepcionado"),
    "包装及商品损坏":("embalagem","embalado","embalada","quebrado","amassado","caixa"),
    "商品描述与尺寸":("anúncio","descrição","foto","tamanho","cor","diferente","esperava"),
    "推荐与总体评价":("recomendo","gostei","adorei","ótimo","satisfeito","excelente"),
    "服务沟通":("atendimento","contato","resposta","retorno","vendedor"),
    "价格与性价比":("preço","valor","preço bom","custo benefício","barato"),
}


def fold(value):
    return "".join(c for c in unicodedata.normalize("NFD",value.lower()) if not unicodedata.combining(c))


def sanitize(value):
    """Keep no raw corpus artifacts. Fingerprints connect local lineage."""
    raw = "" if pd.isna(value) else str(value)
    s = unicodedata.normalize("NFKC",unescape(raw))
    s = TAG.sub(" ",s)
    s = "".join(" " if unicodedata.category(c)[0]=="C" else c for c in s)
    redactions = 0
    for pattern in (*STRUCTURED_PII.values(),NAME,CAPITAL_NAME):
        s,n = pattern.subn(MASK,s)
        redactions += n
    s = SPACE.sub(" ",re.sub(r"([!?.,;])\1{2,}",r"\1\1",s)).strip()
    return s,redactions,sha256(raw.encode("utf8")).hexdigest()


def tokens(text):
    return [t for t in TOKEN.findall(MASK_RE.sub(" ",text).casefold()) if len(t)>1 and t not in STOP]


def canonical(text):
    return " ".join(TOKEN.findall(fold(MASK_RE.sub(" ",text))))


def validate_prediction(text, prediction):
    """Check schema, allowed taxonomy and verbatim quotes in the local sanitized input."""
    if not isinstance(prediction,dict):
        return False,("not_object",)
    errors=[]
    fields=("complaint_labels","evidence","abstain")
    if set(prediction)!=set(fields):
        errors.append("unexpected_or_missing_keys")
    labels, evidence, abstain=(prediction.get(key) for key in fields)
    if not isinstance(labels,list) or not all(isinstance(x,str) for x in labels):
        errors.append("labels_type")
        labels=[]
    if set(labels)-set(ALLOWED_COMPLAINTS) or len(labels)!=len(set(labels)):
        errors.append("unknown_or_duplicate_label")
    if not isinstance(abstain,bool) or (abstain is True and labels):
        errors.append("abstain_conflict")
    if not isinstance(evidence,list):
        errors.append("evidence_type")
        evidence=[]
    evidenced=set()
    for item in evidence:
        if not isinstance(item,dict) or set(item)!={"label","quote"} or not isinstance(item.get("label"),str):
            errors.append("invalid_evidence_object")
            continue
        label,quote=item.get("label"),item.get("quote")
        if label not in labels or label in evidenced or not isinstance(quote,str) or not quote.strip() or quote not in text:
            errors.append("quote_or_label_mismatch")
        else:
            evidenced.add(label)
    if set(labels)!=evidenced:
        errors.append("unsupported_label")
    return not errors,tuple(errors)


def classify_rules(text):
    """Distinguish explicit complaints, no clear complaint and insufficient evidence."""
    found={}
    explicit_positive=False
    for sentence in SENTENCE.finditer(text):
        clause=sentence.group()
        for match in POSITIVE.finditer(clause):
            explicit_positive |= DENIED.search(clause[:match.start()]) is None
        for label,patterns in COMPILED.items():
            if label in found:
                continue
            for pattern in patterns:
                for match in pattern.finditer(clause):
                    if DENIED.search(clause[:match.start()]) is not None:
                        continue
                    if label=="not_received" and (
                        ARRIVED.search(text[match.end()+sentence.start():]) is not None
                        or re.match(r"\s+(?:no|dentro\s+do)\s+prazo",clause[match.end():],re.I) is not None
                    ):
                        continue
                    if label=="delivery_delay" and re.search(r"\b(?:n[aã]o|nunca|nem|sem)\s+(?:houve\s+|teve\s+)?$",clause[:match.start()],re.I):
                        continue
                    found[label]=match.group()
                    break
                if label in found:
                    break
    if len(found)>1:
        found.pop("other_complaint",None)
    status="complaint_evidence" if found else "explicit_no_clear_complaint" if explicit_positive else "insufficient_evidence"
    output={"complaint_labels":[label for label in ALLOWED_COMPLAINTS if label in found],
            "evidence":[{"label":label,"quote":found[label]} for label in ALLOWED_COMPLAINTS if label in found],
            "abstain":status=="insufficient_evidence"}
    return output,status


def l0_documents(clean):
    rows,statuses,checks=[],[],[]
    for row in clean.itertuples(index=False):
        prediction,status=classify_rules(row.clean_text)
        ok,errors=validate_prediction(row.clean_text,prediction)
        if not ok:
            raise ValueError("Invalid L0 evidence schema: "+",".join(errors))
        rows.extend({"text_id":row.text_id,"complaint_label":item["label"],"quote":item["quote"],
                     "label_source":"L0_portuguese_regex","validation_status":"unverified"}
                    for item in prediction["evidence"])
        statuses.append(status)
        checks.append({"text_id":row.text_id,"method":"L0_portuguese_regex","status":status,"abstain":prediction["abstain"],
                       "label_count":len(prediction["complaint_labels"]),"schema_valid":ok,
                       "all_quotes_exact":all(item["quote"] in row.clean_text for item in prediction["evidence"])})
    bridge=pd.DataFrame(rows,columns=["text_id","complaint_label","quote","label_source","validation_status"])
    detail=pd.DataFrame(checks)
    return bridge, pd.Series(statuses,index=clean.index,dtype="string"), detail


def _vocabulary(max_features, ngrams):
    return CountVectorizer(tokenizer=tokens,token_pattern=None,lowercase=False,ngram_range=ngrams,
                           min_df=3,max_df=.95,max_features=max_features)


def keyword_tables(clean):
    corpus=clean.loc[clean.token_count.gt(0)].reset_index(drop=True)
    cv=_vocabulary(14000,(1,3))
    counts=cv.fit_transform(corpus.clean_text)
    words=cv.get_feature_names_out()
    lengths=np.array([len(x.split()) for x in words])
    idf=TfidfTransformer(sublinear_tf=True).fit_transform(counts)
    unit=counts.copy()
    unit.data[:]=1
    rows=[]
    groups=[("all","all",corpus.index)]
    for field in ("review_score","delay_band","negative_review_flag"):
        groups.extend((field,str(group),sub.index) for group,sub in corpus.groupby(field,dropna=False,sort=True))
    for field,group,ids in groups:
        freq=np.asarray(counts[ids].sum(axis=0)).ravel()
        docs=np.asarray(unit[ids].sum(axis=0)).ravel()
        weight=np.asarray(idf[ids].mean(axis=0)).ravel()
        for ngram in (1,2,3):
            candidates=np.flatnonzero((lengths==ngram)&(docs>0))
            ranked=sorted(candidates,key=lambda i:(-int(docs[i]),-float(weight[i]),str(words[i])))[:30]
            rows.extend({"cohort_field":field,"cohort":group,"ngram":ngram,"rank":rank,"term":words[i],
                         "occurrences":int(freq[i]),"documents_with_term":int(docs[i]),"documents":len(ids),
                         "document_rate":float(docs[i]/len(ids)),"mean_tfidf":float(weight[i])}
                        for rank,i in enumerate(ranked,1))
    valid=corpus.negative_review_flag.isin([0,1])
    bad=corpus.negative_review_flag.eq(1)
    other=valid & ~bad
    negative=np.asarray(unit[bad.to_numpy(dtype=bool, na_value=False)].sum(axis=0)).ravel()
    rest=np.asarray(unit[other.to_numpy(dtype=bool, na_value=False)].sum(axis=0)).ravel()
    n1,n0=int(bad.sum()),int(other.sum())
    a,b=negative,rest
    c,d=n1-a,n0-b
    tested=np.flatnonzero(a+b>=10)
    statistic=((a*d-b*c).astype(float)**2 * (n1+n0)) / np.maximum(1.,(a+b).astype(float)*(c+d)*n0*n1)
    p=chi2.sf(statistic,1)
    sort=tested[np.argsort(p[tested],kind="stable")]
    adj=np.ones(len(words))
    adj[sort]=np.minimum(1,np.minimum.accumulate((p[sort]*len(sort)/np.arange(1,len(sort)+1))[::-1])[::-1])
    odds=((a+.5)*(d+.5))/((c+.5)*(b+.5))
    special=pd.DataFrame({"term":words[tested],"ngram":lengths[tested],"negative_documents_with_term":a[tested],
        "other_documents_with_term":b[tested],"negative_documents":n1,"other_documents":n0,
        "negative_rate":a[tested]/n1,"other_rate":b[tested]/n0,"log_odds_ratio":np.log(odds[tested]),
        "chi_square":statistic[tested],"p_value":p[tested],"fdr_bh":adj[tested]})
    special=special.sort_values(["fdr_bh","log_odds_ratio","term"],ascending=[True,False,True]).reset_index(drop=True)
    return pd.DataFrame(rows),special

def top_indices(row,k):
    return np.argsort(-row,kind="stable")[:k]


def coherence_attachment(matrix):
    binary=matrix.copy().astype(np.int32)
    binary.data[:]=1
    return np.asarray(binary.sum(axis=0)).ravel(), (binary.T @ binary).tocsr(), matrix.shape[0]


def quality_scores(components, cooccurrence):
    df,joint,n=cooccurrence
    top=[top_indices(row,10) for row in components]
    coherence=[]
    for terms in top:
        values=[]
        for left,right in combinations(terms,2):
            together=float(joint[left,right])/n
            marginal=float(df[left])*float(df[right])/n**2
            if not together or not marginal:
                values.append(-1.)
            else:
                values.append(np.log(together/marginal)/max(-np.log(together),1e-8))
        coherence.append(float(np.mean(values)))
    overlap=[len(set(a)&set(b))/len(set(a)|set(b)) for a,b in combinations(top,2)]
    return float(np.mean(coherence)),float(len(set(np.concatenate(top)))/sum(map(len,top))),float(np.mean(overlap))


def fitted_estimator(name,k,seed):
    if name=="NMF":
        return NMF(n_components=k,init="nndsvdar",max_iter=160,tol=.001,random_state=seed)
    return LatentDirichletAllocation(n_components=k,learning_method="online",max_iter=14,batch_size=256,
                                     evaluate_every=-1, random_state=seed,n_jobs=1)


def topic_name(terms):
    scores={}
    words={fold(t) for t in terms[:8]}
    for candidate,anchors in TOPIC_ANCHORS.items():
        matched=sorted(words & {fold(a) for a in anchors})
        if matched:
            scores[candidate]=len(matched),matched
    anchor=max(scores,key=lambda k:scores[k][0]) if scores else "混合文本表达"
    return f"候选·{anchor}（{'、'.join(terms[:3])}）", " | ".join(scores.get(anchor,(0,[]))[1])


def topic_experiments(clean,logger,artifacts_dir):
    usable=clean.index[clean.token_count.ge(2)].to_numpy()
    if len(usable)<160:
        raise ValueError("Traditional topic models need at least 160 usable Portuguese reviews")
    rng=np.random.default_rng(SEED)
    shuffle=rng.permutation(usable)
    n_train=min(TOPIC_TRAIN_LIMIT,max(120,int(len(usable)*.70)))
    train_ix=np.sort(shuffle[:n_train])
    audit_ix=np.sort(shuffle[n_train:n_train+TOPIC_AUDIT_LIMIT])
    if not len(audit_ix):
        raise ValueError("Independent topic coherence sample is unavailable")
    cv=_vocabulary(2300,(1,2))
    train_counts=cv.fit_transform(clean.loc[train_ix,"clean_text"])
    full_counts=cv.transform(clean.clean_text)
    audits=full_counts[audit_ix]
    cooccurrence=coherence_attachment(audits)
    vocab=cv.get_feature_names_out()
    tfidf=TfidfTransformer(sublinear_tf=True).fit(train_counts)
    fitted={}
    indicators=[]
    for model in ("NMF","LDA"):
        fit_matrix=tfidf.transform(train_counts) if model=="NMF" else train_counts
        audit_matrix=tfidf.transform(audits) if model=="NMF" else audits
        for k in TOPICS:
            seed_models=[]
            report=[]
            for seed in SEEDS:
                estimator=fitted_estimator(model,k,seed)
                with warnings.catch_warnings(record=True) as observed:
                    warnings.simplefilter("always",ConvergenceWarning)
                    estimator.fit(fit_matrix)
                memberships=normalize(estimator.transform(audit_matrix),norm="l1")
                comparable=np.asarray(audits.getnnz(axis=1)).ravel()>0
                mass=np.bincount(memberships[comparable].argmax(axis=1),minlength=k)
                coh,div,overlap=quality_scores(estimator.components_,cooccurrence)
                metrics={"model":model,"topics":k,"seed":seed,"train_documents":len(train_ix),"audit_documents":len(audit_ix),
                         "audit_documents_with_vocabulary":int(comparable.sum()),"vocabulary":len(vocab),
                         "coherence_npmi":coh,"term_diversity":div,"between_topic_jaccard":overlap,
                         "minimum_topic_document_share":float(mass.min()/mass.sum()),
                         "fit_iteration_count":int(estimator.n_iter_),
                         "convergence_warning":bool(any(x.category is ConvergenceWarning for x in observed)),
                         "audit_perplexity":float(estimator.perplexity(audit_matrix)) if model=="LDA" else np.nan}
                report.append(metrics)
                seed_models.append(estimator)
                fitted[(model,k,seed)]=estimator
                logger.info("NLP %s K=%s seed=%s train=%s NPMI=%.4f diversity=%.4f",
                            model,k,seed,len(train_ix),coh,div)
            first,second=(normalize(p.components_,norm="l2") for p in seed_models)
            pairs=first@second.T
            ri,ci=linear_sum_assignment(-pairs)
            stability=float(pairs[ri,ci].mean())
            term_matches=[]
            for i,j in zip(ri,ci):
                a,b=set(top_indices(first[i],10)),set(top_indices(second[j],10))
                term_matches.append(len(a&b)/len(a|b))
            for metrics in report:
                metrics["matched_seed_cosine_stability"]=stability
                metrics["matched_seed_term_jaccard"]=float(np.mean(term_matches))
            indicators.extend(report)
    comparison=pd.DataFrame(indicators)
    keywords,assignments,representatives=[],[],[]
    selection=[]
    saved={"count_vectorizer":cv,"tfidf_transformer":tfidf,"estimators":{}}
    frame=clean[["text_id","clean_text"]]
    for model,options in comparison.groupby("model",sort=True):
        agg=options.groupby("topics").agg(
            npmi=("coherence_npmi","mean"),diversity=("term_diversity","mean"),
            overlap=("between_topic_jaccard","mean"),stability=("matched_seed_cosine_stability","mean"),
            min_share=("minimum_topic_document_share","min")).reset_index()
        rank_sum=(agg.npmi.rank(ascending=False,method="min")+agg.diversity.rank(ascending=False,method="min")
                  +agg.overlap.rank(method="min")+agg.stability.rank(ascending=False,method="min")
                  +agg.min_share.rank(ascending=False,method="min"))
        agg["selection_rank_sum"]=rank_sum
        agg["allows_k"]=agg.min_share.ge(.01)
        best=agg.sort_values(["allows_k","selection_rank_sum","topics"],ascending=[False,True,True]).iloc[0]
        k=int(best.topics)
        est=fitted[(model,k,SEED)]
        saved["estimators"][model]=est
        selection.extend({"model":model,**row._asdict(),"is_selected":int(row.topics==k),
                          "selection_rule":"mean ranks: coherence, diversity, overlap, seed stability and minimum topic representation"}
                         for row in agg.itertuples(index=False))
        matrix=tfidf.transform(full_counts) if model=="NMF" else full_counts
        memberships=normalize(est.transform(matrix),norm="l1")
        valid=np.asarray(full_counts.getnnz(axis=1)).ravel()>0
        eligible=clean.token_count.ge(2).to_numpy()&valid&(memberships.sum(axis=1)>0)
        winner=memberships.argmax(axis=1)
        top_score=memberships[np.arange(len(frame)),winner]
        for i,topic in enumerate(est.components_):
            label=f"{model}_{i+1:02d}"
            indices=top_indices(topic,12)
            top_words=list(vocab[indices])
            name,anchors=topic_name(top_words)
            for rank,j in enumerate(indices,1):
                keywords.append({"model":model,"topic_id":label,"candidate_topic_name":name,"name_evidence":anchors,
                                 "rank":rank,"term":vocab[j],"term_weight":float(topic[j]),
                                 "selected_topics":k,"model_seed":SEED,"validation_status":"candidate_unverified"})
            mask=eligible&(winner==i)
            for index in np.flatnonzero(mask):
                assignments.append({"text_id":frame.text_id.iloc[index],"model":model,"topic_id":label,
                                    "candidate_topic_name":name,"topic_weight":float(top_score[index]),
                                    "validation_status":"candidate_unverified"})
            example_ix=np.flatnonzero(mask)
            example_ix=example_ix[np.argsort(-top_score[example_ix],kind="stable")][:6]
            representatives.extend({"model":model,"topic_id":label,"candidate_topic_name":name,
                                    "rank":rank,"text_id":frame.text_id.iloc[index],"topic_weight":float(top_score[index]),
                                    "redacted_excerpt":frame.clean_text.iloc[index][:145]}
                                   for rank,index in enumerate(example_ix,1))
    # Artifact contains model coefficients and vectorizers. No training documents are retained.
    import joblib
    artifacts_dir.mkdir(parents=True,exist_ok=True)
    joblib.dump(saved,artifacts_dir/"portuguese_topic_models.joblib",compress=3)
    return {"传统主题模型比较":comparison,"传统主题稳定性与选择":pd.DataFrame(selection),
            "传统主题关键词":pd.DataFrame(keywords),"文本主题分配":pd.DataFrame(assignments),
            "主题代表评价":pd.DataFrame(representatives)}


def annotation_split(clean, complaints):
    """Select diverse text, then keep exact and near-duplicate groups together."""
    pool=clean.loc[clean.token_count.gt(0)].copy().reset_index(drop=True)
    if len(pool)<3:
        raise ValueError("Annotation sampling needs at least three usable documents")
    tags=complaints.groupby("text_id").complaint_label.agg(tuple)
    tally=complaints.complaint_label.value_counts().to_dict()
    choices=pool.text_id.map(tags)
    samples=[]
    for outcomes in choices:
        labels=outcomes if isinstance(outcomes,tuple) else ()
        samples.append(("multi" if len(labels)>1 else min(labels,key=lambda x:tally[x]) if labels else "no_signal"))
    pool["_proxy_mix"]=samples
    pool["_length"]=pd.cut(pool.token_count,[0,3,8,20,np.inf],labels=["short","medium","long","very_long"]).astype(str)
    pool["_normalize"]=pool.clean_text.map(canonical)
    proxy_size=pool.groupby("_proxy_mix").text_id.transform("size")
    score_size=pool.groupby("review_score").text_id.transform("size")
    length_size=pool.groupby("_length").text_id.transform("size")
    purchase_groups=pool.primary_category_id.astype("string").fillna("unknown")
    cat_size=purchase_groups.map(purchase_groups.value_counts()).astype(float)
    binary=pool.late_delivery_flag.astype("string").fillna("unknown")
    late_size=binary.map(binary.value_counts()).astype(float)
    mass=np.power(proxy_size,-.35)*np.power(score_size,-.2)*np.power(length_size,-.15)*np.power(cat_size,-.10)*np.power(late_size,-.12)
    rng=np.random.default_rng(SEED)
    sample_size=min(800,len(pool))
    chosen=np.sort(rng.choice(len(pool),size=sample_size,replace=False,p=np.asarray(mass/mass.sum(),dtype=float)))
    sample=pool.iloc[chosen].copy().reset_index(drop=True)
    texts=sample._normalize.to_list()
    parent=list(range(sample_size))

    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i

    def union(i,j):
        aa,bb=find(i),find(j)
        if aa!=bb:
            parent[max(aa,bb)]=min(aa,bb)

    exact={}
    for i,t in enumerate(texts):
        compact=t.replace(" ","")
        if compact in exact:
            union(i,exact[compact])
        else:
            exact[compact]=i
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectors=TfidfVectorizer(analyzer="char",ngram_range=(2,4),min_df=1,norm="l2").fit_transform(texts)
    similarity=(vectors@vectors.T).tocoo()
    for i,j,s in zip(similarity.row,similarity.col,similarity.data):
        if i<j and s>=.87:
            union(int(i),int(j))
    group_index=[find(i) for i in range(sample_size)]
    sample["near_duplicate_group"]=["G"+sha256(texts[i].encode("utf8")).hexdigest()[:14] for i in group_index]
    strata=(sample.review_score.astype("string").fillna("?")+"|"+sample.late_delivery_flag.astype("string").fillna("?")
            +"|"+sample._length.astype("string")).tolist()
    large=Counter(sample.near_duplicate_group)
    split_names=("development","validation","test")
    shares=np.array([.50,.25,.25])
    groups=list(sample.groupby("near_duplicate_group",sort=True))
    ties={key:float(rng.random()) for key,_ in groups}
    groups.sort(key=lambda pair:(-large[pair[0]],ties[pair[0]],pair[0]))
    targets=Counter(strata)
    split_sizes=np.zeros(3)
    seen=[Counter() for _ in split_names]
    destination={}
    for group,rows in groups:
        counts=Counter(strata[i] for i in rows.index)
        size_cost=(2*split_sizes+len(rows))/(sample_size*shares)
        strata_cost=np.array([sum(num*(2*seen[s][bucket]+num)/(targets[bucket]*shares[s]) for bucket,num in counts.items())
                              /len(rows) for s in range(3)])
        chosen_idx=int(np.argmin(.65*size_cost+.35*strata_cost))
        destination[group]=split_names[chosen_idx]
        split_sizes[chosen_idx]+=len(rows)
        seen[chosen_idx].update(counts)
    sample["annotation_split"]=sample.near_duplicate_group.map(destination)
    group_isolation=sample.groupby("near_duplicate_group").annotation_split.nunique().eq(1).all()
    if not group_isolation:
        raise ValueError("A duplicate group crosses annotation partitions")
    split_ids=sample.annotation_split.to_list()
    cross=[float(s) for i,j,s in zip(similarity.row,similarity.col,similarity.data)
           if i<j and split_ids[i]!=split_ids[j]]
    max_cross=max(cross,default=0.)
    if max_cross>=.87:
        raise ValueError("Near-duplicate rule failed to isolate the annotation partitions")
    sample["annotation_id"]=["PT"+sha256(("phase10_annotation:"+str(k)).encode("utf8")).hexdigest()[:18]
                              for k in sample.text_id]
    mapping=sample[["annotation_id","text_id","annotation_split","near_duplicate_group"]].sort_values(
        ["annotation_split","annotation_id"]).reset_index(drop=True)
    queue=sample[["annotation_id","annotation_split","clean_text"]].rename(
        columns={"clean_text":"portuguese_redacted_review"}).sort_values(["annotation_split","annotation_id"]).reset_index(drop=True)
    text=queue.portuguese_redacted_review
    possible_formula=text.str.match(r"^[=+@-]")
    queue["portuguese_redacted_review"]=text.mask(possible_formula,"'"+text)
    for column in ("chinese_auxiliary_gloss","manual_complaint_labels","manual_evidence_quotes","manual_abstain",
                   "annotator","adjudicator","annotation_notes"):
        queue[column]=""
    description=sample.groupby(["annotation_split","review_score","late_delivery_flag","_length"],dropna=False).size().rename(
        "documents").reset_index().rename(columns={"_length":"text_length_group"})
    method=pd.DataFrame([{"documents":len(queue),"duplicate_groups":len(large),"partitions":sample.annotation_split.nunique(),
                          "max_cross_partition_char_tfidf_cosine":max_cross,"near_duplicate_threshold":.87,
                          "gold_label_count":0,"state":"pending_manual_gold","seed":SEED,
                          "sampling":"stratification by scores, delay, Portuguese lengths, category and weak L0 multiplicity/rarity without exporting weak labels into queue"}])
    return {"人工待标注评价":queue,"人工标注样本映射":mapping,"人工标注数据集构成":description,"人工样本隔离审计":method}


def rules_definitions():
    return pd.DataFrame([{"complaint_label":label,"name_cn":title,"definition":include,
                          "exclusion":exclude,"illustrative_positive_pt":positive,"illustrative_negative_pt":negative,
                          "regex_rules":" | ".join(patterns),"validation_status":"unverified"}
                         for label,(title,include,exclude,positive,negative,patterns) in LABELS.items()])


def _clean_docs(documents):
    if documents.text_id.duplicated().any():
        raise ValueError("Text input must be unique by text_id")
    base=documents.sort_values("text_id",kind="stable").reset_index(drop=True)
    rows=pd.DataFrame([sanitize(x) for x in base.review_text],columns=["clean_text","redaction_hits","raw_text_sha256"])
    rows["token_count"]=[len(tokens(t)) for t in rows.clean_text]
    rows["contains_negation"]=[int(any(t in NEGATIONS for t in tokens(x))) for x in rows.clean_text]
    rows["template_key"]=[sha256(canonical(x).encode("utf8")).hexdigest() for x in rows.clean_text]
    rows["clean_text_sha256"]=[sha256(x.encode("utf8")).hexdigest() for x in rows.clean_text]
    rows["language_hint"]=["pt_lexical_signal" if any(t in (STOP|NEGATIONS)
                           for t in TOKEN.findall(fold(MASK_RE.sub(" ",s)))) else "undetermined" for s in rows.clean_text]
    rows["is_exact_or_template_repeat"]=rows.template_key.duplicated(keep=False)&rows.token_count.gt(0)
    return pd.concat([base.drop(columns=["review_text"]),rows],axis=1)


def _quality(clean):
    summarized=[]
    for field,group in [("总体",clean), *clean.groupby("review_time_order",dropna=False,sort=True)]:
        summarized.append({"cohort":field,"text_documents":len(group),"usable_tokens":int(group.token_count.gt(0).sum()),
                           "very_short_text":int(group.token_count.le(2).sum()),
                           "normalized_empty_text":int(group.clean_text.eq("").sum()),
                           "docs_with_pii_redaction":int(group.redaction_hits.gt(0).sum()),
                           "pii_redactions":int(group.redaction_hits.sum()),
                           "contains_negation":int(group.contains_negation.sum()),
                           "repeat_or_template_docs":int(group.is_exact_or_template_repeat.sum()),
                           "negation_removed_from_stop_words":int(NEGATIONS.isdisjoint(STOP)),
                           "source_portuguese_hint":int(group.language_hint.eq("pt_lexical_signal").sum())})
    # Token check is deliberately independent of the stopword filtering pipeline.
    preserved=all(set(TOKEN.findall(MASK_RE.sub(" ",text).casefold())) & NEGATIONS <= set(tokens(text))
                  for text in clean.clean_text)
    return pd.DataFrame(summarized),bool(preserved)


def run_nlp(documents,logger,artifacts_dir):
    """Run traditional analysis on local, strictly selected textual records."""
    clean=_clean_docs(documents)
    bridge,status,technical=l0_documents(clean)
    clean["rule_status"]=status
    quality,negation=_quality(clean)
    if not negation:
        raise ValueError("A Portuguese negation token was removed")
    quality["negation_sample_audit_pass"]=negation
    # These columns make redacted views traceable without exposing the original body or identifiers in a sample.
    lineage=clean[["text_id","raw_text_sha256","clean_text_sha256","token_count","redaction_hits","contains_negation",
                   "is_exact_or_template_repeat","rule_status"]].copy()
    with threadpool_limits(limits=2):
        terms,specific=keyword_tables(clean)
        topics=topic_experiments(clean,logger,artifacts_dir)
        annotation=annotation_split(clean,bridge)
    selected=topics["文本主题分配"].pivot(index="text_id",columns="model",values="topic_id")
    for model in ("NMF","LDA"):
        clean[model.lower()+"_topic_id"]=clean.text_id.map(selected[model])
    outputs={"葡萄牙语评价文本质量":quality,"文本脱敏与指纹映射":lineage,
             "关键词与短语":terms,"差评特异性关键词":specific,"投诉标签定义":rules_definitions(),
             "L0结构化技术检查":technical,"L0投诉候选明细":bridge,**topics,**annotation}
    outputs.update(complaint_summaries(clean,bridge))
    write_annotation_guide(artifacts_dir)
    logger.info("NLP strict texts=%s rule label bridges=%s docs with redaction=%s training annotation candidates=%s",
                len(clean),len(bridge),int(clean.redaction_hits.gt(0).sum()),len(annotation["人工待标注评价"]))
    return outputs,clean,bridge

def complaint_summaries(clean,bridge):
    all_counts=clean.groupby("purchase_month",dropna=False).text_id.count()
    monthly=bridge.merge(clean[["text_id","purchase_month"]],on="text_id",validate="many_to_one").groupby(
        ["purchase_month","complaint_label"]).size().rename("reports").reset_index()
    monthly["text_orders"]=monthly.purchase_month.map(all_counts)
    monthly["share_of_text_orders"]=monthly.reports/monthly.text_orders
    late_counts=clean.groupby("late_delivery_flag",dropna=False).text_id.count()
    logistics=bridge.merge(clean[["text_id","late_delivery_flag"]],on="text_id",validate="many_to_one").groupby(
        ["late_delivery_flag","complaint_label"],dropna=False).size().rename("reports").reset_index()
    logistics["text_orders"]=logistics.late_delivery_flag.map(late_counts)
    logistics["share_of_text_orders"]=logistics.reports/logistics.text_orders
    frequencies=bridge.complaint_label.value_counts()
    pairs=Counter()
    for _, rows in bridge.groupby("text_id",sort=False):
        labels=sorted(rows.complaint_label.unique())
        pairs.update((a,b) for a,b in combinations(labels,2))
    cooccurrence=[]
    for a in ALLOWED_COMPLAINTS:
        for b in ALLOWED_COMPLAINTS:
            hit=int(frequencies.get(a,0)) if a==b else pairs.get(tuple(sorted([a,b])),0)
            cooccurrence.append({"complaint_a":a,"complaint_b":b,"same_text_orders":hit,
                                 "text_orders":len(clean),"share_of_all_text_orders":hit/len(clean)})
    names={key:v[0] for key,v in LABELS.items()}
    overview=pd.DataFrame([{"complaint_label":key,"name_cn":names[key],"reports":int(frequencies.get(key,0)),
                            "text_orders":len(clean),"share_of_text_orders":frequencies.get(key,0)/len(clean),
                            "label_source":"L0_portuguese_regex","validation_status":"unverified"}
                           for key in ALLOWED_COMPLAINTS])
    return {"L0投诉主题占比":overview,"L0投诉月度变化":monthly,"L0投诉与配送完成结果":logistics,
            "L0投诉共现矩阵":pd.DataFrame(cooccurrence)}


def write_annotation_guide(folder):
    lines=[
       "# 葡萄牙语评价人工标注指南",
       "",
       "标注集来自截至 2018-07-31 已可得的客户文本，预先遮盖了常见身份信息。文本和标注限项目本地使用。",
       "评价反映消费者陈述。只根据文本中明确表达的投诉标注，并记录支持标签的原文片段。",
       "先独立理解葡萄牙语原句。可在辅助释义栏记录人工翻译，保持否定、对象、时间范围和不确定性。",
       "",
       "## 标注步骤",
       "",
       "1. 阅读完整评价。每个明确投诉选一个允许标签，存在多个投诉可多选。",
       "2. 为每个标签复制支持判断的最短完整原文片段。保留标点、大小写和否定词。用标签和证据对应的 JSON 对象记录原文。",
       "部分文本开头附加单引号以保护电子表格。摘录引文时跳过该保护字符。",
       "3. 文本明确正面或仅说明无问题时，标签栏填写 []，无法判断栏填写 false。",
       "4. 文本不完整、意义含糊、混合语言无法理解或证据不足时，标签栏填写 []，无法判断栏填写 true，并注明原因。",
       "5. 分清商品缺件与整单未收到，包装损坏与商品损坏，以及对广告描述的差异与明确错发。根据文本判断同一事故能否支持多个标签。",
       "6. 保留数据集划分。开发集用于修订指南，验证集用于方法选择。锁定测试集在方法冻结前由无预测输出的标注者独立完成。",
       "7. 两位标注者可分别记录标签和证据，有争议时由独立复核者记录最终决定。当前工件没有人工金标准或一致性结果。",
       "",
       "## 标签定义和示例",
       "",
       "下列例句是为说明规则所编写的示例。候选预测不应作为锁定测试标注参考。",
       "",
       "| 标签代码 | 中文 | 纳入 | 排除 | 正例 | 反例 |",
       "| --- | --- | --- | --- | --- | --- |",
    ]
    for tag,(name,include,exclude,positive,negative,_) in LABELS.items():
        lines.append("| "+" | ".join([tag,name,include,exclude,positive,negative])+" |")
    lines.extend(["","## 正式评测约定","","取得真实人工标签后，在相同锁定测试样本上计算 micro-F1、macro-F1、完全匹配、Hamming loss、拒判覆盖和证据支持率。各方法配对复用样本并报告 Bootstrap 区间。无监督主题模型单独使用一致性、稳定性等指标。",""])
    (folder/"10_人工标注指南.md").write_text("\n".join(lines),encoding="utf8")


def generate_figures(outputs,folder):
    from importlib import import_module
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style=import_module("05_user_analysis_charts")
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    style._chinese_font()
    names={key:description[0] for key,description in LABELS.items()}
    paths=[]

    def save(fig,name,detail):
        style._footer(fig,detail)
        path=folder/name
        style._save(fig,path)
        paths.append(path)

    specific=outputs["差评特异性关键词"]
    bounds=specific.loc[(specific.fdr_bh.lt(.05)&specific.log_odds_ratio.gt(0)&specific.negative_documents_with_term.ge(20))]
    words=bounds.nlargest(16,"log_odds_ratio").sort_values("log_odds_ratio")
    fig,ax=plt.subplots(figsize=(11.6,7))
    fig.subplots_adjust(left=.29,right=.94,top=.81,bottom=.14)
    style._header(fig,"葡萄牙语差评特异性关键词","严格确认送达评价文本 · 评分 1–2 与其他有效评分")
    style._style_axes(ax,"x")
    ax.barh(words.term,words.log_odds_ratio,color=style.BLUE)
    ax.set_xlabel("文档出现优势比的自然对数（0.5 平滑）")
    save(fig,"12_葡萄牙语差评关键词.png","词语在至少 20 份差评出现，BH-FDR < 0.05，按文档级效应量展示。")

    topic=outputs["传统主题关键词"].query("model=='NMF'")
    selected=list(topic.topic_id.drop_duplicates())
    n=len(selected)
    fig,axes=plt.subplots(int(np.ceil(n/3)),3,figsize=(14,3.0*int(np.ceil(n/3))+1.3),squeeze=False)
    fig.subplots_adjust(left=.18,right=.97,top=.81,bottom=.12,hspace=.73,wspace=.85)
    style._header(fig,"NMF 候选主题的葡萄牙语关键词","严格评价文本 · 最高权重词 · 模型种子 42")
    for code,ax in zip(selected,axes.flat):
        subset=topic.loc[topic.topic_id.eq(code)].sort_values("rank").head(4).iloc[::-1]
        ax.barh(subset.term,subset.term_weight,color=style.TEAL)
        ax.set_title(code,fontsize=10)
        ax.tick_params(labelsize=7)
        style._style_axes(ax,"x")
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    save(fig,"13_传统主题关键词权重.png","图中为 TF-IDF + NMF 权重。LDA 的候选主题、模型种子对齐和代表性片段见 CSV。")

    overview=outputs["L0投诉主题占比"].sort_values("reports")
    monthly=outputs["L0投诉月度变化"]
    fig,(bar,lines)=plt.subplots(1,2,figsize=(14.2,7))
    fig.subplots_adjust(left=.16,right=.96,top=.79,bottom=.22,wspace=.40)
    style._header(fig,"投诉候选主题占比及月度变化","严格评价 · 葡语 L0 规则候选 · 同一文本可同时命中多类")
    style._style_axes(bar,"x")
    bar.barh(overview.name_cn,100*overview.share_of_text_orders,color=style.BLUE)
    bar.set_xlabel("占全部有效文本订单（%）")
    style._style_axes(lines)
    colors=[style.BLUE,style.TEAL,"#c15f2b","#926bb1"]
    for name,color in zip(overview.nlargest(4,"reports").complaint_label,colors):
        seq=monthly.loc[monthly.complaint_label.eq(name)].sort_values("purchase_month")
        lines.plot(seq.purchase_month,100*seq.share_of_text_orders,label=names[name],color=color)
    lines.set_ylabel("占当月有效文本订单（%）")
    lines.set_xlabel("下单月")
    lines.tick_params(axis="x",rotation=55,labelsize=7)
    lines.legend(fontsize=8)
    save(fig,"14_投诉主题占比及月度变化.png","主题仅表示文本中被规则捕获的陈述，多个投诉占比可重叠。")

    logistics=outputs["L0投诉与配送完成结果"].dropna(subset=["late_delivery_flag"])
    values=logistics.pivot(index="complaint_label",columns="late_delivery_flag",values="share_of_text_orders").reindex(ALLOWED_COMPLAINTS)
    fig,ax=plt.subplots(figsize=(9.6,7.5))
    fig.subplots_adjust(left=.26,right=.89,top=.79,bottom=.16)
    style._header(fig,"投诉候选与实际配送时效","严格评价 · 按该配送分组中有文本的订单数计算")
    matrix=100*values.to_numpy(dtype=float)
    graph=ax.imshow(matrix,aspect="auto",cmap="Blues")
    ax.set_yticks(range(len(values)),labels=[names[k] for k in values.index])
    ax.set_xticks(range(len(values.columns)),labels=["实际逾期" if int(k)==1 else "准时或提前" for k in values.columns])
    for i,row in enumerate(matrix):
        for j,v in enumerate(row):
            if np.isfinite(v):
                ax.text(j,i,f"{v:.2f}%",ha="center",va="center",color="white" if v>np.nanmax(matrix)*.57 else "#12314b")
    fig.colorbar(graph,ax=ax,fraction=.045,pad=.10,label="候选投诉订单占比（%）")
    save(fig,"15_投诉主题与物流关联热力图.png","列按实际结果分组，识别过程只使用文本。表中数值可用于回看关联。")

    comparisons=outputs["L0投诉共现矩阵"]
    pairs=comparisons.pivot(index="complaint_a",columns="complaint_b",values="same_text_orders").reindex(
        index=ALLOWED_COMPLAINTS,columns=ALLOWED_COMPLAINTS)
    pairs=pairs.to_numpy(dtype=float)
    np.fill_diagonal(pairs,np.nan)
    fig,ax=plt.subplots(figsize=(12.2,10))
    fig.subplots_adjust(left=.26,right=.90,top=.82,bottom=.23)
    style._header(fig,"葡萄牙语投诉候选共现矩阵",
                  f"严格评价 · {int(comparisons.text_orders.iloc[0]):,} 笔有文本订单")
    graph=ax.imshow(pairs,aspect="equal",cmap="Blues")
    labels=[names[k] for k in ALLOWED_COMPLAINTS]
    ax.set_yticks(range(len(labels)),labels=labels)
    ax.set_xticks(range(len(labels)),labels=labels,rotation=55,ha="right")
    for i,row in enumerate(pairs):
        for j,v in enumerate(row):
            if np.isfinite(v) and v>0:
                ax.text(j,i,str(int(v)),ha="center",va="center",fontsize=7,
                        color="white" if v>np.nanmax(pairs)*.57 else "#12314b")
    fig.colorbar(graph,ax=ax,fraction=.04,pad=.065,label="同时命中的文本订单数")
    save(fig,"16_投诉共现矩阵.png","空白对角线代表同一标签。重复多标签在订单粒度去重。")
    return paths
