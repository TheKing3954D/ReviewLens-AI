"""Frozen-model XAI on a private, locked validation cohort."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import heapq
import json
from pathlib import Path
import re
import resource
import sys
import tempfile
from time import perf_counter

import joblib
import numpy as np
import pyarrow.parquet as pq
from scipy.special import softmax
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_distances

from reviewlens.data.prepare_archive import sha256_file

ROOT = Path("artifacts/task12")
MODEL = Path("models/distilbert-200k")
LOG = Path("runs/phase3a/200000")
DATA = Path("data/interim/phase3c-kaggle-private")
SEED = 4212
WORDS = re.compile(r"\S+")
SELECTION = "Validation only, unique businesses, deterministic candidate queues and marginal balancing"


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write(path, value):
    import os
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(value, out, sort_keys=True, indent=2, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, path)


def verify_models():
    best = read(MODEL / "best.json")
    lr = read(LOG / "metrics.json")
    hashes = {str(MODEL / f): d for f, d in best["checkpoint"]["files"].items()}
    hashes[str(LOG / "pipeline.joblib")] = lr["pipeline_sha256"]
    hashes[str(DATA / "manifest.json")] = "72e1c9df5aea49ce7b7c3f4612024282477c0f2f555c686b88192bbf79290450"
    for name, expected in hashes.items():
        require(sha256_file(Path(name)) == expected, f"Frozen artifact differs: {name}")
    for name in ("train.parquet", "validation.parquet"):
        path = DATA / name
        expected = read(DATA / "manifest.json")["files"][name]["sha256"]
        require(sha256_file(path) == expected, f"Payload differs: {name}")
        hashes[str(path)] = expected
    return hashes


class Models:
    def __init__(self, device):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        self.torch, self.device = torch, device
        torch.set_num_threads(3)
        require(device != "mps" or torch.backends.mps.is_available(), "MPS is unavailable")
        self.lr = joblib.load(LOG / "pipeline.joblib")
        self.tf, self.clf = self.lr.named_steps["tfidf"], self.lr.named_steps["rating"]
        require(list(self.clf.classes_) == [1, 2, 3, 4, 5], "Unexpected LR classes")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
        self.net = AutoModelForSequenceClassification.from_pretrained(
            MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        ).to(device).eval()
        require(self.net.config.id2label == {i: str(i + 1) for i in range(5)}, "Unexpected DistilBERT classes")
        self.batch = 32

    def inference(self, encoded):
        result = []
        for i in range(0, len(encoded), self.batch):
            batch = self.tokenizer.pad(encoded[i:i+self.batch], return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                result.extend(self.net(**batch).logits.detach().cpu().numpy())
        return np.asarray(result, dtype=float)

    def texts(self, texts):
        encoded = self.tokenizer(texts, max_length=256, truncation=True)
        inputs = [{"input_ids": v} for v in encoded["input_ids"]]
        return {"lr": self.lr.predict_proba(texts), "bert": softmax(self.inference(inputs), axis=1)}


def make_pool(models):
    """Recover verified saved predictions and aligned development-cache business metadata."""
    sys.path.insert(0, str(Path("deployment/kaggle-phase3c")))
    from task07_audit import restored_batches
    from reviewlens.supervised.transformer_data import TransformerData

    dev = TransformerData(Path("data/interim/phase3a-development"), Path("configs/phase3a-gate.json"),
                          Path("data/interim/phase2"))
    from itertools import chain
    businesses = chain.from_iterable(zip(ids, b["business_id"].to_pylist(), b["word_count"].to_pylist(),
                                          strict=True) for ids, b in dev.aligned_validation(4096))
    heaps = defaultdict(list)
    for batch, predictions in restored_batches():
        for uid, body, true, lr, bert in zip(batch["review_id"], batch["text"], batch["stars"],
                                              predictions["logistic"], predictions["distilbert"], strict=True):
            key, business, words = next(businesses)
            require(key == uid, "Business identity misalignment")
            code = int(digest([SEED, key])[:14], 16)
            # Separately seed candidates across true/predicted class and ordinal error distances.
            strata = (true, bert, min(2, abs(true-lr)), 0 if words < 50 else 1 if words < 120 else 2)
            item = (-code, key, {"review_id": key, "business": business, "words": words, "text": body,
                               "stars": true, "lr": lr, "bert": bert})
            heap = heaps[strata]
            if len(heap) < 10:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
    require(next(businesses, None) is None, "Incomplete validation business reconciliation")
    pool = [x[2] for heap in heaps.values() for x in heap]
    pool.sort(key=lambda r: digest([SEED, r["review_id"]]))
    p = models.texts([r["text"] for r in pool])
    consistent, excluded = [], []
    for i, row in enumerate(pool):
        require(row["lr"] == int(np.argmax(p["lr"][i])) + 1, "Frozen LR differs from saved prediction")
        if row["bert"] != int(np.argmax(p["bert"][i])) + 1:
            gap = float(max(p["bert"][i]) - p["bert"][i][row["bert"]-1])
            excluded.append({"review_id": row["review_id"], "historical_margin": gap})
            continue
        for name in p:
            row[f"{name}_prob"] = p[name][i].tolist()
        consistent.append(row)
    write(ROOT/"candidate-alignment.json", {"screened": len(pool), "admitted": len(consistent),
                                           "excluded": excluded})
    require(len(excluded) <= .02*len(pool) and all(r["historical_margin"] < .005 for r in excluded),
            "Historical and local predictions differ beyond the near-tie tolerance")
    return consistent


def characteristics(r):
    out = [f"truth-{r['stars']}", f"length-{0 if r['words']<50 else 1 if r['words']<120 else 2}"]
    for m in ("lr", "bert"):
        err = abs(r["stars"]-r[m])
        prob = max(r[m+"_prob"])
        out += [f"{m}-pred-{r[m]}", f"{m}-err-{min(err,2)}",
                f"{m}-confidence-{0 if prob < .60 else 1 if prob < .80 else 2}"]
        if err and prob >= .80:
            out.append(f"{m}-high-confidence-error")
    return out


def pick(pool, count, blocked=()):
    usage, used = Counter(), set(blocked)
    candidates = [(r, characteristics(r)) for r in pool]
    picked = []
    for _ in range(count):
        item = min((p for p in candidates if p[0]["business"] not in used),
                   key=lambda p: (sum(usage[k]/(2 if "-err-" in k else 1)
                                      for k in p[1])/len(p[1]), digest([SEED, p[0]["review_id"]])))
        row, keys = item
        picked.append(row)
        used.add(row["business"])
        usage.update(keys)
    return picked


def make_background(models):
    # Lowest stable-hash training records, independent of validation.
    heap = []
    for batch in pq.ParquetFile(DATA / "train.parquet").iter_batches(columns=["review_id", "text"]):
        for row in batch.to_pylist():
            key = row["review_id"]
            item = (-int(digest([SEED, "background", key])[:14], 16), key, row["text"])
            if len(heap)<512:
                heapq.heappush(heap,item)
            elif item>heap[0]:
                heapq.heapreplace(heap,item)
    return {"ids":[x[1] for x in sorted(heap)],
            "mean": np.asarray(models.tf.transform([x[2] for x in sorted(heap)]).mean(axis=0)).ravel().tolist()}


def groups(text, end, cap):
    parts = [(m.start(), min(m.end(), end)) for m in WORDS.finditer(text) if m.start() < end]
    if len(parts) <= cap:
        return parts
    return [(parts[block[0]][0],parts[block[-1]][1])
            for block in np.array_split(np.arange(len(parts)),cap)]


def perturb(text, spans, mask):
    chars = list(text)
    for (a,b), keep in zip(spans,mask,strict=True):
        if not keep:
            chars[a:b] = " "*(b-a)
    return "".join(chars)


class Instance:
    def __init__(self, models, row, cap):
        self.models, self.row = models, row
        self.text = row["text"]
        enc = models.tokenizer(self.text,max_length=256,truncation=True,return_offsets_mapping=True)
        self.ids = np.asarray(enc["input_ids"])
        offsets = enc["offset_mapping"]
        self.end = max(b for a,b in offsets)
        self.truncated = len(models.tokenizer(self.text,verbose=False)["input_ids"])>256
        self.spans = groups(self.text,self.end,cap)
        require(self.spans and len(self.ids)<=256,"No visible features")
        self.token_group = np.asarray([next((i for i,(a,b) in enumerate(self.spans) if a<d and b>c), -1)
                                       if d>c else -1 for c,d in offsets])
        require(all(g>=0 for g,(a,b) in zip(self.token_group,offsets,strict=True) if b>a), "Tokenizer offset misalignment")
        self.token_offsets = [(int(a),int(b)) for a,b in offsets]
        self.n = len(self.spans)

    def predict(self, method, masks, *, probabilities):
        if method == "lr":
            texts = [perturb(self.text,self.spans,m) for m in masks]
            return self.models.lr.predict_proba(texts) if probabilities else self.models.lr.decision_function(texts)
        visible = self.token_group>=0
        features = self.token_group[visible]
        encoded = []
        for mask in masks:
            ids = self.ids.copy()
            ids[visible] = np.where(mask[features],ids[visible],self.models.tokenizer.mask_token_id)
            encoded.append({"input_ids":ids.tolist()})
        logits = self.models.inference(encoded)
        return softmax(logits,axis=1) if probabilities else logits


def shap_permutations(instance, model, seed, repeats):
    rng=np.random.default_rng(seed)
    n=instance.n
    paths=[]
    walks=[]
    for _ in range(repeats):
        order=rng.permutation(n)
        mask=np.zeros((n+1,n),bool)
        for i,j in enumerate(order,1):
            mask[i]=mask[i-1]
            mask[i,j]=True
        paths.extend(mask)
        walks.append(order)
    all_masks, inv=np.unique(paths,axis=0,return_inverse=True)
    predicted=instance.predict(model,all_masks,probabilities=False)[inv].reshape(repeats,n+1,5)
    scores=np.zeros((n,5))
    for order, path in zip(walks,predicted,strict=True):
        scores[order]+=np.diff(path,axis=0)/repeats
    return {"baseline":predicted[0,0].tolist(),"full":predicted[0,-1].tolist(),"weights":scores.tolist(),
            "evaluations":len(all_masks),"output_space":"logit"}


def shap_linear(instance, background):
    models=instance.models
    x=models.tf.transform([instance.text]).toarray()[0]
    beta=models.clf.coef_
    centered=x-np.asarray(background)
    features=models.tf.get_feature_names_out()
    full=models.lr.decision_function([instance.text])[0]
    base=beta@np.asarray(background)+models.clf.intercept_
    weights=np.zeros((instance.n,5))
    entries=[]
    tokenize=models.tf.build_tokenizer()
    preprocessed=models.tf.build_preprocessor()(instance.text)
    # Built-in token pattern offsets on original text. Unmatched transformed ngrams stay in a separate residual.
    original=list(re.finditer(models.tf.token_pattern,instance.text))
    raw_tokens=[m.group().lower() for m in original]
    aligned=raw_tokens==tokenize(preprocessed)
    occurrences=defaultdict(list)
    if aligned:
        for i,m in enumerate(original):
            occurrences[raw_tokens[i]].append((m.start(),m.end()))
            if i+1<len(original):
                occurrences[" ".join(raw_tokens[i:i+2])].append((m.start(),original[i+1].end()))
    for column in np.flatnonzero(x):
        term=features[column]
        attr=beta[:,column]*centered[column]
        hits=occurrences.get(term,[])
        entries.append({"feature":term,"values":attr.tolist(),"occurrences":hits})
        for a,b in hits:
            hit=[i for i,(l,r) in enumerate(instance.spans) if l<b and r>a]
            if hit:
                for i in hit:
                    weights[i]+=attr/(len(hits)*len(hit))
    residual=full-base-weights.sum(axis=0)
    # Sum of all exact independent linear feature contributions (including absent vocabulary terms).
    exact=beta@centered
    require(np.max(np.abs(full-base-exact))<1e-8,"Linear SHAP additivity failed")
    return {"baseline":base.tolist(),"full":full.tolist(),"weights":weights.tolist(),"exact_sum":exact.tolist(),
            "unmapped_and_absent":residual.tolist(),"present_features":entries,"evaluations":1,
            "output_space":"multinomial linear logit"}


def lime(instance, model, seed, samples):
    rng=np.random.default_rng(seed)
    n=instance.n
    masks=np.ones((samples,n),bool)
    for row in masks[1:]:
        row[rng.choice(n,int(rng.integers(1,n+1)),replace=False)]=False
    unique,inv=np.unique(masks,axis=0,return_inverse=True)
    p=instance.predict(model,unique,probabilities=True)[inv]
    distance=100*cosine_distances(masks.astype(float),np.ones((1,n))).ravel()
    weights=np.sqrt(np.exp(-np.square(distance/25)))
    local=Ridge(alpha=1).fit(masks.astype(float),p,sample_weight=weights)
    fitted=local.predict(masks.astype(float))
    mean=np.average(p,axis=0,weights=weights)
    denom=(weights[:,None]*np.square(p-mean)).sum(axis=0)
    residual=(weights[:,None]*np.square(p-fitted)).sum(axis=0)
    return {"weights":local.coef_.T.tolist(),"baseline":local.intercept_.tolist(),"full":p[0].tolist(),
            "local_full":fitted[0].tolist(),"fidelity":[float(1-a/b) if b>1e-12 else None
                                                      for a,b in zip(residual,denom,strict=True)],
            "evaluations":len(unique),"perturbations":samples,"output_space":"probability"}


def diagnose(instance, model, result, target, seed):
    weights=np.asarray(result["weights"])[:,target]
    order=sorted(range(instance.n),key=lambda i:(-weights[i],i))
    rng=np.random.default_rng(seed)
    fractions=(.1,.2,.4,.6,1.0)
    sizes=[max(1,int(np.ceil(f*instance.n))) for f in fractions]
    randoms=[rng.permutation(instance.n) for _ in range(3)]
    masks=[np.ones(instance.n,bool)]
    for k in sizes:
        remove=np.ones(instance.n,bool)
        remove[order[:k]]=False
        masks.extend([remove,~remove])
        for seq in randoms:
            random=np.ones(instance.n,bool)
            random[seq[:k]]=False
            masks.extend([random,~random])
    unique,inv=np.unique(masks,axis=0,return_inverse=True)
    p=instance.predict(model,unique,probabilities=True)[inv]
    full=float(p[0,target])
    series=[]
    for i,(frac,k) in enumerate(zip(fractions,sizes,strict=True)):
        block=p[1+i*8:1+i*8+8]
        series.append({"requested_fraction":frac,"k":k,"actual_fraction":k/instance.n,
                       "deletion":full-float(block[0,target]),"sufficiency_gap":full-float(block[1,target]),
                       "retention_probability":float(block[1,target]),
                       "random_deletion":full-float(block[2::2,target].mean()),
                       "random_retention_probability":float(block[3::2,target].mean()),
                       "changed":int(block[0].argmax())!=target,
                       "random_change_rate":float(np.mean(block[2::2].argmax(1)!=target))})
    return series,len(unique)


def explain(models, row, config, background, repeat=False):
    inst=Instance(models,row,config["features"])
    records={}
    for model in ("lr","bert"):
        target=row[model]-1
        for method in ("shap","lime"):
            start=perf_counter()
            seed=int(digest([SEED,row["review_id"],model,method])[:8],16)
            if method=="shap" and model=="lr":
                record=shap_linear(inst,background)
            elif method=="shap":
                record=shap_permutations(inst,model,seed,config["permutations"])
            else:
                record=lime(inst,model,seed,config["lime_samples"])
            if method=="shap":
                reconstructed=np.asarray(record["baseline"])+np.asarray(record["weights"]).sum(0)
                reconstructed+=np.asarray(record.get("unmapped_and_absent",[0]*5))
                record["additivity_error"]=float(np.max(np.abs(np.asarray(record["full"])-reconstructed)))
                require(record["additivity_error"]<1e-7,"SHAP additivity failed")
                probability=softmax(record["full"])
            else:
                probability=np.asarray(record["full"])
            require(target==int(np.argmax(probability)) and np.max(np.abs(probability-row[model+"_prob"]))<3e-4,
                    "Explanation does not match frozen prediction")
            record["seconds"]=perf_counter()-start
            record["class_index"]=target
            record["seed"]=seed
            record["faithfulness"],record["faithfulness_evaluations"]=diagnose(inst,model,record,target,seed)
            if repeat:
                if method=="lime":
                    record["repeat_weights"]=[lime(inst,model,seed+i,config["lime_samples"])["weights"] for i in (1,2)]
                elif model=="bert":
                    record["repeat_weights"]=[shap_permutations(inst,model,seed+i,config["permutations"])["weights"]
                                              for i in (1,2)]
                else:
                    record["repeat_weights"]=[shap_linear(inst,background)["weights"] for _ in (1,2)]
            records[model+"-"+method]=record
    torch=models.torch
    return {"review_id":row["review_id"],"spans":inst.spans,"token_offsets":inst.token_offsets,
            "visible_end":inst.end,"truncated":inst.truncated,"records":records,
            "peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "sampled_mps_bytes":torch.mps.driver_allocated_memory() if models.device=="mps" else None}


def execute(models, rows, folder, config, background, benchmark=False):
    folder.mkdir(exist_ok=True,mode=0o700)
    started=perf_counter()
    stability=set(sorted((r["review_id"] for r in rows), key=lambda k:digest([SEED,"stability",k]))[:30])
    for index,row in enumerate(rows):
        path=folder/f"{index:04}.json"
        key=digest([row,config,digest(background),sha256_file(Path(__file__))])
        if path.exists():
            item=read(path)
            require(item["key"]==key and digest(item["data"])==item["sha256"],"Checkpoint fingerprint mismatch")
            continue
        data=explain(models,row,config,background,not benchmark and row["review_id"] in stability)
        write(path,{"key":key,"sha256":digest(data),"data":data})
    return perf_counter()-started


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","run"))
    parser.add_argument("--device",choices=("cpu","mps"),default="mps")
    args=parser.parse_args()
    ROOT.mkdir(exist_ok=True,mode=0o700)
    provenance=verify_models()
    cfg={"device":args.device,"features":16,"permutations":6,"lime_samples":160,"seed":SEED}
    models=Models(args.device)
    if args.stage=="prepare":
        require(not (ROOT/"locked.json").exists(),"Cohort already locked")
        pool_path=ROOT/"candidate-pool.json"
        if pool_path.exists():
            pool=read(pool_path)
        else:
            pool=make_pool(models)
            write(pool_path,pool)
        bg=make_background(models)
        write(ROOT/"background.json",bg)
        pilot=pick(pool,10)
        start=perf_counter()
        elapsed=execute(models,pilot,ROOT/"benchmark",cfg,bg["mean"],True)
        projected=(perf_counter()-start)/10*300*1.45
        count=300 if projected<4*3600 else min(300,int(4*3600/(projected/300)))
        require(count>=30,"Budget cannot support a balanced common cohort")
        rows=pick(pool,count,[r["business"] for r in pilot])
        write(ROOT/"locked.json",{"rows":rows,"config":cfg,"models":provenance,
                                  "background_sha256":sha256_file(ROOT/"background.json"),
                                  "pilot_reviews":len(pilot),"candidate_reviews":len(pool),
                                  "pilot_seconds":elapsed,"projected_300_seconds":projected,
                                  "source_sha256":sha256_file(Path(__file__)),"design":SELECTION})
    else:
        lock=read(ROOT/"locked.json")
        require(lock["config"]==cfg and provenance==lock["models"]
                and lock["source_sha256"]==sha256_file(Path(__file__))
                and lock["background_sha256"]==sha256_file(ROOT/"background.json"),"Locked inputs changed")
        elapsed=execute(models,lock["rows"],ROOT/"explanations",cfg,read(ROOT/"background.json")["mean"])
        write(ROOT/"last-run.json",{"seconds":elapsed,"locked_sha256":sha256_file(ROOT/"locked.json"),
                                    "reviews":len(lock["rows"]),"timestamp":datetime.now(timezone.utc).isoformat()})


if __name__=="__main__":
    main()
