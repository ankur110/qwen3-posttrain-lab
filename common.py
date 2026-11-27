import re, datetime
from collections import Counter
from math import prod
import numpy as np
from datasets import load_dataset

PROMPT_VERSION="v1"   # bump if ANY prompt text below changes
INSTRUCTION="Please reason step by step, and put your final answer within \\boxed{}."
LABELS={"gsm8k":("Question:","Answer:"),"math500":("Problem:","Solution:")}
STOP={"gsm8k":["\n\nQuestion:"],"math500":["\n\nProblem:"]}
SFT_STOP=["<|im_end|>"]
MAX_TOKENS={"gsm8k":1024,"math500":2048}
MODES=["zeroshot","fewshot","chat","sft"]


def strip_calc(text):
    return re.sub(r"<<.*?>>","",text)

def gsm8k_gold(solution):
    return solution.split("####")[-1].strip().replace(",","")

def load_gsm8k(split):
    ds=load_dataset("openai/gsm8k","main",split=split)
    return [{"id":f"gsm8k_{split}_{i}","question":r["question"],"solution":r["answer"],"gold":gsm8k_gold(r["answer"])}
            for i,r in enumerate(ds)]

def gsm8k_exemplars(train,k=8):
    out=[]
    for r in train:
        if len(r["solution"].split())<=100:
            out.append(r)
        if len(out)==k:
            break
    return out

def gsm8k_dev(train,n=200):
    return train[-n:]

def gsm8k_sft_rows(train):
    skip={r["id"] for r in gsm8k_dev(train)+gsm8k_exemplars(train)}
    return [r for r in train if r["id"] not in skip]

def gsm8k_answer_text(row):
    sol=strip_calc(row["solution"].split("####")[0].strip())
    return f"{sol}\nThe final answer is \\boxed{{{row['gold']}}}."


def load_math500():
    ds=load_dataset("HuggingFaceH4/MATH-500",split="test")
    return [{"id":r["unique_id"],"question":r["problem"],"gold":r["answer"],"subject":r["subject"],"level":r["level"]}
            for r in ds]

def math_exemplars():
    out=[]
    for s in ["prealgebra","algebra","number_theory","counting_and_probability"]:
        ds=load_dataset("EleutherAI/hendrycks_math",s,split="train")
        r=next(r for r in ds if len(r["solution"].split())<=80)
        out.append({"question":r["problem"],"solution":r["solution"]})
    return out


def exemplar_text(ex,dataset):
    q,a=LABELS[dataset]
    if dataset=="gsm8k":
        return f"{q} {ex['question']}\n{a} {gsm8k_answer_text(ex)}"
    return f"{q} {ex['question']}\n{a} {ex['solution']}"

def base_prompt(question,dataset,exemplars=None):
    q,a=LABELS[dataset]
    blocks=[exemplar_text(ex,dataset) for ex in exemplars or []]
    return "\n\n".join(blocks+[f"{q} {question}\n{a}"])

def chat_prompt(question,tok):
    msgs=[{"role":"user","content":f"{question}\n{INSTRUCTION}"}]
    return tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)

def sft_prompt(question):
    # training and eval must use this exact text
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"

def build_prompts(items,mode,dataset,tok=None,exemplars=None):
    if mode=="zeroshot":
        return [base_prompt(it["question"],dataset) for it in items],STOP[dataset]
    if mode=="fewshot":
        return [base_prompt(it["question"],dataset,exemplars) for it in items],STOP[dataset]
    if mode=="chat":
        return [chat_prompt(it["question"],tok) for it in items],None
    if mode=="sft":
        return [sft_prompt(it["question"]) for it in items],SFT_STOP
    raise ValueError(f"unknown mode {mode}")


def last_boxed(text):
    i=text.rfind("\\boxed{")
    if i<0:
        return None
    i+=len("\\boxed{")
    depth=1
    for j in range(i,len(text)):
        if text[j]=="{":
            depth+=1
        elif text[j]=="}":
            depth-=1
            if depth==0:
                return text[i:j].strip()
    return None

def last_number(text):
    nums=re.findall(r"-?\d[\d,]*\.?\d*",text.replace("−","-"))
    return nums[-1] if nums else None

def to_number(s):
    if s is None:
        return None
    s=re.sub(r"\\text\{.*?\}","",s)
    s=s.replace("−","-").replace("\\$","").replace("$","").replace(",","").replace("%","")
    s="".join(s.split()).rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None

def grade_gsm8k(output,gold):
    box=last_boxed(output)
    flex=box if box is not None else last_number(output)
    g=float(gold)
    s_num,f_num=to_number(box),to_number(flex)
    return {"has_boxed":box is not None,
            "correct_strict":s_num is not None and abs(s_num-g)<1e-6,
            "correct_flex":f_num is not None and abs(f_num-g)<1e-6,
            "pred":flex}

def grade_math(output,gold):
    from math_verify import parse,verify
    box=last_boxed(output)
    strict=flex=False
    try:
        g=parse(f"${gold}$")
    except Exception:
        g=None
    if g is not None and box is not None:
        try:
            strict=bool(verify(g,parse(f"$\\boxed{{{box}}}$")))   # gold FIRST
        except Exception:
            pass
    if g is not None:
        try:
            flex=bool(verify(g,parse(output)))
        except Exception:
            pass
    return {"has_boxed":box is not None,"correct_strict":strict,"correct_flex":strict or flex,"pred":box}

def grade(output,gold,dataset):
    output=re.sub(r"<think>.*?</think>","",output,flags=re.DOTALL)
    return grade_gsm8k(output,gold) if dataset=="gsm8k" else grade_math(output,gold)

def vote_key(output,dataset):
    # limitation: for MATH, '1/2' and '\frac{1}{2}' count as different votes
    box=last_boxed(output)
    if dataset=="gsm8k":
        n=to_number(box if box is not None else last_number(output))
        return str(n) if n is not None else None
    return re.sub(r"\s+","",box) if box is not None else None


def bootstrap_ci(values,B=2000,seed=0):
    v=np.asarray(values,dtype=float)
    idx=np.random.default_rng(seed).integers(0,len(v),size=(B,len(v)))
    means=v[idx].mean(axis=1)
    return float(np.percentile(means,2.5)),float(np.percentile(means,97.5))

def paired_bootstrap(a,b,B=2000,seed=0):
    # a, b: per-question 0/1 on the SAME questions in the SAME order
    d=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    idx=np.random.default_rng(seed).integers(0,len(d),size=(B,len(d)))
    means=d[idx].mean(axis=1)
    p=2*min((means<=0).mean(),(means>=0).mean())
    return float(d.mean()),float(np.percentile(means,2.5)),float(np.percentile(means,97.5)),float(min(p,1.0))

def pass_at_k(n,c,k):
    if n-c<k:
        return 1.0
    return 1-prod(1-k/i for i in range(n-c+1,n+1))

def majority_vote(keys):
    keys=[k for k in keys if k is not None]
    if not keys:
        return None
    counts=Counter(keys)
    best=max(counts.values())
    return next(k for k in keys if counts[k]==best)


def load_llm(model,max_model_len=4096):
    from vllm import LLM
    return LLM(model=model,dtype="bfloat16",gpu_memory_utilization=0.9,max_model_len=max_model_len,seed=0)

def generate(llm,prompts,n=1,temperature=0.0,max_tokens=1024,stop=None,stop_token_ids=None):
    from vllm import SamplingParams
    sp=SamplingParams(n=n,temperature=temperature,max_tokens=max_tokens,stop=stop,stop_token_ids=stop_token_ids)
    outs=llm.generate(prompts,sp)
    return [[{"text":c.text,"finish":c.finish_reason,"n_tokens":len(c.token_ids)} for c in o.outputs] for o in outs]

def run_eval(llm,model,mode,dataset,split="test",samples=0,limit=0,gpu="L4"):
    if dataset=="gsm8k":
        train=load_gsm8k("train")
        items=gsm8k_dev(train) if split=="dev" else load_gsm8k("test")
        ex=gsm8k_exemplars(train) if mode=="fewshot" else None
    else:
        if split=="dev":
            raise ValueError("dev split exists only for gsm8k")
        items=load_math500()
        ex=math_exemplars() if mode=="fewshot" else None
    if limit:
        items=items[:limit]
    prompts,stop=build_prompts(items,mode,dataset,llm.get_tokenizer(),ex)
    stop_ids=[llm.get_tokenizer().convert_tokens_to_ids("<|endoftext|>")] if mode=="sft" else None
    print(prompts[0])
    mt=MAX_TOKENS[dataset]

    outs=generate(llm,prompts,max_tokens=mt,stop=stop,stop_token_ids=stop_ids)
    recs=[]
    for it,o in zip(items,outs):
        g=grade(o[0]["text"],it["gold"],dataset)
        recs.append({"id":it["id"],"gold":it["gold"],"text":o[0]["text"],"finish":o[0]["finish"],"n_tokens":o[0]["n_tokens"],**g})

    if samples:
        outs=generate(llm,prompts,n=samples,temperature=0.7,max_tokens=mt,stop=stop,stop_token_ids=stop_ids)
        for r,o in zip(recs,outs):
            r["c"]=sum(grade(s["text"],r["gold"],dataset)["correct_flex"] for s in o)
            key=majority_vote([vote_key(s["text"],dataset) for s in o])
            r["maj_correct"]=key is not None and grade(f"\\boxed{{{key}}}",r["gold"],dataset)["correct_flex"]

    cs=[r["correct_strict"] for r in recs]
    lo,hi=bootstrap_ci(cs)
    row={"model":model,"mode":mode,"n_shot":len(ex) if ex else 0,"dataset":dataset,"split":split,"n":len(recs),
         "prompt_version":PROMPT_VERSION,"gpu":gpu,"max_tokens":mt,"date":str(datetime.date.today()),
         "acc_strict":np.mean(cs),"acc_strict_lo":lo,"acc_strict_hi":hi,
         "acc_flex":np.mean([r["correct_flex"] for r in recs]),
         "format_rate":np.mean([r["has_boxed"] for r in recs]),
         "trunc_rate":np.mean([r["finish"]=="length" for r in recs]),
         "mean_len":np.mean([r["n_tokens"] for r in recs])}
    if samples:
        row[f"mean_at_{samples}"]=np.mean([r["c"]/samples for r in recs])
        row[f"maj_at_{samples}"]=np.mean([r["maj_correct"] for r in recs])
        row[f"pass_at_{samples}"]=np.mean([pass_at_k(samples,r["c"],samples) for r in recs])
    row={k:round(float(v),4) if isinstance(v,(float,np.floating)) else v for k,v in row.items()}
    return row,recs


if __name__=="__main__":
    import sys,json
    a=sys.argv[1:]
    model,out=a[0],a[1]
    mode=a[2] if len(a)>2 else "sft"
    dataset=a[3] if len(a)>3 else "gsm8k"
    split=a[4] if len(a)>4 else "dev"
    samples=int(a[5]) if len(a)>5 else 0
    llm=load_llm(model)
    row,recs=run_eval(llm,model,mode,dataset,split=split,samples=samples)
    json.dump({"row":row,"recs":recs},open(out,"w"))
    print(row)