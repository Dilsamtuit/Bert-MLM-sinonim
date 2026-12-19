"""Whole-span BERT MLM scoring and cached dictionary gloss retrieval."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from morphology import dictionaries
from gloss_policy import GlossPolicy, POLICY, render
from app import load_model, preferred_checkpoint, hub_options

ENCODER="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CACHE=Path(__file__).parent/"models"/"gloss8.npz"

def masked_input(tok,text,a,b):
    if not 0<=a<b<=len(text):raise ValueError("Invalid span")
    enc=tok(text,return_offsets_mapping=True,return_tensors="pt")
    offsets=enc.pop("offset_mapping")[0]
    pos=(offsets[:,0]<b)&(offsets[:,1]>a)
    if not pos.any():raise ValueError("Empty token span")
    if enc.input_ids.size(1)>512:raise ValueError("Split text into shorter sentences")
    gold=enc.input_ids[0,pos].clone()
    enc.input_ids[0,pos]=tok.mask_token_id
    return enc,pos,gold

@torch.inference_mode()
def whole_scores(text,a,b,options,model):
    tok,m=model
    cache={}
    scores=[]
    left,right=text[max(0,a-140):a],text[b:b+140]
    for word in options:
        enc,pos,ids=masked_input(tok,left+word+right,len(left),len(left)+len(word))
        if tok.unk_token_id in ids.tolist():
            scores.append(-float("inf"))
            continue
        key=tuple(enc.input_ids[0].tolist())
        if key not in cache:
            if m.config.model_type=="distilbert":
                hidden=m.distilbert(**enc.to(m.device)).last_hidden_state[0,pos.to(m.device)]
                logits=m.vocab_projector(m.vocab_layer_norm(m.activation(m.vocab_transform(hidden))))
            else:
                hidden=m.bert(**enc.to(m.device)).last_hidden_state[0,pos.to(m.device)]
                logits=m.cls(hidden)
            cache[key]=logits.log_softmax(-1)
        scores.append(cache[key].gather(1,ids.to(m.device)[:,None]).mean().item())
    return scores

class GlossEngine:
    def __init__(self,threshold=.78,light=False,checkpoint=None,policy=POLICY):
        self.syn,signs=dictionaries()
        self.policy=GlossPolicy(policy)
        self.heads,self.dictionary=self.policy.inventory(signs,self.syn)
        self.idx={x:i for i,x in enumerate(self.heads)}
        self.threshold=threshold
        self.checkpoint="distilbert/distilbert-base-multilingual-cased" if light else (checkpoint or preferred_checkpoint())
        self.model=load_model(self.checkpoint)
        self.light=light
        if light:
            self.enc=None
            return
        self.tok=AutoTokenizer.from_pretrained(ENCODER,**hub_options(ENCODER))
        self.enc=AutoModel.from_pretrained(ENCODER,**hub_options(ENCODER)).to(self.model[1].device).eval()
        key=hashlib.sha256(json.dumps([self.heads,ENCODER,self.enc.config._commit_hash]).encode()).hexdigest()
        self.cached=False
        if CACHE.exists():
            with np.load(CACHE,allow_pickle=False) as f:
                if f["key"].item()==key:
                    self.matrix=torch.tensor(f["vectors"],device=self.enc.device)
                    self.cached=True
        if not self.cached:
            self.matrix=torch.cat([self.encode(self.heads[i:i+64]) for i in range(0,len(self.heads),64)])
            CACHE.parent.mkdir(exist_ok=True)
            np.savez(CACHE,key=key,vectors=self.matrix.cpu().numpy(),labels=np.array(self.heads))

    @torch.inference_mode()
    def encode(self,strings):
        batch=self.tok(strings,padding=True,truncation=True,max_length=128,return_tensors="pt").to(self.enc.device)
        h=self.enc(**batch).last_hidden_state
        mask=batch.attention_mask.unsqueeze(-1)
        return torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1))

    def translate(self,text):
        spans=list(self.dictionary.scan(text))
        if not spans:return dict(gloss_text="",glosses=[],tokens=[],aligned_text=text)
        similarity=([None]*len(spans) if self.light else self.encode([t.lemma for t in spans])@self.matrix.T)
        out=[];sequence=[];pieces=[];cursor=0
        for i,(t,sim) in enumerate(zip(spans,similarity)):
            chosen=t.lemma
            route=t.route
            row=dict(surface=t.surface,lemma=t.lemma,affixes=t.affixes,span=[t.start,t.end])
            override=self.policy.override(text,t,spans[i-1] if i else None,self.idx)
            if override:
                chosen,route=override
            elif chosen not in self.idx:
                allowed=self.policy.alternatives(t,self.syn,self.idx)
                pool=allowed or ([] if self.light else [self.heads[i] for i in sim.topk(min(5,len(sim))).indices.tolist()])
                scores=whole_scores(text,t.start,t.end,pool,self.model) if allowed else [0.0]*len(pool)
                pairs=[(w,float(sim[self.idx[w]]) if sim is not None else 0.0,v) for w,v in zip(pool,scores) if np.isfinite(v)]
                pairs.sort(key=lambda z:z[2]+2*z[1],reverse=True)
                row["candidates"]=pairs[:5] if allowed else []
                if not allowed:row["unverified_neighbors"]=[(w,u) for w,u,_ in pairs]
                valid=[z for z in pairs if allowed and (self.light or z[1]>=self.threshold or len(allowed)==1)]
                if valid:
                    chosen=valid[0][0]
                    route="synonym"
                else:
                    chosen=None
                    route="fingerspell"
            row.update(gloss=chosen,route=route,project_entry=chosen in self.policy.heads)
            if not chosen:row["letters"]=list(t.surface.lower())
            sequence.append(render(chosen) if chosen else t.surface.lower())
            pieces.extend([text[cursor:t.start],sequence[-1]])
            cursor=t.end
            out.append(row)
        return dict(gloss_text=" ".join(sequence),glosses=sequence,tokens=out,aligned_text=''.join(pieces)+text[cursor:])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--threshold",type=float,default=.78)
    parser.add_argument("--light",action="store_true")
    parser.add_argument("--checkpoint", help="Local BERT MLM checkpoint")
    parser.add_argument("--base-lexicon", action="store_true", help="Disable the project-specific inventory")
    a=parser.parse_args()
    engine=GlossEngine(a.threshold,a.light,a.checkpoint,None if a.base_lexicon else POLICY)
    print(json.dumps(engine.translate(a.text),ensure_ascii=False,indent=2))
