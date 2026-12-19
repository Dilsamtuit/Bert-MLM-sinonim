from stream8 import samples,random,json,Path
from morphology import Dictionary,dictionaries
from app import load_model
import torch
torch.manual_seed(38)
random.seed(38)
sy,sg=dictionaries()
dic=Dictionary(set(sy)|sg)
rows=[]
for j,doc,s,t in samples():
    if j>=60:break
    opts=[t for t in dic.scan(s) if t.route!='unknown']
    if not opts:continue
    opt=random.choice([t for t in opts if len(t.affixes)>1] or opts)
    rows.append((s,opt.start,opt.end,len(opt.affixes)))
random.shuffle(rows)
tok,m=load_model('models/mlm8')
m.requires_grad_(False)
m.bert.encoder.layer[-4:].requires_grad_(True)
m.cls.predictions.transform.requires_grad_(True)
params=[p for p in m.parameters() if p.requires_grad]
opt=torch.optim.AdamW(params,lr=5e-6)
m.train()
losses=[]
trained=multi=0
for i in range(0,len(rows),32):
    group=rows[i:i+32]
    x=tok([r[0] for r in group],padding=True,truncation=True,max_length=128,return_offsets_mapping=True,return_tensors='pt')
    offsets=x.pop('offset_mapping')
    mask=torch.zeros_like(x.input_ids,dtype=torch.bool)
    for k,(s,a,b,width) in enumerate(group):
        pos=(offsets[k,:,0]<b)&(offsets[k,:,1]>a)
        if pos.any() and offsets[k,pos,1].max()>=b:
            mask[k]=pos
            trained+=1
            multi+=int(width>1)
    if not mask.any():continue
    gold=x.input_ids[mask].to(m.device)
    x.input_ids[mask]=tok.mask_token_id
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        hidden=m.bert(**x.to(m.device)).last_hidden_state[mask.to(m.device)]
        loss=torch.nn.functional.cross_entropy(m.cls(hidden),gold)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params,1.)
    opt.step()
    losses.append(loss.item())
    if i%3200==0:print(i,loss.item(),flush=True)
m.save_pretrained('models/span8')
tok.save_pretrained('models/span8')
Path('span_training8.json').write_text(json.dumps(dict(n=trained,multi=multi,steps=len(losses),loss=losses)))
print(trained,multi,len(losses))
