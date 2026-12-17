"""Run matched no-context / top-3 comparisons. Expects retrieve.py outputs."""
import argparse, time, json, hashlib, sys, platform, os, importlib.metadata
from pathlib import Path
from pipeline import ROOT, docs, threshold, messages, read, protect
BASE='Qwen/Qwen2.5-3B-Instruct'
REV='aa8e72537993ba99e69dfaafa59ed015b17504d1'
WEIGHTS={'dpo':'9d3e050bb83c4b23c54f29814f82d5e92993a6590c18ca518886edfaaa545272',
         'sft':'c5c115c781b9aac27b4f0f213f237c83800a2754b252dc338bbefe873c25bbc4'}
MODES={'sft':('sft',False),'dpo':('dpo',False),'rag':('dpo',True)}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_student(name='dpo'):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig,set_seed
    from peft import PeftModel
    assert torch.cuda.is_available(),'Enable a GPU runtime'
    set_seed(42)
    adapter=ROOT/('weights' if name=='dpo' else 'sft_weights')
    assert digest(adapter/'adapter_model.safetensors')==WEIGHTS[name]
    tok=AutoTokenizer.from_pretrained(BASE,revision=REV,padding_side='left')
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(BASE,revision=REV,torch_dtype=torch.float16,device_map={'':0},
       quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16),attn_implementation='sdpa')
    student=PeftModel.from_pretrained(model,str(adapter),adapter_name=name,is_trainable=False).eval()
    return student,tok
def batch_generate(model,tok,prompts,limit=256):
    import torch
    texts=[tok.apply_chat_template(p,tokenize=False,add_generation_prompt=True) for p in prompts]
    x=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False).to(model.device)
    assert x.input_ids.shape[-1] + limit < 4096, 'Запрос слишком длинный, сократите его.'
    torch.cuda.synchronize()
    t=time.perf_counter()
    with torch.inference_mode():
        output=model.generate(**x,max_new_tokens=limit,do_sample=False,temperature=None,top_p=None,top_k=None,
                              pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,use_cache=True)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-t
    answers=[]
    for ids in output[:,x.input_ids.shape[-1]:].tolist():
        end=ids.index(tok.eos_token_id)+1 if tok.eos_token_id in ids else len(ids)
        answers.append({'answer':tok.decode(ids[:end],skip_special_tokens=True).strip(),'new_tokens':end,
                        'at_limit':end>=limit and ids[end-1]!=tok.eos_token_id,'batch_seconds':round(elapsed,4),'batch_n':len(prompts)})
    return answers
def live(query,hits,model,tok):
    db=docs()
    out=batch_generate(model,tok,[messages(query,hits,db,i) for i in (False,True)])
    final,route,ref=protect(query,hits,db,out[1]['answer'],threshold())
    return dict(question=query,hits=hits,dpo=out[0]['answer'],rag=out[1]['answer'],guard=final,route=route,source=ref)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['all',*MODES],default='all')
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--out',default='results/generations.jsonl')
    args=parser.parse_args()
    import torch
    db=docs()
    rows=[r for r in read(ROOT/'results/retrieval.jsonl') if r['split']!='dev']
    assert len(rows)==65 and len(set(r['id'] for r in rows))==65
    if args.limit: rows=rows[:args.limit]
    path=ROOT/args.out
    path.parent.mkdir(parents=True,exist_ok=True)
    meta=path.with_suffix('.meta.json')
    settings={'base':BASE,'revision':REV,'weights':WEIGHTS,'max_new_tokens':256,'seed':42,'sample':False,'batch':args.batch,
              'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'cuda':torch.version.cuda,'python':platform.python_version(),
              'packages':{p:importlib.metadata.version(p) for p in ['peft','transformers','accelerate','bitsandbytes']},
              'inputs':{p:digest(ROOT/p) for p in ['generate.py','pipeline.py','rk1_common.py','rk1_checks.py','results/retrieval.jsonl','results/retrieval.json','data/corpus.jsonl']}}
    if path.exists():
        assert json.loads(meta.read_text())==settings,'Use a fresh output file after changes'
    meta.write_text(json.dumps(settings,indent=2)+'\n')
    done={(r['id'],r['mode']) for r in read(path)} if path.exists() else set()
    active=None; model=None
    for mode in MODES if args.mode=='all' else [args.mode]:
        name,ctx=MODES[mode]
        pending=[r for r in rows if (r['id'],mode) not in done]
        if not pending:continue
        if active!=name:
            if model is None:model,tok=load_student(name)
            else:
                assert digest(ROOT/'weights/adapter_model.safetensors')==WEIGHTS[name]
                model.load_adapter(str(ROOT/'weights'),adapter_name=name,is_trainable=False)
                model.set_adapter(name);model.requires_grad_(False);model.eval()
            active=name
        assert model.active_adapter==name
        torch.cuda.reset_peak_memory_stats()
        print('MODE',mode,'model',model.active_adapter,'pending',len(pending),flush=True)
        with path.open('a',encoding='utf8') as f:
            for i in range(0,len(pending),args.batch):
                batch=pending[i:i+args.batch]
                prompts=[messages(q['question'],q['hits'],db,ctx) for q in batch]
                answers=batch_generate(model,tok,prompts)
                for q,p,a in zip(batch,prompts,answers):
                    item={'id':q['id'],'mode':mode,'prompt':p,'adapter_sha256':WEIGHTS[name],**a}
                    f.write(json.dumps(item,ensure_ascii=False)+'\n')
                f.flush();os.fsync(f.fileno())
                print(mode,i+len(batch),'/',len(pending),round(answers[0]['batch_seconds'],2),'seconds',round(torch.cuda.max_memory_allocated()/2**30,3),'GiB',flush=True)
    print('COMPLETE',digest(path),len(read(path)),flush=True)
if __name__=='__main__':main()
