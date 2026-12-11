"""Untimed transfer checks on the full WikiText-2 raw test split and generated boundary cases."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,tempfile,traceback
import pyarrow as pa
import pyarrow.parquet as pq
from scripts.benchmarks.reference import preparation as kit

ROOT=Path("/study");role,m=sys.argv[1:]
dest=ROOT/"controls";dest.mkdir(exist_ok=True)
def digest(x):return hashlib.sha256(x).hexdigest()
def run():
    paths=json.loads((ROOT/"input/rows.json").read_text())
    model=ROOT/"public-models"/m
    source_tokens=json.loads((model/"tokenizer.json").read_text()) if (model/"tokenizer.json").exists() else {}
    extra=sorted(v["content"] for v in source_tokens.get("added_tokens",[]) if v.get("special"))
    examples=["",None," ","\t\r\n","café cafe\u0301 中文 👩‍💻","def f(x):\n    return x[::-1]","a\u200bb","\x00word\x00","x "*512]
    examples += ["left"+s+"right" for s in (extra[:4]+extra[-4:])]
    texts=[examples[i%len(examples)] for i in range(2307)]
    texts[999:1003]=[None,"", "long document "*6000," boundary "]
    info={}
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t)
        synthetic=tmp/"edges.parquet";pq.write_table(pa.table({"text":texts}),synthetic,row_group_size=117)
        cases={"boundary-eos":(synthetic,True,128),"boundary-no-eos":(synthetic,False,128),"wikitext-2-raw-test":(Path("/public-wiki.parquet"),True,4096)}
        for name,(file,eos,limit) in cases.items():
            prep=kit.PreprocessingConfig(model_name_or_path=str(model),mode="text",text_field="text",append_eos=eos,pack_sequences=True,packing_strategy="bfd",max_length=limit,tokenizer_backend="hf",num_proc=2)
            output=tmp/name
            args=kit.PrepareDatasetArguments(input=str(file),output=str(output));kit.run_dataset_preparation(args,prep)
            train=kit.read_artifact(str(output),prep);sig=kit.digest_rows(train,["input_ids","seq_lengths"])
            meta=json.loads((output/"metadata.json").read_text());meta.pop("created_at")
            info[name]=dict(output=sig,rows=pq.ParquetFile(file).metadata.num_rows,source_sha256=digest(file.read_bytes()),features=train.features.to_dict(),metadata=meta)
    return info
try:
    result=dict(revision_role=role,model=m,cases=run(),valid=True)
except Exception as e:
    result=dict(revision_role=role,model=m,valid=False,error=type(e).__name__+": "+str(e)[:440]);traceback.print_exc()
(dest/(m+"-"+role+".json")).write_text(json.dumps(result,indent=2)+"\n")
print(m,role,result["valid"])
