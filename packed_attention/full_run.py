"""Run the full-coverage serving and live verifier experiment on one bounded Hopper."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

GEOMETRY={"smoke":(4,256,5),"long":(24,8192,1024)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--suite",choices=["full-long"])
    parser.add_argument("--model",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seconds",type=float)
    parser.add_argument("--child",choices=list(GEOMETRY))
    parser.add_argument("--end",type=float)
    args=parser.parse_args()
    os.environ["PATH"]=os.pathsep.join((os.path.dirname(sys.executable),"/usr/local/cuda/bin",os.environ["PATH"]))
    if not args.child:
        args.out.mkdir(exist_ok=True,parents=True)
        end=time.monotonic()+args.seconds-30
        for name in GEOMETRY:
            marker=Path("/root")/f"full-{name}-finished"
            if marker.is_file():
                print("Finished in prior attempt:",name,flush=True)
                continue
            path=args.out/f"{time.time_ns()}.jsonl"
            subprocess.run([sys.executable,"-u","-m","packed_attention.full_run","--child",name,
                            "--model",args.model,"--out",str(path),"--end",str(end)],check=True)
            last=json.loads(path.read_text().splitlines()[-1])
            if last["event"]!="complete":
                raise RuntimeError("incomplete serving pass")
            marker.write_text(path.name)
        return
    def log(row):
        line=json.dumps(dict(row,ts=time.time(),mode=args.child),sort_keys=True,allow_nan=False)
        with args.out.open("a") as output:
            output.write(line+"\n")
        print(line,flush=True)
    import torch
    from .full_engine import serve
    from .full_ledger import Ledger
    from .request_five import PIN,UPSTREAM
    if torch.cuda.get_device_capability()!=(9,0):
        raise RuntimeError("Hopper required")
    pin=subprocess.check_output(["git","-C",str(UPSTREAM),"rev-parse","HEAD"],text=True).strip()
    if pin!=PIN.read_text().strip():
        raise RuntimeError("different upstream revision")
    b,l,g=GEOMETRY[args.child]
    cfg=dict(batch=b,length=l,outputs=g)
    log(dict(event="start",pin=pin,gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
             torch=str(torch.__version__),remaining=args.end-time.monotonic(),**cfg))
    sink=Ledger(log,args.end,**cfg)
    try:
        info=serve(args.model,sink,log,**cfg)
        if info["schedule"]!=sink.plan.schedule:
            raise RuntimeError("unmatched workload")
    except BaseException as e:
        log(dict(event="aborted",error=type(e).__name__,**sink.summary()))
        raise
    finally:
        sink.close()
    log(dict(event="complete",remaining=args.end-time.monotonic(),**cfg))


if __name__=="__main__":
    main()
