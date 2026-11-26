"""Randomized paired blocks; every worker is a fresh sequential process."""
import hashlib, itertools, json, os, random, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.sched_setaffinity(0,{2})
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
blocks=list(itertools.product(('cora','citeseer','enron'),('random','local'),((8,2),(2,8)),range(5)))
rng=random.Random(281124);rng.shuffle(blocks)
schedule=[]
for dataset,kind,(k0,k1),replicate in blocks:
    methods=['disjoint_cache','generic_cse','count_key'];rng.shuffle(methods)
    for method in methods:
        schedule.append(dict(dataset=dataset,batch_kind=kind,k0=k0,k1=k1,replicate=replicate,
                             batch_size=512,hidden=128,method=method))
schedule_file=ROOT/'schedule.json'
schedule_file.write_text(json.dumps(schedule,indent=2))
provenance={'start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'code_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                           for p in ('protocol.md','core.py','worker.py','run.py','prepare_data.py')},
            'fresh_processes':len(schedule),'replicates':5,'failures':[],'completed':0}
logs=ROOT/'logs';logs.mkdir(exist_ok=True)
for i,spec in enumerate(schedule):
    started=time.monotonic()
    completed=subprocess.run([sys.executable,str(ROOT/'worker.py'),'--spec',json.dumps(spec)],
                             capture_output=True,text=True,cwd=ROOT)
    (logs/f'{i:03d}.stdout').write_text(completed.stdout)
    (logs/f'{i:03d}.stderr').write_text(completed.stderr)
    if completed.returncode:
        provenance['failures'].append(dict(index=i,spec=spec,returncode=completed.returncode))
        (ROOT/'run_provenance.json').write_text(json.dumps(provenance,indent=2))
        print('FAILED',i,completed.stderr[-3000:],flush=True)
        raise SystemExit(completed.returncode)
    provenance['completed']=i+1
    (ROOT/'run_provenance.json').write_text(json.dumps(provenance,indent=2))
    print(f'{i+1}/{len(schedule)} seconds={time.monotonic()-started:.2f} '+completed.stdout.strip(),flush=True)
provenance['end_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
(ROOT/'run_provenance.json').write_text(json.dumps(provenance,indent=2))
print('COMPLETE',len(schedule),flush=True)
