"""Real offline HTTP -> two native scenes -> preview -> save/discard -> restore.
Set AST_LIVE_EXECUTE=1 to also require a real model rollout, native replay and video.
Only operates on a new temporary workspace; expects installed native dependencies.
"""
from contextlib import closing
import json, os, pathlib, shutil, socket, subprocess, sys, tempfile, time, urllib.request, urllib.error
root=pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='ast-smoke-') as temp:
    d=pathlib.Path(temp); cfg=os.environ.get('AST_CONFIG',str(root/'.env'))
    with closing(socket.socket()) as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    env={**os.environ,'AST_DATA':temp,'AST_PYTHON':sys.executable,'PORT':str(port),'AST_CONFIG':cfg}
    native=root/'scripts/local_native.py'
    subprocess.run([sys.executable,native,'catalog',d/'catalog.json'],env=env,check=True)
    origin='http://127.0.0.1:'+str(port)
    with (d/'server.log').open('w') as log:
        proc=subprocess.Popen(['node',root/'app/server.mjs'],env=env,stdout=log,stderr=log,start_new_session=True)
    def req(p,body=None):
        r=urllib.request.Request(origin+p,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json','Origin':origin})
        with urllib.request.urlopen(r,timeout=20) as res:return json.load(res)
    def finished(j,minutes):
        deadline=time.monotonic()+minutes*60
        while time.monotonic()<deadline:
            s=req('/api/state');row=next(r for r in s['jobs'] if r['id']==j)
            if row['status'] in ('failed','done'):
                if row['status']!='done':
                    for path in d.glob('jobs/*/build.log'):print(path.read_text()[-1500:],file=sys.stderr)
                    raise RuntimeError(row.get('error','job failed'))
                return row
            time.sleep(1)
        raise TimeoutError('Local job did not finish in time')
    try:
        for _ in range(100):
            try: req('/api/state');break
            except OSError: time.sleep(.2)
        sid=req('/api/action',{'op':'new'})['id']
        j=req('/api/action',{'op':'chat','id':sid,'text':'/create PickPlaceCounterToSink layout=1 style=1 count=2'})
        finished(j['id'],15);ts=req('/api/state')['tasks'];assert len(ts)==2 and ts[0]['spec']['seed']!=ts[1]['spec']['seed']
        for t in ts:
            with urllib.request.urlopen(origin+'/media/preview/'+t['id']) as p: assert p.read(4)==b'glTF'
        a,b=[t['id'] for t in ts];req('/api/action',{'op':'save','ids':[a]});req('/api/action',{'op':'delete','id':sid})
        assert [t['id'] for t in req('/api/state')['tasks']]==[a] and not (d/'packages'/b).exists()
        subprocess.run([sys.executable,root/'tests/native_probe.py',d/'packages'/a],check=True,env=env)
        print('PASS: two native packages, both GLB previews, durable save, draft cleanup, exact state restore.',flush=True)
        if os.environ.get('AST_LIVE_EXECUTE')=='1':
            req('/api/action',{'op':'run','ids':[a]})
            run=finished(req('/api/state')['jobs'][-1]['id'],60)
            assert run['video'] and run['result']['codex'] and run['result']['nativeSuccess'] and run['result']['validation']['replayed_native_success']
            print(json.dumps({k:run['result'].get(k) for k in ('model','modelCalls','requests','steps','seconds','success')}))
    finally:
        import signal
        try:os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        proc.wait()
