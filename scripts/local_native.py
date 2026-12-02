"""Local inventory, immutable native packages and execution entry points."""
import hashlib, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('scripts','server/taskComposition','server/training/remote','src/training','scripts/robocasa/program_execution')]
# Editable finder paths follow implicit namespace packages; prefer the installed
# checkout over the scripts/robocasa helper directory.
from importlib.metadata import distribution
from urllib.parse import urlparse, unquote
for package in ('robocasa','robosuite'):
    origin=json.loads(distribution(package).read_text('direct_url.json') or '{}')
    if origin.get('dir_info',{}).get('editable'):
        sys.path.insert(0,unquote(urlparse(origin['url']).path))
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')

def load(path): return json.loads(Path(path).read_text())
def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix('.writing')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)

def catalog(out):
    import robocasa
    import inventory_task_family_descriptions as tasks
    import inventory_robocasa_scene_components as scenes
    from robocasa.models.scenes import scene_registry
    reg = tasks.inventory()
    components = scenes.inventory(scene_registry, Path(robocasa.__file__).resolve().parent, reg['sourceCommit'],robocasa.models.assets_root)
    rows = [{**{k:r[k] for k in ('name','module','description','fileSha256')},
             'methods': {k:{i:v[i] for i in ('owner','sha256')} for k,v in r['methods'].items() if v}}
            for r in reg['tasks'] if r['module'].startswith('robocasa.environments.kitchen.') and r['name'] != 'Kitchen']
    assets = Path(robocasa.models.assets_root)
    objects = [{'sourcePath':'robocasa/models/assets/'+p.relative_to(assets).as_posix()} for kind in ('objects','fixtures') for p in sorted((assets/kind).rglob('model.xml'))]
    if not objects or not rows: raise ValueError('RoboCasa kitchen assets or tasks missing: run the asset downloader.')
    save(out,dict(tasks=rows,objects=objects,components=components))

class Package:
    code = ROOT
    local_package = True
    def __init__(self,path): self.root=Path(path).resolve(strict=True)
    def load(self,name): return load(self.root/(name+'.json'))
def sha(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
def hashes(root):
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p !=root/'manifest.json'}

def build(index, spec, out):
    from construct_official_robocasa_task import construct
    from inventory_robocasa_scene_components import digest
    c=load(spec); reg=load(index); components=reg['components']
    scene=dict(schemaVersion='robocasa-composed-scene/1', inventoryDigest=components['digest'],runtime=components['runtime'])
    for key in ('layout','style'):
        scene[key]=next(x for x in components[key+'s'] if x['id']==c[key+'Id'])
    scene['digest']=digest(scene)
    task=next(x for x in reg['tasks'] if x['name']==c['taskClass'])
    construct(dict(template=task, construction=c, scene=scene),out)
    save(out/'manifest.json',hashes(out))
def verified(root):
    if load(root/'manifest.json') != hashes(root): raise ValueError('Saved package integrity check failed')
    return Package(root)

def run_single(pkg, out):
    from single_agent import environment_factory
    from rl_training.local_task_runtime import LocalTaskRuntime
    from export_recording_global import export_video
    closed=[]
    task=out/'task';task.mkdir();save(task/'scene.json',{'currentVersionId':pkg.root.name})
    runtime=LocalTaskRuntime(task,output_root=out,env_factory=environment_factory(pkg,closed))
    runtime.start('agent')
    while runtime.thread.is_alive():
        live=runtime.live_progress or {}
        save(out/'progress.json',{k:live.get(k) for k in ('phase','modelCalls','steps','requestBudget')})
        runtime.thread.join(2)
    result=runtime.summary(); diagnostics=result.get('performance',{}).get('modelRequestDiagnostics',[])
    codex=any(d.get('runtime')=='codex-app-server' and d.get('codexThreadId') for d in diagnostics)
    check=result.get('validation') or {}; program=pkg.load('configuration')['construction'].get('taskProgram')
    ok=bool(codex and result.get('nativeSuccess') and result['status']=='succeeded' and check.get('passed') and check.get('replayed_native_success') and check.get('control_steps')==result['steps']>0 and (not program or closed and closed[-1]['stage']==len(program['stages']) and all(closed[-1]['final'])))
    info=dict(success=ok,model=result.get('model'),modelCalls=result.get('modelCalls'),requests=len(diagnostics),steps=result['steps'],nativeSuccess=result.get('nativeSuccess'),validation=check,codex=codex,error=result.get('error'),runDirectory=runtime.run_dir.name)
    import shutil
    movie=runtime.run_dir/'main.mp4'
    if not movie.exists() and (runtime.run_dir/'scene.json').exists() and result['steps']:
        try: export_video(runtime.run_dir,movie,load(runtime.run_dir/'scene.json')['initialCamera'],960,720)
        except Exception as exc: info['videoError']=str(exc)
    if movie.exists() and movie.stat().st_size: shutil.copyfile(movie,out/'execution.mp4')
    return info

def execute(root,out):
    started=time.monotonic()
    try:
        pkg=verified(root); spec=pkg.load('configuration')['construction']
        if spec.get('robotCount',1)>1:
            from local_team import run_team
            info=run_team(pkg,out)
        else: info=run_single(pkg,out)
    except Exception as exc: info=dict(success=False,error=str(exc))
    info['seconds']=round(time.monotonic()-started,2)
    save(out/'result.json',info)
    if not info['success']: raise SystemExit(1)

if __name__=='__main__':
    action,*args=sys.argv[1:]; args=list(map(Path,args))
    if action=='catalog': catalog(*args)
    elif action=='build': build(*args)
    elif action=='restore':
        from draft import restore
        with restore(verified(args[0])) as (e,v): print('Verified native restore:',type(e).__name__, 'initial success:',bool(e._check_success()))
    elif action=='execute': execute(*args)
    else: raise SystemExit('Expected catalog, build, restore or execute')
