"""Execute the supported two-Panda program with Codex, then replay the actions."""
import numpy as np
from local_native import ROOT, save
from draft import restore
from control import PhysicalSkills
from formal_team import TeamPlanner
from frames import record
from run import supported

def run_team(pkg,out):
    c=pkg.load('configuration')['construction']; program=c.get('taskProgram')
    if not program or not supported(program):
        raise ValueError('This robot team/goal has no execution adapter. The saved draft has not been changed.')
    planner=TeamPlanner({'formalExecution':{}},ROOT)
    history=[]; decisions=[]
    try:
        with restore(pkg) as (e,_):
            e.horizon=3000
            with record(e,video=out/'execution.mp4') as capture:
                pilot=PhysicalSkills(e,capture); states=[]
                def step(p):
                    states.append((e.sim.data.qpos.copy(),e.sim.data.qvel.copy(),e.program_monitor.stage)); capture(p)
                pilot.on_step=step
                skills={'open_fridge':pilot.open,'grasp_on_shelf':pilot.pick,'extract_held_object':pilot.extract,'carry_to_basin':pilot.carry,'place_and_release':pilot.place}
                for _ in range(12):
                    save(out/'progress.json',dict(phase='planning',modelCalls=len(decisions),steps=pilot.i))
                    name,receipt=planner.choose({},program,pilot.snap(),history,on_request=lambda:None)
                    decisions.append(receipt)
                    if name!=list(skills)[len(history)]: continue
                    skills[name]();history.append(name)
                    if len(history)==len(skills):break
                if not pilot.success or len(history)!=len(skills): raise ValueError('Two-robot goal not reached')
                actions=np.asarray(pilot.actions)
        np.savez_compressed(out/'actions.npz',actions=actions)
        with restore(pkg) as (e,_):
            e.horizon=3000
            for a,(q,v,stage) in zip(actions,states,strict=True):
                _,_,done,_=e.step(a); e._check_success()
                if done or e.program_monitor.stage!=stage or not np.allclose(q,e.sim.data.qpos,rtol=0,atol=1e-6) or not np.allclose(v,e.sim.data.qvel,rtol=0,atol=1e-6): raise ValueError('Native replay diverged')
            if not e._check_success() or e.program_monitor.stage!=len(program['stages']): raise ValueError('Native replay goal not met')
        return dict(success=True,nativeSuccess=True,validation={'replayed_native_success':True},steps=len(actions),requests=planner.requests,modelCalls=len(decisions),model=planner.model,codex=True)
    finally:planner.close()
