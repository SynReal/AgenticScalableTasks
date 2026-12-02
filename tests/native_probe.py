"""A live worker and its rehearsal worker must open the same episode concurrently."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from local_native import verified
from draft import restore
import numpy as np

def check(path):
    pkg=verified(path)
    with restore(pkg) as (live,_), restore(pkg) as (probe,_):
        assert live.sim.model._model is not probe.sim.model._model
        assert live.get_ep_meta()['fixture_refs']==probe.get_ep_meta()['fixture_refs']
        assert np.array_equal(live.sim.data.qpos,probe.sim.data.qpos)
        assert not live._check_success() and not probe._check_success()
        print('PASS: independent live and rehearsal environments match the saved episode.')
if __name__=='__main__':check(Path(sys.argv[1]))\n