"""Append-only execution evidence. No prompts, headers or hidden reasoning."""
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from functools import wraps
import json
import re
import threading
import time
import traceback
import uuid


def error_evidence(error):
    message=str(error)
    lower=message.lower()
    category=('cancelled' if 'cancel' in lower or 'stopped by caller' in lower else
              'replay_drift' if 'rehearsal replay diverged' in lower else
              'grasp' if 'grasp' in lower or 'bilateral' in lower or 'transfer lost' in lower else
              'collision' if 'penetration' in lower or 'collision' in lower or 'unexpected robot contact' in lower else
              'tracking' if 'tracking' in lower or 'not tracked' in lower else
              'goal_not_satisfied' if 'predicate' in lower else
              'model_api' if 'model api' in lower or 'http' in lower else
              'budget' if 'budget' in lower else 'runtime')
    return {'type':type(error).__name__,'message':message,'category':category,
            'observedReason':message,'rootCause':'Not established beyond the recorded exception/check',
            'traceback':''.join(traceback.format_exception(type(error),error,error.__traceback__))}


class ExecutionTrace:
    def __init__(self, path, run_id, task_id):
        self.path=path;self.run_id=run_id;self.task_id=task_id
        self.started=time.monotonic();self.lock=threading.RLock()
        self.local=threading.local();self.sequence=0;self.secrets=set()
        self.active_operations={};self.last_event_at=None;self.api_request_count=0

    def add_secret(self,value):
        if value:
            with self.lock:self.secrets.add(str(value))

    def clean(self,value):
        if isinstance(value,dict):
            return {str(k):('[REDACTED]' if re.search(r'api[_-]?key|authorization|password|secret|access[_-]?token',str(k),re.I)
                            else self.clean(v)) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [self.clean(v) for v in value]
        if hasattr(value,'tolist'):return self.clean(value.tolist())
        if isinstance(value,str):
            for secret in tuple(self.secrets):value=value.replace(secret,'[REDACTED]')
            return re.sub(r'(?i)Bearer\s+[^\s"\']+','Bearer [REDACTED]',value)
        return value

    def emit(self,event,**fields):
        with self.lock:
            self.sequence+=1
            self.last_event_at=time.time()
            if event=='api_attempt_metadata':self.api_request_count+=1
            if event=='start' and fields.get('name') in ('api_attempt','preflight_attempt','kinematic_screen'):
                self.active_operations[fields['spanId']]={
                    'name':fields['name'],'planner':fields.get('planner'),
                    'modelCall':fields.get('modelCall'),'startedAtUnix':self.last_event_at}
            elif event=='end':
                self.active_operations.pop(fields.get('spanId'),None)
            row=self.clean({'schema':'synreal-execution-log/1','sequence':self.sequence,
                'runId':self.run_id,'taskId':self.task_id,'timestamp':datetime.now(timezone(timedelta(hours=8))).isoformat(),
                'elapsedSeconds':round(time.monotonic()-self.started,6),
                'thread':threading.current_thread().name,'event':event,**fields})
            self.path.parent.mkdir(parents=True,exist_ok=True)
            # A small append per control step; no video/model-state duplication
            # and no fsync in the control loop. Closed writes survive normal stop.
            with self.path.open('a',encoding='utf8') as stream:
                stream.write(json.dumps(row,ensure_ascii=False,default=str)+'\n')
            return row

    def activity(self):
        with self.lock:
            return {'lastEventAtUnix':self.last_event_at,'eventSequence':self.sequence,
                    'apiRequests':self.api_request_count,
                    'operations':[dict(value) for value in self.active_operations.values()]}

    def finish(self,status,reason):
        # Runtime stop waits for planners before closing the log. Unexpected
        # process death is instead visible as an unmatched start event.
        self.emit('run_finished',status=status,reason=reason)

    @contextmanager
    def span(self,name,**fields):
        identifier=uuid.uuid4().hex
        parent=getattr(self.local,'span',None);self.local.span=identifier
        started=time.monotonic()
        self.emit('start',spanId=identifier,parentId=parent,name=name,**fields)
        result={}
        try:
            yield result
        except BaseException as error:
            result.pop('status',None)
            self.emit('end',spanId=identifier,parentId=parent,name=name,**fields,
                durationSeconds=round(time.monotonic()-started,6),status='cancelled' if 'cancel' in str(error).lower() else 'error',
                error=error_evidence(error),**result)
            raise
        else:
            status=result.pop('status','ok')
            self.emit('end',spanId=identifier,parentId=parent,name=name,**fields,
                durationSeconds=round(time.monotonic()-started,6),status=status,**result)
        finally:self.local.span=parent


def traced(name, *, result=False):
    """Instrument existing boundaries without changing task/control semantics."""
    def decorate(function):
        @wraps(function)
        def call(self,*args,**kwargs):
            trace=getattr(self,'trace',None)
            if trace is None:return function(self,*args,**kwargs)
            fields={'planner':getattr(self,'planner_lane',None),
                    'planningRound':getattr(self,'planning_rounds',None),
                    'controlStep':getattr(self,'steps',None),
                    'modelCall':getattr(self,'calls',None)}
            with trace.span(name,**fields) as details:
                value=function(self,*args,**kwargs)
                if name=='runtime_lifecycle':details['status']=self.status
                if result:
                    details['result']=value
                    if isinstance(value,dict) and (value.get('error') or value.get('passed') is False):details['status']='rejected'
                return value
        return call
    return decorate
