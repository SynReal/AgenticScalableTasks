"""Codex app-server as a robot decision maker, with native tools owned by the harness.

Each planning lane gets a private stdio app-server. A dynamic tool call stays
pending during native validation. Only the next admitted decision can deliver
its result and contact the provider. Changed harness history/schemas start a
fresh ephemeral thread; in particular a discarded lookahead cannot move a robot.
"""
import contextlib
import fcntl
import hashlib
import http.server
import json
import os
from pathlib import Path
import secrets
import select
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import weakref


def packed(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(packed(value).encode()).digest()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class Provider(http.server.BaseHTTPRequestHandler):
    """Private, single-dispatch transport. Codex never receives the upstream key.

    The existing model gateway speaks non-streaming Responses. Adapt its measured
    result to Codex SSE, forwarding *Codex's* instructions and conversation. Do
    not expose host tools or pass any unvalidated model-generated item to Codex.
    """
    def log_message(self, *args):
        pass

    def setup(self):
        self.request.settimeout(2)
        super().setup()

    def do_POST(self):
        session = self.server.session
        if (self.path != '/v1/responses' or not secrets.compare_digest(
                self.headers.get('Authorization', ''), 'Bearer ' + session.ticket)):
            self.send_error(403)
            return
        length = int(self.headers.get('Content-Length', '0'))
        if not 0 < length <= 4*1024*1024 or session.dispatch is None:
            self.send_error(409)
            return
        dispatch, session.dispatch = session.dispatch, None
        try:
            request = json.loads(self.rfile.read(length))
            response = dispatch(request)
            tool = response['output'][0]
            session.provider_result = response
            # Codex requires both token counts if usage is present. Some
            # compatible providers report only a total. Preserve that receipt
            # for the harness without sending malformed usage on the wire.
            completed = dict(response)
            if not {'input_tokens', 'output_tokens'} <= completed['usage'].keys():
                completed.pop('usage')
            events = [('response.created', {'response': {'id':response['id']}}),
                      ('response.output_item.added', {'output_index':0, 'item':dict(tool, arguments='')}),
                      ('response.function_call_arguments.delta', {'item_id':tool['id'], 'output_index':0,
                                                                 'delta':tool['arguments']}),
                      ('response.output_item.done', {'output_index':0, 'item':tool}),
                      ('response.completed', {'response':completed})]
            wire = ''.join('data: '+packed(dict(fields, type=kind))+'\n\n' for kind, fields in events).encode()
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.send_header('Content-Length', str(len(wire)))
            self.end_headers()
            self.wfile.write(wire)
        except Exception as exc:
            session.failure = exc
            with contextlib.suppress(OSError):
                self.send_error(502, 'Robot provider request failed')


class Session:
    def __init__(self, binary):
        if not Path(binary).is_absolute() or not os.access(binary, os.X_OK):
            raise RuntimeError('AGENT_CODEX_BIN must name the installed absolute Codex executable')
        self.home = tempfile.TemporaryDirectory(prefix='ast-robot-codex-')
        self.server = http.server.HTTPServer(('127.0.0.1',0), Provider)
        self.server.session = self
        self.ticket = secrets.token_hex(32)
        self.pending = self.dispatch = self.failure = self.provider_result = None
        self.busy = threading.Lock()
        self.proc = None
        self.buffer = b''
        self.seq = 0
        env = {'HOME':self.home.name, 'CODEX_HOME':self.home.name, 'TMPDIR':self.home.name,
               'PATH':os.defpath, 'LANG':'C.UTF-8', 'ROBOT_PROVIDER_TICKET':self.ticket}
        opts = {'model_provider':'robot', 'model_providers.robot.name':'Robot transport',
                'model_providers.robot.base_url':f'http://127.0.0.1:{self.server.server_port}/v1',
                'model_providers.robot.env_key':'ROBOT_PROVIDER_TICKET',
                'model_providers.robot.wire_api':'responses', 'model_providers.robot.request_max_retries':0,
                'model_providers.robot.stream_max_retries':0, 'model_providers.robot.supports_websockets':False,
                'features.shell_tool':False,'features.apps':False,'features.multi_agent':False,
                'features.unified_exec':False, 'web_search':'disabled','analytics.enabled':False,
                'feedback.enabled':False}
        args = [binary, *[arg for k,v in opts.items() for arg in ('-c', k+'='+packed(v))], 'app-server']
        try:
            self.proc = subprocess.Popen(args, cwd=self.home.name, env=env, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        except BaseException:
            self.close()
            raise

    def stop(self):
        if self.proc and self.proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                self.proc.terminate()

    def close(self):
        self.stop()
        if self.proc:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdout.close()
        self.server.server_close()
        self.server.session = self.dispatch = self.failure = None
        self.home.cleanup()

    def send(self, message):
        self.proc.stdin.write((packed(message)+'\n').encode())

    def until(self, client, match):
        deadline = time.monotonic() + client.request_timeout_seconds + 20
        while time.monotonic() < deadline:
            if client.cancel_event.is_set():
                raise RuntimeError('Codex decision cancelled; no action executed')
            if self.failure:
                raise self.failure
            if b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n',1)
                event = json.loads(line)
                if match(event):
                    return event
                if 'id' in event and 'method' in event:
                    raise RuntimeError('Unexpected Codex server request: '+str(event['method']))
                if event.get('method') in ('turn/completed','error'):
                    raise RuntimeError('Codex turn ended without a validated robot tool call')
                continue
            ready,_,_ = select.select([self.proc.stdout,self.server],[],[],0.1)
            if self.server in ready:
                self.server.handle_request()
            if self.proc.stdout in ready:
                chunk = os.read(self.proc.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError('Codex app-server closed unexpectedly')
                self.buffer += chunk
        raise TimeoutError('Codex app-server decision timed out; no action executed')

    def rpc(self, client, method, params):
        self.seq += 1
        self.send({'id':self.seq, 'method':method, 'params':params})
        reply = self.until(client, lambda e:e.get('id') == self.seq and 'method' not in e)
        if 'error' in reply:
            raise RuntimeError('Codex app-server rejected '+method+': '+str(reply['error'].get('code')))
        return reply['result']

    def start(self, client, messages, tools, visual=None):
        self.rpc(client, 'initialize', {'clientInfo':{'name':'ast_robot','version':'1'},
                                        'capabilities':{'experimentalApi':True}})
        self.send({'method':'initialized'})
        thread = self.rpc(client,'thread/start',{'model':client.config['AGENT_MODEL'],'modelProvider':'robot',
            'cwd':self.home.name, 'ephemeral':True, 'sandbox':'read-only','approvalPolicy':'never',
            'environments':[], 'baseInstructions':messages[0]['content'],
            'developerInstructions':'Operate the simulation only via its provided robot tools; call one at a time.',
            'dynamicTools':[{'type':'function','name':t['name'],'description':t['description'],
                             'inputSchema':t['parameters'],'deferLoading':False} for t in tools]})
        self.thread_id = thread['thread']['id']
        inputs = [{'type':'text','text':packed(messages[1:])}]
        if visual:
            inputs.append({'type':'image', 'url':visual})
        self.rpc(client,'turn/start',{'threadId':self.thread_id,'effort':client.reasoning_effort,
            'input':inputs})

    def continuation(self, messages, tools, visual=None):
        if not self.pending:
            return None
        size, fingerprint, schema, call, rpc_id = self.pending
        if (len(messages) < size+2 or digest(messages[:size]) != fingerprint or digest(tools) != schema
                or messages[size] != call or messages[size+1].get('type') != 'function_call_output'
                or messages[size+1].get('call_id') != call['call_id']):
            return None
        items = [{'type':'inputText','text':packed(messages[size+1:])}]
        if visual:
            items.append({'type':'inputImage', 'imageUrl':visual})
        return {'id':rpc_id, 'result':{'success':True, 'contentItems':items}}


def legacy_admit(client):
    """Older deployed runners lack RequestBudget. All lanes share the private run directory."""
    root = os.environ.get('AST_RECORDING_OUTPUT_DIR')
    limit = max(1, min(64,int(client.config.get('AGENT_MODEL_CALL_BUDGET',64))))
    if not root:
        used = getattr(client,'_codex_requests',0)
        if used >= limit:
            raise RuntimeError('Codex model request budget reached')
        client._codex_requests = used + 1
        return
    with (Path(root)/'.codex-requests').open('a+') as count:
        fcntl.flock(count,fcntl.LOCK_EX)
        count.seek(0)
        used = len(count.read(limit+1))
        if used >= limit:
            raise RuntimeError('Codex model request budget reached')
        count.write('.')
        count.flush()


def forward(client, body, tools):
    allowed = {t['name'] for t in tools}
    exposed = [t for t in body['tools'] if t.get('type')=='function' and t.get('name') in allowed]
    if {t['name'] for t in exposed} != allowed:
        raise RuntimeError('Codex robot tool registry mismatch; no action executed')
    payload = {k:body[k] for k in ('input','instructions') if k in body}
    payload.update(model=client.config['AGENT_MODEL'], tools=exposed, store=False, stream=False,
                   reasoning={'effort':client.reasoning_effort}, max_output_tokens=client.max_output_tokens,
                   parallel_tool_calls=False, tool_choice='required')
    opener = urllib.request.build_opener(NoRedirect)
    for attempt in range(client.retry_attempts):
        if client.cancel_event.is_set():
            raise RuntimeError('Codex decision cancelled; no action executed')
        req = urllib.request.Request(client.config['AGENT_API_BASE_URL'].rstrip('/')+'/responses',
            data=packed(payload).encode(), headers={'Content-Type':'application/json',
            'Authorization':'Bearer '+client.config['AGENT_API_KEY']})
        if not hasattr(client,'request_budget'):
            legacy_admit(client)
        try:
            result = client._request_json(opener, req)
        except urllib.error.HTTPError as exc:
            raw, _ = client._read_http_error(exc)  # newer clients also block other lanes on quota
            if (attempt+1 == client.retry_attempts or exc.code not in (429,500,502,503,504) or
                    any(s in raw for s in ('insufficient_quota','billing_hard_limit_reached','credit_balance_too_low'))):
                raise RuntimeError('Codex model API HTTP '+str(exc.code)) from None
        except (OSError, TimeoutError):
            if attempt+1 == client.retry_attempts:
                raise RuntimeError('Codex model API transport unavailable') from None
        else:
            if (attempt+1 < client.retry_attempts and result.get('status')=='incomplete' and
                    (result.get('incomplete_details') or {}).get('reason')=='max_output_tokens' and
                    payload['max_output_tokens'] < 4096):
                payload['max_output_tokens'] = min(4096, max(2048, 2*payload['max_output_tokens']))
                continue
            break
        client.cancel_event.wait(client.retry_delay_seconds * (2**attempt))
    calls = [x for x in result.get('output',[]) if x.get('type')=='function_call']
    if (result.get('status') != 'completed' or len(calls)!=1 or calls[0].get('name') not in allowed
            or not isinstance(json.loads(calls[0]['arguments']),dict)):
        raise RuntimeError('Codex model did not return one complete allowed robot tool call; no action executed')
    tool = {k:calls[0][k] for k in ('type','name','arguments','call_id')}
    tool['id'] = calls[0].get('id') or tool['call_id']
    usage = result.get('usage') or {}
    return {'id':result['id'], 'model':result.get('model') or client.config['AGENT_MODEL'],
            'status':'completed','output':[tool],'usage':{k:usage[k] for k in ('input_tokens','output_tokens',
            'total_tokens','input_tokens_details','output_tokens_details') if k in usage}}


def decide(client, messages, tools):
    if client.cancel_event.is_set():
        raise RuntimeError('Codex decision cancelled; no action executed')
    start = time.monotonic()
    pending_visual = getattr(client, '_codex_visual', None)
    visual = None
    if (pending_visual and messages and messages[-1].get('type') == 'function_call_output'
            and messages[-1].get('call_id') == pending_visual[0]):
        visual = pending_visual[1]
    client._codex_visual = None
    session = getattr(client,'_codex_session',None)
    continuation = session.continuation(messages,tools,visual) if session else None
    if not continuation:
        if session:
            client._codex_cleanup()
        session = Session(client.config.get('AGENT_CODEX_BIN',''))
        client._codex_session = session
        client._codex_cleanup = weakref.finalize(client,session.close)
    with session.busy:
        try:
            if client.cancel_event.is_set():
                raise RuntimeError('Codex decision cancelled; no action executed')
            return drive(client,session,continuation,messages,tools,start,visual)
        finally:
            if client.cancel_event.is_set():
                client._codex_cleanup()


def cancel_session(client):
    session = getattr(client,'_codex_session',None)
    if session:
        session.stop()
        if session.busy.acquire(blocking=False):
            try:
                cleanup = getattr(client,'_codex_cleanup',None)
                if cleanup:
                    cleanup()
            finally:
                session.busy.release()


def drive(client,session,continuation,messages,tools,start,visual=None):
    session.provider_result = None
    session.dispatch = lambda body: forward(client,body,tools)
    try:
        if continuation:
            session.send(continuation)
        else:
            session.start(client,messages,tools,visual)
        event = session.until(client,lambda e:e.get('method')=='item/tool/call')
        p = event['params']
        result = session.provider_result
        if (not result or p['threadId'] != session.thread_id or p.get('namespace') or
                p['tool'] != result['output'][0]['name'] or p['callId'] != result['output'][0]['call_id'] or
                p['arguments'] != json.loads(result['output'][0]['arguments'])):
            raise RuntimeError('Codex dynamic tool call does not match the admitted model decision')
        call = result['output'][0]
        session.pending = len(messages), digest(messages), digest(tools), dict(call), event['id']
        return result
    except BaseException:
        client._codex_cleanup()
        client._codex_session = None
        raise
    finally:
        session.dispatch = None
        info = {'runtime':'codex-app-server', 'codexThreadId':getattr(session,'thread_id',None),
                'resumed':bool(continuation), 'elapsedSeconds':round(time.monotonic()-start,6),
                'responseStatus':(session.provider_result or {}).get('status')}
        client.request_diagnostics.append(info)
        if client.trace:
            client.trace.emit('codex_decision', planner=getattr(client,'planner_lane',None), **info)
