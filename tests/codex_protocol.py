"""Exercise the real local Codex binary with a loopback test provider; no API key."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json, os, sys, tempfile, threading
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src/training'))
from rl_training.model_agent import ResponsesClient,load_model_config

class Fixture(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert self.path=='/v1/responses' and self.headers['Authorization']=='Bearer test-only'
        assert {t['name'] for t in body['tools']}=={'observe'}
        self.server.calls+=1
        suffix=str(self.server.calls)
        raw=json.dumps(dict(id='resp_'+suffix,model='fixture',status='completed',
            output=[dict(type='function_call',name='observe',arguments='{}',call_id='call_'+suffix,id='fc_'+suffix)])).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)

def main():
    with HTTPServer(('127.0.0.1',0),Fixture) as server, tempfile.TemporaryDirectory() as temp:
        server.calls=0;threading.Thread(target=server.serve_forever,daemon=True).start()
        conf=Path(temp)/'test.env';conf.touch(mode=0o600)
        conf.write_text('AGENT_API_KEY=test-only\nAGENT_MODEL=fixture\nAGENT_RUNTIME=codex\nAGENT_API_BASE_URL=http://127.0.0.1:'+str(server.server_port)+'/v1\n')
        client=ResponsesClient(load_model_config(conf))
        name='observe';tools=[{'type':'function','name':name,'description':'Observe the native scene.','parameters':{'type':'object','properties':{},'additionalProperties':False}}]
        messages=[{'role':'user','content':'Observe the native scene.'}]
        try:
            r=client(messages,tools)['output'][0];assert r['name']==name
            messages.extend([r,{'type':'function_call_output','call_id':r['call_id'],'output':'{"ready":true}'}])
            assert client(messages,tools)['output'][0]['name']==name
            assert server.calls==2 and client.request_diagnostics[-1]['resumed'] and client.request_diagnostics[-1]['codexThreadId']
            print('Codex app-server: two allowlisted calls in one thread (fixture, no live inference).')
        finally: client.cancel();server.shutdown()
if __name__=='__main__':main()
