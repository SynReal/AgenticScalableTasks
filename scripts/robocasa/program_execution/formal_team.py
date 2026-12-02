"""Expose the two-arm physics skills to the selected production Codex decision runtime."""

import json
import sys
from pathlib import Path

from plan import SKILLS


class TeamPlanner:
    def __init__(self, config, release):
        settings = config["formalExecution"]
        release = Path(release).resolve(strict=True)
        sys.path.insert(0, str(release / "src/training"))
        from rl_training import model_agent
        if Path(model_agent.__file__).resolve().parent != release / "src/training/rl_training":
            raise ValueError("Loaded execution runtime differs from the pinned release")
        values = model_agent.load_model_config()
        if values.get("AGENT_RUNTIME") != "codex":
            raise ValueError("This team program requires the configured Codex execution Agent")
        self.client = model_agent.ResponsesClient(values)
        self.model = values["AGENT_MODEL"]
        self.release = release.name
        self.messages = [{"role": "system", "content": "Operate this two-robot simulation via one tool per turn. Follow the saved ordered conditions and the latest physical observations. The native monitor determines success."}]
        descriptions = {**SKILLS, "open_fridge": "Robot0 physically opens the authored fresh-food door(s) using the handle."}
        del descriptions["open_french_doors"]
        self.tools = [{"type": "function", "name": name, "description": desc,
                       "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}
                      for name, desc in descriptions.items()]
        self.pending = None

    @property
    def requests(self):
        return self.client.request_budget.snapshot()["used"]

    def choose(self, config, program, observation, history, *, on_request):
        payload = {"observed": observation, "executed": history}
        if self.pending is None:
            payload["authoredProgram"] = program
            self.messages.append({"role": "user", "content": json.dumps(payload, ensure_ascii=False)})
        else:
            self.messages.append({"type": "function_call_output", "call_id": self.pending["call_id"],
                                  "output": json.dumps(payload, ensure_ascii=False)})
        on_request()
        result = self.client(self.messages, self.tools)
        diag = self.client.request_diagnostics[-1]
        if diag.get("runtime") != "codex-app-server" or not diag.get("codexThreadId") or result["model"] != self.model:
            raise RuntimeError("Missing Codex decision receipt")
        self.pending, = result["output"]
        if json.loads(self.pending["arguments"]) != {}:
            raise ValueError("Unexpected robot tool arguments")
        self.messages.append(self.pending)
        return self.pending["name"], {"model": self.model, "responseId": result["id"],
                                      "requestedReasoningEffort": self.client.reasoning_effort,
                                      "codexThreadId": diag["codexThreadId"], "runtime": diag["runtime"]}

    def close(self):
        self.client.cancel()
