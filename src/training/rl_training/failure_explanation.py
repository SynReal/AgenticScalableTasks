"""One bounded, report-only model explanation for a failed Agent run."""
import json
import time


TOOL = {
    'type': 'function',
    'name': 'explain_failure',
    'description': 'Explain the observed execution failure using only the supplied evidence. Do not propose unverified facts.',
    'strict': True,
    'parameters': {
        'type': 'object',
        'properties': {
            'observed_cause': {'type': 'string'},
            'contributing_factors': {'type': 'array', 'items': {'type': 'string'}},
            'evidence_refs': {'type': 'array', 'items': {'type': 'string'}},
            'uncertainty': {'type': 'string'},
            'next_adjustment': {'type': 'string'},
        },
        'required': ['observed_cause', 'contributing_factors', 'evidence_refs',
                     'uncertainty', 'next_adjustment'],
        'additionalProperties': False,
    },
}


def _bounded(value, depth=0):
    if depth > 5:
        return '[truncated]'
    if isinstance(value, dict):
        return {str(key): _bounded(item, depth + 1)
                for key, item in list(value.items())[:32]
                if not any(word in str(key).lower() for word in ('traceback', 'prompt', 'authorization', 'api_key'))}
    if isinstance(value, list):
        return [_bounded(item, depth + 1) for item in value[:12]]
    if isinstance(value, str):
        return value[:1200]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:200]


def _unavailable(reason, *, elapsed=0., requests=0, usage=None, model=None):
    result = {
        'status': 'unavailable',
        'reason': reason,
        'requestCount': requests,
        'elapsedSeconds': round(elapsed, 3),
    }
    if usage:
        result['usage'] = usage
    if model:
        result['model'] = model
    return result


def explain_failure(config, evidence, *, trace=None, client_factory=None, run_budget=None):
    """Ask the configured execution model for a single no-tools postmortem."""
    started = time.monotonic()
    client = None
    if client_factory is None:
        try:
            from .model_agent import RequestBudget, ResponsesClient
        except ImportError:
            from model_agent import RequestBudget, ResponsesClient
        def client_factory(settings):
            return ResponsesClient(settings, request_budget=RequestBudget(settings, report_parent=run_budget))
    if not config or not config.get('AGENT_API_KEY') or not config.get('AGENT_MODEL'):
        return _unavailable('model_configuration_unavailable')
    if run_budget is not None:
        budget = run_budget.snapshot()
        if budget['used'] >= budget['limit']:
            return _unavailable('model_request_budget_exhausted', model=config['AGENT_MODEL'])
    request_config = {
        **config,
        'AGENT_MODEL_CALL_BUDGET': '1',
        'AGENT_PROGRESS_CALL_BONUS': '0',
        'AGENT_API_RETRY_ATTEMPTS': '1',
        'AGENT_API_TIMEOUT_SECONDS': '20',
        'AGENT_MAX_OUTPUT_TOKENS': '1024',
    }
    try:
        client = client_factory(request_config)
        if trace:
            trace.add_secret(config.get('AGENT_API_KEY'))
            client.trace = trace
            client.planner_lane = 'failure_explanation'
            client.calls = 1
            trace.emit('failure_explanation_started', model=config.get('AGENT_MODEL'),
                       requestLimit=1, reportOnly=True)
        messages = [
            {
                'role': 'system',
                'content': (
                    'You are the execution Agent writing a postmortem for your own failed robot run. '
                    'This is report-only: no simulation, robot, or external tools are available. '
                    'Use only the supplied measurements and event references. Separate confirmed trigger '
                    'from uncertain underlying cause. Do not infer facts from missing evidence, and do not '
                    'claim task infeasibility unless directly demonstrated. Keep each field concise.'
                ),
            },
            {
                'role': 'user',
                'content': json.dumps(_bounded(evidence), ensure_ascii=False, separators=(',', ':')),
            },
        ]
        response = client(messages, [TOOL])
        calls = [item for item in response.get('output', [])
                 if item.get('type') == 'function_call' and item.get('name') == TOOL['name']]
        if response.get('status') != 'completed' or len(calls) != 1:
            result = _unavailable('model_returned_no_valid_explanation',
                elapsed=time.monotonic() - started, requests=1, model=config.get('AGENT_MODEL'))
        else:
            data = json.loads(calls[0].get('arguments', '{}'))
            fields = ('observed_cause', 'uncertainty', 'next_adjustment')
            if (any(not isinstance(data.get(key), str) for key in fields)
                    or any(not isinstance(data.get(key), list) for key in ('contributing_factors', 'evidence_refs'))
                    or any(not isinstance(item, str) for key in ('contributing_factors', 'evidence_refs')
                           for item in data[key])):
                result = _unavailable('model_returned_invalid_explanation',
                    elapsed=time.monotonic() - started, requests=1, model=config.get('AGENT_MODEL'))
            else:
                usage = response.get('usage') or {}
                result = {
                    'status': 'available',
                    'observedCause': data['observed_cause'][:1200],
                    'contributingFactors': [item[:500] for item in data['contributing_factors'][:5]],
                    'evidenceRefs': [item[:300] for item in data['evidence_refs'][:8]],
                    'uncertainty': data['uncertainty'][:800],
                    'nextAdjustment': data['next_adjustment'][:800],
                    'model': response.get('model') or config.get('AGENT_MODEL'),
                    'requestCount': 1,
                    'elapsedSeconds': round(time.monotonic() - started, 3),
                    'usage': {key: usage[key] for key in
                              ('input_tokens', 'output_tokens', 'total_tokens') if key in usage},
                }
        if trace:
            trace.emit('failure_explanation_completed', result=result, reportOnly=True)
        return result
    except Exception as error:
        message = str(error).lower()
        reason = ('model_account_quota_exhausted' if any(term in message for term in
                  ('quota', 'insufficient_quota', 'billing_hard_limit', 'credit_balance'))
                  else 'model_request_budget_exhausted' if 'budget reached' in message else 'report_request_failed')
        result = _unavailable(reason, elapsed=time.monotonic() - started,
                              requests=(client.request_budget.snapshot()['used'] if hasattr(client, 'request_budget')
                                        else int(client is not None)),
                              model=config.get('AGENT_MODEL'))
        if trace:
            trace.emit('failure_explanation_unavailable', result=result, reportOnly=True)
        return result
    finally:
        cleanup = getattr(client, '_codex_cleanup', None)
        if cleanup:
            cleanup()
