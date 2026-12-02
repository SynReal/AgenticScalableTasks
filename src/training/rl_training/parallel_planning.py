"""Two bounded proposal lanes, each with its own native validation owner."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack


def race_planners(branches, plan, validate, cancelled, cleanup=None):
    """Two proposal lanes; at most one queued validation per lane.

    No lane can execute live actions. Join validators before returning a winner
    so a speculative worker cannot race the next live state transition.
    """
    errors = []
    with ExitStack() as owners:
        validators = {id(branch): owners.enter_context(ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f'native-preflight-{i}'))
            for i, branch in enumerate(branches)}
        with ThreadPoolExecutor(max_workers=len(branches), thread_name_prefix='trajectory-agent') as pool:
            def run_native(branch, operation, *args, **kwargs):
                def work():
                    if cancelled() or branch.stop_event.is_set():
                        raise RuntimeError('Candidate cancelled before validation')
                    return operation(*args, **kwargs)
                return validators[id(branch)].submit(work).result()

            def check(branch, *args, **kwargs):
                # A local IK rejection already supplies the next decision's
                # evidence. Only overlap paid speculation with native dynamics,
                # not the cheap screen, cache lookup, probe construction or a
                # final replay of an already assembled tape.
                ahead = getattr(branch.agent, 'start_lookahead', None)
                started = False

                def dynamics_started():
                    nonlocal started
                    if (not started and callable(ahead) and not kwargs.get('probe_only')
                            and not getattr(branch, 'replay_prefix', ())
                            and not cancelled() and not branch.stop_event.is_set()):
                        started = True
                        ahead()

                branch.on_dynamics_start = dynamics_started
                try:
                    result = run_native(branch, validate, branch, *args, **kwargs)
                except BaseException:
                    if callable(getattr(branch.agent,'finish_lookahead',None)):
                        branch.agent.finish_lookahead(discard=True)
                    raise
                finally:
                    branch.on_dynamics_start = None
                # A buffered alternate has not seen the new prefix or the
                # repeated collision, even if no earlier snapshot survives.
                superseded = result.get('passed') or result.get('checkpoints') or result.get('repeated_contact')
                if superseded and callable(getattr(branch.agent, 'finish_lookahead', None)):
                    branch.agent.finish_lookahead(discard=True)
                return result

            for branch in branches:
                branch._preflight = lambda *a, b=branch, **kw: check(b, *a, **kw)
                # Read-only physical queries use the same probe owner, without
                # creating an action candidate or triggering paid lookahead.
                branch._query_native = lambda op, *a, b=branch: run_native(b, op, *a)
            pending = {pool.submit(plan, branch): branch for branch in branches}
            try:
                while pending and not cancelled():
                    done, _ = wait(pending, timeout=.05, return_when=FIRST_COMPLETED)
                    for future in done:
                        branch = pending.pop(future)
                        try:
                            result = future.result()
                        except Exception as error:
                            errors.append(f'{type(error).__name__}: {error}')
                            continue
                        if result.get('program') and not cancelled():
                            return branch, result
                if cancelled():
                    return None, {'cancelled': True}
                raise RuntimeError('All trajectory planners stopped: ' + '; '.join(errors))
            finally:
                for branch in branches:
                    branch.stop_event.set()
                    branch.agent.client.cancel()
                    # Cancel before joining so an unused HTTP call cannot delay
                    # a validated winner taking control of the live instance.
                    ahead = getattr(branch.agent,'lookahead',None)
                    if ahead:ahead[0].client.cancel()
                # Queue cleanup on the same owner as construction and validation.
                # ExitStack joins owners after proposal threads have drained.
                pool.shutdown(wait=True, cancel_futures=True)
                if cleanup:
                    for branch in branches:
                        validators[id(branch)].submit(cleanup, branch)
                for branch in branches:
                    if callable(getattr(branch.agent,'finish_lookahead',None)):
                        branch.agent.finish_lookahead(discard=True)
