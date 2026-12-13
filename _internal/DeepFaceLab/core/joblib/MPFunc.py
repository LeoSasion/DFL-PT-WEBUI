from .MPRemote import MPRemote
import queue
import time


class MPFunc(MPRemote):
    def __init__(self, func, *, rpc_timeout_sec=300.0):
        self.func = func
        super().__init__(rpc_timeout_sec=rpc_timeout_sec)

    def _execute(self, args, kwargs):
        return self.func(*args, **kwargs)


class MPBatchFunc(MPFunc):
    """Coalesce only pure, single-argument predictions. Each caller owns its reply."""

    def __init__(self, func, predict_batch, limit):
        self.predict_batch = predict_batch
        self.limit = max(1, min(limit, 8))
        super().__init__(func)

    def io_callback(self):
        if self._local_closed or self.closed.is_set():
            return
        requests = []
        try:
            requests.append(self.requests.get_nowait())
            cutoff = time.monotonic() + .003
            while len(requests) < self.limit:
                requests.append(self.requests.get(timeout=max(0, cutoff-time.monotonic())))
        except queue.Empty:
            pass
        except (EOFError, OSError):
            self.closed.set()
        if not requests:
            return
        try:
            live = [r for r in requests if time.monotonic() < r['deadline']]
            results = {}
            if len(live) > 1:
                try:
                    values = self.predict_batch([r['args'][0] for r in live])
                    results = dict(zip((r['id'] for r in live), values, strict=True))
                except Exception as error:
                    print(f'[merge] batch failed, retrying individually: {error}', flush=True)
            for request in requests:
                key = request['id']
                try:
                    if key in results:
                        value = results[key]
                    elif time.monotonic() < request['deadline']:
                        value = self._execute(request['args'], request['kwargs'])
                    else:
                        raise TimeoutError('RPC request expired before owner execution')
                    response = dict(id=key, ok=True, result=value)
                except Exception as error:
                    response = dict(id=key, ok=False, error=f'{type(error).__name__}: {error}')
                try:
                    request['reply'].send(response)
                except (EOFError, OSError):
                    pass
        finally:
            for request in requests:
                request['reply'].close()
