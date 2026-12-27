"""单进程 TTL + LRU。同键请求只由第一个调用者计算，其他线程共享 Future。"""

from collections import OrderedDict
from concurrent.futures import Future
from copy import deepcopy
from threading import Lock
from time import perf_counter


class QueryCache:
    def __init__(self, capacity: int, ttl: float):
        self.capacity = capacity
        self.ttl = ttl
        self._values = OrderedDict()
        self._pending = {}
        self._lock = Lock()

    def discard(self, key):
        with self._lock:
            self._values.pop(key, None)

    def get_or_compute(self, key, compute, deadline, *, cacheable=bool):
        """返回独立副本和命中状态。锁仅保护内存中的登记表，绝不持锁等待 I/O。"""
        with self._lock:
            now = perf_counter()
            if now >= deadline:
                raise TimeoutError
            item = self._values.get(key)
            if item is not None and item[0] > now:
                self._values.move_to_end(key)
                return deepcopy(item[1]), "hit"
            self._values.pop(key, None)
            pending = self._pending.get(key)
            owner = pending is None
            if owner:
                pending = self._pending[key] = Future()

        if not owner:
            # 等待者只控制自己的等待时间，不能取消其他请求共享的计算。
            value = pending.result(timeout=max(0, deadline - perf_counter()))
            return deepcopy(value), "shared"

        try:
            value = compute()
            if perf_counter() >= deadline:
                raise TimeoutError
            if cacheable(value):
                with self._lock:
                    now = perf_counter()
                    self._values[key] = (now + self.ttl, value)
                    while len(self._values) > self.capacity:
                        # 命中不会续期。只在写满时找一个过期项，全部有效才淘汰最久未访问的项。
                        oldest = next(iter(self._values))
                        expired = (
                            k for k, (expires_at, _) in self._values.items() if expires_at <= now
                        )
                        self._values.pop(next(expired, oldest))
        except BaseException as exc:
            pending.set_exception(exc)
            raise
        else:
            pending.set_result(value)
            return deepcopy(value), "miss"
        finally:
            with self._lock:
                self._pending.pop(key, None)

# 定义了三个缓存
embeddings = QueryCache(512, 30 * 60)   #	查询文本对应的向量
candidates = QueryCache(256, 5 * 60)    # 	两路召回的候选排名等信息
rerankings = QueryCache(256, 10 * 60)   #   重排模型的打分结果
