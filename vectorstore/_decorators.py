import functools
import asyncio

def lock_decorator(func):
    @functools.wraps(func)
    async def wrapper(self, *args, **kwargs):
        async with self._lock:
            return await func(self, *args, **kwargs)
    return wrapper
