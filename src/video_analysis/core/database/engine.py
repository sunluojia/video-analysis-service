from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine


class Database:
    def __init__(self, url: str, *, pool_size: int, max_overflow: int) -> None:
        self.engine = create_async_engine(
            url, pool_pre_ping=True, pool_size=pool_size, max_overflow=max_overflow
        )
        self._sessions = async_sessionmaker(self.engine, expire_on_commit=False)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[AsyncSession]:
        """一个短事务：正常结束时提交，出错时回滚。"""
        async with self._sessions.begin() as session:
            yield session

    @asynccontextmanager
    async def exclusive(self, key: int) -> AsyncIterator[bool]:
        """尝试取得会话级咨询锁，返回是否取得；多个进程中同一时刻只有一个取得。

        锁占一个连接但不开事务，持有期间照常开短事务；进程退出时随连接释放。
        """
        async with self.engine.connect() as connection:
            await connection.execution_options(isolation_level="AUTOCOMMIT")
            locked = await connection.scalar(select(func.pg_try_advisory_lock(key)))
            try:
                yield bool(locked)
            finally:
                if locked:
                    await connection.scalar(select(func.pg_advisory_unlock(key)))

    async def dispose(self) -> None:
        await self.engine.dispose()
