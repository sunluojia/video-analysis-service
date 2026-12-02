import asyncio
from contextlib import AsyncExitStack

from tests.factories import SERVICE_TOKEN
from video_analysis.core.config.settings import WorkerSettings
from video_analysis.core.database.engine import Database


async def test_worker_pool_holds_20_connections_and_scheduler_headroom(database_url: str) -> None:
    settings = WorkerSettings(
        service_token=SERVICE_TOKEN, thread_pool_size=20, database_pool_size=5, _env_file=None
    )
    database = Database(database_url, pool_size=settings.worker_database_pool_size, max_overflow=0)
    try:
        async with asyncio.timeout(5), AsyncExitStack() as connections:
            for _ in range(26):
                await connections.enter_async_context(database.engine.connect())
    finally:
        await database.dispose()
