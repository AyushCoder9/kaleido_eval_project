from datetime import date
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from product.store import LimitExceeded, complete, get_one, reserve

@pytest.mark.asyncio
async def test_limits_rollback_and_owner_isolation(tmp_path):
    engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path}/test.db')
    async with engine.begin() as c:
        for sql in [
            'CREATE TABLE kaleido_accounts(owner_id TEXT PRIMARY KEY)',
            'CREATE TABLE kaleido_evaluations(id TEXT PRIMARY KEY, owner_id TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP, status TEXT, input TEXT, result TEXT)',
            'CREATE TABLE kaleido_usage_daily(owner_id TEXT, day DATE, used INTEGER, PRIMARY KEY(owner_id,day))',
            'CREATE TABLE kaleido_global_usage_daily(day DATE PRIMARY KEY, used INTEGER)',
        ]: await c.execute(text(sql))
    day = date(2026, 1, 1)
    first, second = uuid4(), uuid4()
    await reserve(engine, owner_id='a', evaluation_id=first, payload={'text':'hello'}, global_limit=2, user_limit=1, today=day)
    with pytest.raises(LimitExceeded):
        await reserve(engine, owner_id='a', evaluation_id=uuid4(), payload={}, global_limit=2, user_limit=1, today=day)
    # A rejected user reservation must roll back its global reservation.
    await reserve(engine, owner_id='b', evaluation_id=second, payload={}, global_limit=2, user_limit=1, today=day)
    with pytest.raises(LimitExceeded):
        await reserve(engine, owner_id='c', evaluation_id=uuid4(), payload={}, global_limit=2, user_limit=1, today=day)
    assert await get_one(engine, owner_id='b', evaluation_id=first) is None
    assert not await complete(engine, owner_id='b', evaluation_id=first, result={'score': 1})
    assert await complete(engine, owner_id='a', evaluation_id=first, result={'score': 1})
    assert not await complete(engine, owner_id='a', evaluation_id=first, result={'score': 2})
    assert (await get_one(engine, owner_id='a', evaluation_id=first))['status'] == 'completed'
    await engine.dispose()
