"""Private evaluation storage. Callers must authenticate owners before invoking it."""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine


class LimitExceeded(Exception):
    pass


async def reserve(engine: AsyncEngine, *, owner_id: str, evaluation_id: UUID,
                  payload: dict, global_limit: int, user_limit: int,
                  today: date | None = None) -> None:
    """Reserve both limits and create one pending job in a single transaction.

    Call only after server-side authentication. All callers lock global then user.
    Failed jobs consume a reservation; limits do not claim to be billing caps.
    """
    if not owner_id or len(owner_id) > 255 or global_limit < 1 or user_limit < 1:
        raise ValueError('Invalid owner or limits')
    day = today or datetime.now(timezone.utc).date()
    serialized = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
    if len(serialized) > 50_000:
        raise ValueError('Payload exceeds storage limit')
    async with engine.begin() as conn:
        await conn.execute(text('INSERT INTO kaleido_accounts(owner_id) VALUES (:owner) ON CONFLICT (owner_id) DO NOTHING'), {'owner': owner_id})
        global_result = await conn.execute(text('''
            INSERT INTO kaleido_global_usage_daily(day, used) VALUES (:day, 1)
            ON CONFLICT (day) DO UPDATE SET used = kaleido_global_usage_daily.used + 1
            WHERE kaleido_global_usage_daily.used < :max RETURNING used
        '''), {'day': day, 'max': global_limit})
        if global_result.scalar_one_or_none() is None:
            raise LimitExceeded('Global daily evaluation limit reached')
        user_result = await conn.execute(text('''
            INSERT INTO kaleido_usage_daily(owner_id, day, used) VALUES (:owner, :day, 1)
            ON CONFLICT (owner_id, day) DO UPDATE SET used = kaleido_usage_daily.used + 1
            WHERE kaleido_usage_daily.used < :max RETURNING used
        '''), {'owner': owner_id, 'day': day, 'max': user_limit})
        if user_result.scalar_one_or_none() is None:
            raise LimitExceeded('Daily evaluation limit reached')
        await conn.execute(text('''
            INSERT INTO kaleido_evaluations(id, owner_id, status, input)
            VALUES (:id, :owner, 'pending', :input)
        '''), {'id': str(evaluation_id), 'owner': owner_id, 'input': serialized})


async def complete(engine: AsyncEngine, *, owner_id: str, evaluation_id: UUID, result: dict) -> bool:
    serialized = json.dumps(result, ensure_ascii=False, separators=(',', ':'))
    if len(serialized) > 50_000:
        raise ValueError('Result exceeds storage limit')
    async with engine.begin() as conn:
        updated = await conn.execute(text('''UPDATE kaleido_evaluations SET status='completed', result=:result
            WHERE id=:id AND owner_id=:owner AND status='pending' RETURNING id'''),
            {'result': serialized, 'id': str(evaluation_id), 'owner': owner_id})
        return updated.first() is not None


async def get_one(engine: AsyncEngine, *, owner_id: str, evaluation_id: UUID) -> dict | None:
    async with engine.connect() as conn:
        result = await conn.execute(text('''SELECT id, status, input, result, created_at
            FROM kaleido_evaluations WHERE id=:id AND owner_id=:owner'''),
            {'id': str(evaluation_id), 'owner': owner_id})
        row = result.mappings().first()
        return dict(row) if row else None
