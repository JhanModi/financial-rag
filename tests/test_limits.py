from datetime import UTC, datetime

from filings_rag.limits import RateLimiter


class Clock:
    def __init__(self, start: float):
        self.now = start

    def __call__(self) -> float:
        return self.now


NOON = datetime(2026, 12, 12, 12, tzinfo=UTC).timestamp()


def limiter(per_day=50, per_visitor_hour=10, clock=None):
    return RateLimiter(per_day, per_visitor_hour, min_gap_s=5, clock=clock or Clock(NOON))


def test_questions_are_counted_against_the_day():
    clock = Clock(NOON)
    limits = limiter(per_day=2, clock=clock)
    assert limits.acquire("a") is None
    clock.now += 10
    assert limits.acquire("b") is None
    assert limits.left_today() == 0
    clock.now += 10
    assert "used up" in limits.acquire("c")


def test_the_daily_cap_resets_at_midnight_utc():
    clock = Clock(NOON)
    limits = limiter(per_day=1, clock=clock)
    assert limits.acquire("a") is None
    clock.now += 12 * 3600
    assert limits.left_today() == 1
    assert limits.acquire("a") is None


def test_one_visitor_cannot_use_up_the_day():
    clock = Clock(NOON)
    limits = limiter(per_visitor_hour=2, clock=clock)
    for _ in range(2):
        assert limits.acquire("a") is None
        clock.now += 60
    assert "this hour" in limits.acquire("a")
    assert limits.acquire("b") is None  # others still can
    clock.now += 3600
    assert limits.acquire("a") is None


def test_questions_need_a_short_gap():
    clock = Clock(NOON)
    limits = limiter(clock=clock)
    assert limits.acquire("a") is None
    clock.now += 1
    assert "few seconds" in limits.acquire("a")
    clock.now += 5
    assert limits.acquire("a") is None


def test_refused_questions_are_not_counted():
    clock = Clock(NOON)
    limits = limiter(per_day=5, clock=clock)
    limits.acquire("a")
    limits.acquire("a")  # too soon: refused
    assert limits.left_today() == 4
