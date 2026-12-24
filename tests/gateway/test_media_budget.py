from concurrent.futures import ThreadPoolExecutor


def test_media_budget_parallel_writes_and_month_total(tmp_path):
    from gateway.media_budget import MediaBudget

    budget = MediaBudget(tmp_path / "usage.sqlite", monthly_eur=150)

    def write_one(_):
        budget.record_usage(platform="telegram", chat_id="chat", feature="audio", cost_eur=1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(write_one, range(2)))
    assert budget.month_spend_eur() == 2
    assert budget.budget_allows(148) is True
    assert budget.budget_allows(149) is False


def test_reservation_refusal_is_zero_cost_and_edge_is_free(tmp_path):
    from gateway.media_budget import MediaBudget

    budget = MediaBudget(tmp_path / "usage.sqlite", monthly_eur=1)
    allowed, ok_id = budget.reserve(estimated_eur=1, platform="telegram", chat_id="chat")
    assert allowed is True
    budget.update(ok_id, status="ok", provider="elevenlabs", cost_eur=1)
    allowed, refused_id = budget.reserve(estimated_eur=1, platform="telegram", chat_id="chat")
    assert allowed is False
    budget.update(refused_id, status="refused_budget", cost_eur=0)
    assert budget.month_spend_eur() == 1


def test_max_units_caps_the_month_of_one_feature_even_at_zero_euros(tmp_path):
    """Images already paid by a subscription cost 0 € and are capped by count."""
    from gateway.media_budget import MediaBudget

    budget = MediaBudget(tmp_path / "usage.sqlite", monthly_eur=150)
    for _ in range(2):
        allowed, row_id = budget.reserve(estimated_eur=0, max_units=2, feature="image", units=1)
        assert allowed is True
        budget.update(row_id, status="ok")
    allowed, _ = budget.reserve(estimated_eur=0, max_units=2, feature="image", units=1)
    assert allowed is False
    # Audio is another feature: the image cap does not touch it.
    allowed, _ = budget.reserve(estimated_eur=0, max_units=2, feature="audio", units=1)
    assert allowed is True


def test_max_units_ignores_refused_and_failed_rows_and_old_pending(tmp_path):
    import sqlite3

    from gateway.media_budget import MediaBudget

    path = tmp_path / "usage.sqlite"
    budget = MediaBudget(path, monthly_eur=150)
    allowed, failed_id = budget.reserve(estimated_eur=0, max_units=1, feature="image", units=1)
    assert allowed is True
    budget.update(failed_id, status="failed", units=0)
    allowed, stale_id = budget.reserve(estimated_eur=0, max_units=1, feature="image", units=1)
    assert allowed is True  # the failed row counts 0 units
    with sqlite3.connect(path) as conn:  # a pending row left by a crash more than 15 minutes ago
        conn.execute("UPDATE media_usage SET ts_utc='2000-01-01T00:00:00Z' WHERE id=?", (stale_id,))
    allowed, _live_id = budget.reserve(estimated_eur=0, max_units=1, feature="image", units=1)
    assert allowed is True  # neither the failed row nor the stale pending one counts
    allowed, _ = budget.reserve(estimated_eur=0, max_units=1, feature="image", units=1)
    assert allowed is False  # the live pending row counts
    allowed, _ = budget.reserve(estimated_eur=0, max_units=2, feature="image", units=1)
    assert allowed is True  # the refused row just written counts 0, not its 1 unit


def test_without_max_units_reserve_is_unchanged(tmp_path):
    from gateway.media_budget import MediaBudget

    budget = MediaBudget(tmp_path / "usage.sqlite", monthly_eur=1)
    for _ in range(5):
        allowed, _ = budget.reserve(estimated_eur=0, feature="image", units=1)
        assert allowed is True
