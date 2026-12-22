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
