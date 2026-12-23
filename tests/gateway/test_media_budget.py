from concurrent.futures import ThreadPoolExecutor

from gateway.media_budget import budget_allows, month_spend_eur, record_usage, report


def test_media_budget_parallel_writes_and_report(tmp_path):
    path = tmp_path / "shared" / "usage.sqlite"

    def write(i):
        record_usage(path, profile=f"p{i}", platform="telegram", chat_id="c", user_id=str(i),
                     feature="audio", provider="edge", model="", units=10, credits=2.5,
                     cost_eur=0.25, status="ok", token=str(i))

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(write, range(2)))
    assert month_spend_eur(path) == 0.5
    assert budget_allows(path, 149.6, 150) is False
    assert len(report(path)) == 2


def test_default_path_raises_instead_of_a_ledger_in_the_working_directory(monkeypatch):
    import pytest

    import hermes_constants
    from gateway.media_budget import _default_path

    def no_home():
        raise RuntimeError("Could not determine home directory")

    monkeypatch.setattr(hermes_constants, "get_hermes_home", no_home)
    with pytest.raises(RuntimeError):
        _default_path()


def test_default_path_is_shared_next_to_the_profiles(monkeypatch, tmp_path):
    import hermes_constants
    from gateway.media_budget import _default_path

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path / "profiles" / "board-x")
    assert _default_path() == tmp_path / "shared" / "media-usage.sqlite"
