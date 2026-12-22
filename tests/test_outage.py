"""What the weekly run forgives, and what it must not."""

from types import SimpleNamespace

import pytest
import requests
from tests.conftest import _skip_when_down
from tests.outage import outage_reason

URL = "https://cumulus.asf.earthdatacloud.nasa.gov/login?code=secret"


def http_error(status):
    response = requests.Response()
    response.status_code = status
    response.url = URL
    return requests.exceptions.HTTPError(f"{status} for url: {URL}", response=response)


def run_phase(err, marked=True):
    """Drive the hook as pytest does when the phase it wraps raises err."""
    item = SimpleNamespace(get_closest_marker=lambda name: marked or None)
    phase = _skip_when_down(item)
    next(phase)
    phase.throw(err)


@pytest.mark.parametrize("err", [
    http_error(502), http_error(503),
    requests.exceptions.ConnectTimeout(), requests.exceptions.ReadTimeout(),
    requests.exceptions.ConnectionError(), requests.exceptions.ChunkedEncodingError(),
])
def test_a_service_that_is_down_skips(err):
    with pytest.raises(pytest.skip.Exception, match="is down"):
        run_phase(err)


@pytest.mark.parametrize("err", [
    http_error(401), http_error(403), http_error(404),
    requests.exceptions.SSLError(), AssertionError("wrong"), ValueError("bad data"),
])
def test_anything_else_still_fails(err):
    with pytest.raises(type(err)):
        run_phase(err)


def test_an_outage_is_seen_through_what_wrapped_it():
    """asf_search parses an error body as JSON, so a gateway's HTML page hides the 502."""
    try:
        try:
            raise http_error(502)
        except requests.exceptions.HTTPError:
            raise ValueError("not JSON")  # noqa: B904 - unchained, as asf_search does it
    except ValueError as err:
        assert outage_reason(err)


def test_the_reason_leaves_out_the_login_code():
    assert outage_reason(http_error(502)) == "cumulus.asf.earthdatacloud.nasa.gov answered 502"


def test_a_test_that_is_not_live_is_never_excused():
    with pytest.raises(requests.exceptions.HTTPError):
        run_phase(http_error(502), marked=False)
