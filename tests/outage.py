"""Telling an ASF outage from a fault worth a red run.

The weekly job exists to notice change upstream, so only the service failing to answer
counts as an outage: a 5xx, a timeout, or no connection. A 401 or 403 is a credential to
fix and a 404 is a product that moved, and both still fail.
"""

from urllib.parse import urlparse

import requests


def _chain(err):
    """An exception and everything it was raised from or while handling."""
    seen = set()
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        yield err
        err = err.__cause__ or err.__context__


def outage_reason(err):
    """Why this error means a service is down, or None when it does not.

    The chain is walked because asf_search wraps what requests raised, and on a gateway's
    HTML error page dies parsing it as JSON instead. The URL is cut to its host: the rest
    carries a login code.
    """
    for link in _chain(err):
        if isinstance(link, requests.exceptions.HTTPError) and link.response is not None:
            if link.response.status_code >= 500:
                host = urlparse(link.response.url or "").hostname or "server"
                return f"{host} answered {link.response.status_code}"
        elif isinstance(link, requests.exceptions.SSLError):
            # A subclass of ConnectionError, but a certificate problem can be ours.
            return None
        elif isinstance(link, (requests.exceptions.ConnectionError,
                               requests.exceptions.Timeout,
                               requests.exceptions.ChunkedEncodingError)):
            request = getattr(link, "request", None)
            host = urlparse(getattr(request, "url", None) or "").hostname or "server"
            return f"{host} did not answer ({type(link).__name__})"
    return None
