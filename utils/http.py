"""Shared HTTP client: connection pooling, timeouts and retries with backoff."""

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class HttpClient:
    def __init__(self, timeout: float = 10, retries: int = 3, backoff: float = 0.5):
        self.timeout = timeout
        retry = Retry(
            total=retries,
            backoff_factor=backoff,  # 0.5s, 1s, 2s ...
            status_forcelist=(429, 500, 502, 503, 504),
            # Every call we make is a read, including the Places POST search.
            allowed_methods=frozenset({"GET", "POST"}),
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        self.session = requests.Session()
        adapter = HTTPAdapter(max_retries=retry, pool_maxsize=20)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def get(self, url: str, **kwargs) -> requests.Response:
        kwargs.setdefault("timeout", self.timeout)
        return self.session.get(url, **kwargs)

    def post(self, url: str, **kwargs) -> requests.Response:
        kwargs.setdefault("timeout", self.timeout)
        return self.session.post(url, **kwargs)
