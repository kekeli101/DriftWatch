"""Thin HTTP client for the DriftWatch API.

The dashboard talks to the backend only through this client; it never
imports the detection engine (spec section 5.3).
"""

from __future__ import annotations

from typing import Any

import httpx


class ApiError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"{status}: {message}")
        self.status = status
        self.message = message


class ApiClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000", api_key: str | None = None,
                 client: httpx.Client | None = None, timeout: float = 120.0) -> None:
        headers = {"X-API-Key": api_key} if api_key else {}
        self._client = client or httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)
        if client is not None and api_key:
            self._client.headers.update(headers)
        self.prefix = "/api/v1"

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            resp = self._client.request(method, f"{self.prefix}{path}", **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(0, f"cannot reach the API: {exc}") from exc
        if resp.status_code >= 400:
            try:
                body = resp.json()
                err = body.get("error") or body.get("detail") or body
                message = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            except ValueError:
                message = resp.text[:300]
            raise ApiError(resp.status_code, message)
        return resp

    def get(self, path: str, **params: Any) -> Any:
        return self._request("GET", path, params={k: v for k, v in params.items() if v is not None}).json()

    def post(self, path: str, body: dict) -> Any:
        return self._request("POST", path, json=body).json()

    def patch(self, path: str, body: dict) -> Any:
        return self._request("PATCH", path, json=body).json()

    # --- endpoints --------------------------------------------------------------

    def health(self) -> dict:
        return self.get("/health")

    def models(self) -> list[dict]:
        return self.get("/models")

    def datasets(self, model_id: int, dataset_type: str | None = None) -> list[dict]:
        return self.get("/datasets", model_id=model_id, dataset_type=dataset_type)

    def runs(self, model_id: int, limit: int = 50, offset: int = 0) -> dict:
        return self.get("/monitoring/results", model_id=model_id, limit=limit, offset=offset)

    def run(self, run_id: str) -> dict:
        return self.get(f"/monitoring/results/{run_id}")

    def export(self, run_id: str, fmt: str) -> bytes:
        return self._request("GET", f"/monitoring/results/{run_id}/export", params={"format": fmt}).content

    def performance(self, model_id: int) -> list[dict]:
        return self.get("/monitoring/performance", model_id=model_id)

    def alerts(self, model_id: int | None = None, status: str | None = None, severity: str | None = None,
               limit: int = 200) -> dict:
        return self.get("/alerts", model_id=model_id, status=status, severity=severity, limit=limit)

    def set_alert_status(self, alert_id: str, status: str) -> dict:
        return self.patch(f"/alerts/{alert_id}", {"status": status})

    def scenarios(self) -> list[dict]:
        return self.get("/simulations/scenarios")

    def simulate(self, **body: Any) -> dict:
        return self.post("/simulations", body)
