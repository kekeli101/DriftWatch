"""Domain errors raised by services and mapped to HTTP responses by the API."""


class ServiceError(Exception):
    code = "error"
    http_status = 400


class NotFoundError(ServiceError):
    code = "not_found"
    http_status = 404


class ConflictError(ServiceError):
    code = "conflict"
    http_status = 409


class InvalidRequestError(ServiceError):
    code = "invalid_request"
    http_status = 422


class MonitoringRunFailed(ServiceError):
    """A run started but raised; its failure is recorded in monitoring_runs."""

    code = "monitoring_failed"
    http_status = 500
