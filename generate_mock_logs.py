"""
generate_mock_logs.py

Generates realistic mock application logs across multiple services and versions.
Produces log lines covering P1-P4 priorities and all categories defined in the spec.
"""

import os
import random
import datetime

SERVICES = [
    ("payment-service", "v1.2.3"),
    ("payment-service", "v1.3.0"),
    ("auth-service",    "v2.0.1"),
    ("api-gateway",     "v3.1.0"),
]

LOG_LEVELS = ["DEBUG", "INFO", "WARN", "ERROR", "CRITICAL"]

# Weighted level distribution: mostly INFO/DEBUG, fewer errors
LEVEL_WEIGHTS = [15, 50, 15, 15, 5]

# Category-rich message templates keyed by (level, category)
MESSAGES = {
    ("CRITICAL", "Infrastructure"): [
        "OutOfMemoryError: Java heap space exhausted, killing process",
        "OOM killer invoked - memory limit exceeded, process terminated",
        "FATAL: disk write failed, filesystem at 100% capacity",
        "JVM crash detected: Segmentation fault in heap allocation",
        "CPU usage at 99.8%%, system unresponsive",
    ],
    ("CRITICAL", "Database"): [
        "FATAL: Cannot acquire database connection - connection pool exhausted",
        "Replica failover failed: primary database unreachable for 120s",
        "SQL execution timeout after 30000ms on query: SELECT * FROM transactions",
        "Database corruption detected on table 'orders' - rolling back",
    ],
    ("CRITICAL", "Authentication"): [
        "FATAL: JWT signing key rotation failed - all auth tokens invalidated",
        "Brute-force lockout triggered: 500 failed login attempts in 60s from 192.168.1.1",
    ],
    ("ERROR", "Database"): [
        "Failed to connect to replica database after 3 retries",
        "Connection pool timeout after 5000ms - no idle connections available",
        "SQL error: deadlock detected on table 'payments', transaction rolled back",
        "DuplicateKeyException on INSERT into orders table for order_id=99812",
        "Database connection dropped unexpectedly, reconnecting...",
    ],
    ("ERROR", "Authentication"): [
        "Invalid JWT token: signature verification failed for user session",
        "Permission denied: user 'analyst' lacks WRITE access to /admin/reports",
        "OAuth token exchange failed: authorization code already consumed",
        "Login failed for user 'john.doe@example.com' - account locked",
        "Token refresh rejected: refresh token expired for session abc123",
    ],
    ("ERROR", "Network/API"): [
        "HTTP 502 Bad Gateway: upstream service payment-processor not responding",
        "Request timeout after 10000ms calling downstream API /api/v2/checkout",
        "REST call to inventory-service returned 500 Internal Server Error",
        "Gateway timeout: no response from auth-service within SLA threshold",
        "HTTP client error: connection refused on host db-replica-2.internal:5432",
    ],
    ("ERROR", "Infrastructure"): [
        "Memory allocation failed: requested 512MB but only 128MB available",
        "Heap dump triggered: used heap 1.8GB / max 2.0GB",
        "Disk I/O error on /var/data: read timeout after 3 retries",
    ],
    ("WARN", "Database"): [
        "Slow query detected (2340ms): SELECT * FROM audit_logs WHERE created_at > '2024-01-01'",
        "Connection pool utilization at 85%% - approaching limit",
        "SQL WARNING: missing index on 'user_id' column causing full table scan",
        "Replica lag is 8.2 seconds behind primary database",
    ],
    ("WARN", "Authentication"): [
        "JWT token expiring in 300 seconds for session user_id=4821",
        "Multiple failed login attempts (3) for user 'admin@company.com'",
        "Permission check bypassed for deprecated /legacy/auth endpoint",
    ],
    ("WARN", "Network/API"): [
        "HTTP 429 Too Many Requests from client IP 10.0.0.42 - rate limit enforced",
        "REST response time degraded: /api/checkout avg 1800ms (threshold: 1000ms)",
        "API gateway retry #2 for request to payment-processor service",
        "HTTP keep-alive connection pool shrinking: 45 idle connections closed",
    ],
    ("WARN", "Infrastructure"): [
        "Memory usage at 78%% - approaching configured threshold of 80%%",
        "CPU sustained above 70%% for last 5 minutes",
        "Disk usage at 92%% on /var/log partition",
    ],
    ("INFO", "Database"): [
        "Database connection pool initialized with 50 max connections",
        "SQL migration v20240501_001 applied successfully in 340ms",
        "Replica sync completed - 0 seconds lag behind primary",
        "Connection pool health check passed: 12/50 connections active",
    ],
    ("INFO", "Authentication"): [
        "User 'alice@example.com' logged in successfully from IP 192.168.0.10",
        "JWT token issued for user_id=3321, expires in 3600s",
        "OAuth2 authorization granted for client_id=mobile_app_v3",
        "Password reset email dispatched to user john@company.com",
    ],
    ("INFO", "Network/API"): [
        "HTTP 200 OK: GET /api/v1/products completed in 45ms",
        "API request received: POST /api/v2/checkout from client_id=frontend",
        "REST API rate limiter configured: 1000 req/min per IP",
        "HTTP connection pool warmed up: 20 persistent connections established",
    ],
    ("INFO", "Infrastructure"): [
        "Service startup complete - all health checks passed",
        "Memory usage: heap 430MB / 2048MB, non-heap 120MB",
        "CPU utilization nominal: 22%% over last 60 seconds",
        "Scheduled maintenance window starting in 15 minutes",
    ],
    ("INFO", "General"): [
        "Application version v1.2.3 initialized successfully",
        "Feature flag 'new_checkout_flow' enabled for 10%% of traffic",
        "Cache eviction completed: 1204 expired entries removed",
        "Batch job 'daily_report' completed in 12.4 seconds",
        "Config reload triggered - 3 new settings applied",
    ],
    ("DEBUG", "General"): [
        "Processing request_id=abc-9281 through middleware chain",
        "Cache hit for key 'product:catalog:page:3'",
        "Serialized response payload: 2.1KB for endpoint /api/products",
        "Thread pool queue depth: 4 pending tasks",
        "Session store lookup for session_id=xyz-0012 completed in 1ms",
    ],
    ("DEBUG", "Database"): [
        "Executing prepared statement: SELECT id, name FROM users WHERE email=?",
        "Connection checked out from pool - 8/50 in use",
        "Transaction BEGIN issued for order processing flow",
        "Query plan cache hit for statement hash 0xABCD1234",
    ],
}

def _pick_message_and_category(level: str) -> tuple[str, str]:
    candidates = [(cat, msgs) for (lvl, cat), msgs in MESSAGES.items() if lvl == level]
    if not candidates:
        return "Application event occurred", "General"
    cat, msgs = random.choice(candidates)
    return random.choice(msgs), cat


def _random_component() -> str:
    components = [
        "DatabasePool", "AuthManager", "ApiGateway", "PaymentProcessor",
        "SessionStore", "ConfigLoader", "CacheManager", "MetricsCollector",
        "RequestRouter", "TokenValidator", "JobScheduler", "HealthChecker",
    ]
    return random.choice(components)


def generate_logs_for_service(app: str, version: str, n_lines: int) -> list[str]:
    lines = []
    ts = datetime.datetime(2024, 5, 1, 0, 0, 0)
    delta_range = (1, 30)  # seconds between log entries

    for i in range(n_lines):
        ts += datetime.timedelta(seconds=random.randint(*delta_range))
        level = random.choices(LOG_LEVELS, weights=LEVEL_WEIGHTS)[0]
        component = _random_component()
        message, _ = _pick_message_and_category(level)

        # Occasional malformed lines to test edge-case handling (~2%)
        if random.random() < 0.02:
            lines.append(f"<<MALFORMED_ENTRY_{i}>> unparseable garbage line %%%%")
            continue

        line = f"{ts.strftime('%Y-%m-%dT%H:%M:%S.000Z')} [{level}] [{component}] {message}"
        lines.append(line)

    return lines


def main():
    base_dir = os.path.join(os.path.dirname(__file__), "mock_logs")

    for app, version in SERVICES:
        # Scale: give payment-service v1.2.3 more lines to simulate high traffic
        n = 800 if (app == "payment-service" and version == "v1.2.3") else 300

        log_dir = os.path.join(base_dir, app, version)
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "app.log")

        lines = generate_logs_for_service(app, version, n)

        with open(log_path, "w") as f:
            f.write("\n".join(lines) + "\n")

        print(f"[OK] Generated {len(lines):>5} lines -> {log_path}")

    print("\nMock log generation complete.")


if __name__ == "__main__":
    main()
