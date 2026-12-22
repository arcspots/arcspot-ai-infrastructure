import os

# Automated tests use MockProvider,
# regardless of local environment configuration.
os.environ["ARCSPOT_WORKERS_JSON"] = ""
os.environ["ARCSPOT_PROVIDER"] = "mock"
os.environ["ARCSPOT_API_KEYS_JSON"] = ""
os.environ["ARCSPOT_REDIS_URL"] = ""
