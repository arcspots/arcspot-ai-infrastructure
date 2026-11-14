import os

# Os testes automatizados utilizam o MockProvider,
# independentemente das configurações do ambiente local.
os.environ["ARCSPOT_PROVIDER"] = "mock"
