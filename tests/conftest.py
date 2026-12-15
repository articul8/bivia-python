import pytest

def pytest_configure(config):
    config.addinivalue_line("markers", "integration: live API tests (need A8_API_KEY)")
