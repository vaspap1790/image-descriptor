import pytest

from image_descriptor.errors import ConfigurationError
from image_descriptor.web.settings import WebSettings


def test_defaults_are_safe_for_a_laptop() -> None:
    settings = WebSettings.from_env({})
    assert (settings.host, settings.port, settings.visitor_header) == ("127.0.0.1", 8000, None)
    assert settings.secret_key != WebSettings.from_env({}).secret_key


def test_values_of_a_server_and_hidden_secret() -> None:
    env = {"HOST": "0.0.0.0", "PORT": "10000", "SECRET_KEY": "s3cret", "VISITOR_IP_HEADER": "X-IP"}  # noqa: S104
    settings = WebSettings.from_env(env)
    assert settings == WebSettings("s3cret", "0.0.0.0", 10000, "X-IP")  # noqa: S104
    assert "s3cret" not in repr(settings)


@pytest.mark.parametrize("port", ["web", "0", "70000", "-1", "8.5"])
def test_wrong_port_is_explained(port: str) -> None:
    with pytest.raises(ConfigurationError, match="PORT"):
        WebSettings.from_env({"PORT": port})
