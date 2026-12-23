import pytest
from pydantic import SecretStr

from onecx_pipecat.config import CredentialsSettings, Settings
from onecx_pipecat.services.credentials import CredentialError, CredentialResolver


def _resolver(**refs: str) -> CredentialResolver:
    return CredentialResolver(CredentialsSettings(refs={k: SecretStr(v) for k, v in refs.items()}))


def test_resolves_known_ref():
    assert _resolver(a="s3cret").resolve("a") == "s3cret"


@pytest.mark.parametrize("ref", ["", "  ", "missing"])
def test_unknown_or_blank_ref_raises(ref):
    with pytest.raises(CredentialError):
        _resolver(a="s3cret").resolve(ref)


def test_blank_secret_raises():
    with pytest.raises(CredentialError):
        _resolver(a=" ").resolve("a")


def test_error_never_contains_secret():
    with pytest.raises(CredentialError) as exc:
        _resolver(a="s3cret").resolve("b")
    assert "s3cret" not in str(exc.value)


def test_env_json_map_is_loaded_and_secret_is_not_in_repr(monkeypatch):
    monkeypatch.setenv("ONECX_CREDENTIALS__REFS", '{"credential://p/1/api-key": "sk-topsecret"}')
    settings = Settings()
    assert CredentialResolver(settings.credentials).resolve("credential://p/1/api-key") == (
        "sk-topsecret"
    )
    assert "sk-topsecret" not in repr(settings)
    assert "sk-topsecret" not in settings.model_dump_json()


def test_provider_key_is_read_from_mounted_file_and_reloaded(tmp_path):
    directory = tmp_path / "provider-1"
    directory.mkdir()
    key = directory / "api-key"
    key.write_text("first-key")
    resolver = CredentialResolver(CredentialsSettings(directory=str(tmp_path)))
    ref = "credential://provider/provider-1/api-key"

    assert resolver.resolve(ref) == "first-key"
    key.write_text("rotated-key")
    assert resolver.resolve(ref) == "rotated-key"


@pytest.mark.parametrize(
    "ref",
    [
        "credential://provider/../api-key",
        "credential://provider/a/b/api-key",
        "credential://provider/provider-1/api-key/extra",
    ],
)
def test_invalid_provider_reference_fails_closed(tmp_path, ref):
    resolver = CredentialResolver(
        CredentialsSettings(directory=str(tmp_path), refs={ref: "fallback"})
    )
    with pytest.raises(CredentialError):
        resolver.resolve(ref)


def test_missing_or_blank_provider_file_never_uses_environment_map(tmp_path):
    ref = "credential://provider/provider-1/api-key"
    resolver = CredentialResolver(
        CredentialsSettings(directory=str(tmp_path), refs={ref: "fallback"})
    )
    with pytest.raises(CredentialError):
        resolver.resolve(ref)
    (tmp_path / "provider-1").mkdir()
    (tmp_path / "provider-1" / "api-key").write_text(" ")
    with pytest.raises(CredentialError):
        resolver.resolve(ref)
