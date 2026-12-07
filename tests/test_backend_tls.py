"""The worker's calls to an https backend (L9 part A): each one verified, chain and host name, against the private
authority's certificate and nothing else. A stand-in backend answers over TLS with a leaf made for the test: one the
authority issued for this address, one of another authority, one issued for another name."""

from __future__ import annotations

import ssl
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import httpx
import pytest

from gmshield_worker import health, main, settings
from gmshield_worker.backend.client import (
    JobsApi,
    backend_httpx_args,
    fetch_contract_version,
    state_index_recipe,
)
from gmshield_worker.backend.files import JobFiles
from gmshield_worker.ingestion import step
from gmshield_worker.lanes import build_lanes, search
from gmshield_worker.lanes.handlers import handlers_for
from gmshield_worker.log import new_trace_id
from gmshield_worker.settings import BACKEND_URL, MODE, SettingsRefused, check_settings
from tests.conftest import StandIn, log_lines, serving
from tests.test_main import running, wait_for
from tests.test_settings import COMPLETE

CREDENTIAL = "w" * 64
EC = ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-noenc"]


def openssl(*arguments: str) -> None:
    # The image's openssl with fixed arguments, never a shell or a user's value.
    subprocess.run(["openssl", *arguments], check=True, capture_output=True, timeout=60)  # noqa: S603, S607


@dataclass(frozen=True)
class Authority:
    """A throwaway authority: its certificate, and the leaves it issued (each a folder with `tls.crt` and `tls.key`)."""

    folder: Path

    @property
    def ca(self) -> str:
        return str(self.folder / "ca.crt")

    def leaf(self, name: str, subject_alt_name: str) -> Path:
        out = self.folder / name
        out.mkdir()
        (out / "leaf.ext").write_text(
            f"subjectAltName={subject_alt_name}\nbasicConstraints=critical,CA:FALSE\n"
            "keyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth\n"
        )
        openssl("req", *EC, "-keyout", str(out / "tls.key"), "-out", str(out / "tls.csr"), "-subj", f"/CN={name}")
        openssl(
            "x509", "-req", "-in", str(out / "tls.csr"), "-CA", self.ca, "-CAkey", str(self.folder / "ca.key"),
            "-CAcreateserial", "-days", "2", "-extfile", str(out / "leaf.ext"), "-out", str(out / "tls.crt"),
        )  # fmt: skip
        return out


def authority(folder: Path) -> Authority:
    folder.mkdir()
    openssl(
        "req", "-x509", *EC, "-keyout", str(folder / "ca.key"), "-out", str(folder / "ca.crt"), "-days", "2",
        "-subj", f"/CN=GMshield test authority {folder.name}",
        "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign,cRLSign",
    )  # fmt: skip
    return Authority(folder)


@dataclass(frozen=True)
class Leaves:
    """The private authority's certificate and the three leaves a backend may show."""

    ca: str
    trusted: Path
    foreign: Path
    other_name: Path


@pytest.fixture(scope="module")
def leaves(tmp_path_factory: pytest.TempPathFactory) -> Leaves:
    base = tmp_path_factory.mktemp("authorities")
    private, other = authority(base / "private"), authority(base / "other")
    here = "DNS:gmshield-backend,DNS:localhost,IP:127.0.0.1"
    return Leaves(
        ca=private.ca,
        trusted=private.leaf("gmshield-backend", here),
        foreign=other.leaf("gmshield-backend", here),
        other_name=private.leaf("another-service", "DNS:another-service"),
    )


@contextmanager
def backend(leaf: Path, *, highest: ssl.TLSVersion | None = None, state: StandIn | None = None) -> Iterator[StandIn]:
    """The stand-in backend over TLS, showing the given leaf (`state`: one that is already served elsewhere)."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(leaf / "tls.crt", leaf / "tls.key")
    if highest is not None:
        context.maximum_version = highest
    yield from serving(state or StandIn(credential=CREDENTIAL), context)


def checked_for(url: str, ca: str) -> settings.Settings:
    return check_settings({MODE: "test", BACKEND_URL: url}, ca_file=ca)


def test_every_call_to_an_https_backend_is_verified_against_the_private_authority(
    leaves: Leaves, tmp_path: Path
) -> None:
    with backend(leaves.trusted) as stand_in:
        checked = checked_for(stand_in.url, leaves.ca)
        tls = backend_httpx_args(checked)
        assert checked.backend_ca_file == leaves.ca
        assert tls is not None

        # The JSON calls: the version, the recipe, a claim.
        assert fetch_contract_version(stand_in.url, new_trace_id(), credential=CREDENTIAL, httpx_args=tls).status == 200
        assert state_index_recipe(stand_in.url, new_trace_id(), credential=CREDENTIAL, httpx_args=tls).stated
        job_id = stand_in.offer("ingestion", {"stage": "clean"}, trace_id=new_trace_id(), inputs={"source": b"pdf"})
        claim = JobsApi(stand_in.url, CREDENTIAL, httpx_args=tls).claim(UUID(job_id), new_trace_id())
        assert claim.job is not None

        # The files: an input down, an output up.
        files = JobFiles(stand_in.url, CREDENTIAL, tls)
        assert files.download(claim.job, "source", tmp_path / "source.pdf") == 3
        (tmp_path / "out.bin").write_bytes(b"output")
        assert files.upload(claim.job, tmp_path / "out.bin").size == 6

        # The name is verified too: the same leaf also names localhost.
        by_name = stand_in.url.replace("127.0.0.1", "localhost")
        assert fetch_contract_version(by_name, new_trace_id(), credential=CREDENTIAL, httpx_args=tls).status == 200


def test_the_lanes_and_the_handlers_reach_an_https_backend_through_the_same_verification(
    leaves: Leaves, tmp_path: Path
) -> None:
    with backend(leaves.trusted) as stand_in:
        stand_in.credential = settings.TEST_MODE_WORKER_CREDENTIAL
        checked = checked_for(stand_in.url, leaves.ca)

        # The lanes' job routes: a claim.
        first, second = build_lanes(checked, new_trace_id()).lanes
        assert first.api is second.api
        job_id = stand_in.offer("ingestion", {"stage": "clean"}, trace_id=new_trace_id(), inputs={"source": b"pdf"})
        claim = first.api.claim(UUID(job_id), new_trace_id())
        assert claim.job is not None

        # The handlers' files and their reader of passages and records.
        handlers = handlers_for(checked)
        ingestion = handlers[step.KIND]
        assert isinstance(ingestion, step.IngestionStep)
        assert ingestion.files.download(claim.job, "source", tmp_path / "source.pdf") == 3
        searching = handlers[search.KIND]
        assert isinstance(searching, search.SearchJob)
        assert isinstance(searching.reader, JobsApi)
        assert searching.reader.httpx_args is not None
        assert isinstance(searching.reader.httpx_args["verify"], ssl.SSLContext)

    # An http address: no TLS argument at all, as before.
    plain = check_settings({MODE: "test"})
    api = build_lanes(plain, new_trace_id()).lanes[0].api
    assert isinstance(api, JobsApi)
    assert api.httpx_args is None


def test_the_context_trusts_the_private_authority_only_and_speaks_tls_1_3(leaves: Leaves) -> None:
    tls = backend_httpx_args(checked_for("https://gmshield-backend:8443", leaves.ca))

    assert tls is not None
    context = tls["verify"]
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True
    assert context.minimum_version == ssl.TLSVersion.TLSv1_3
    # One certificate in all: the system's authorities are not loaded.
    assert context.cert_store_stats() == {"x509": 1, "crl": 0, "x509_ca": 1}


@pytest.mark.parametrize("shown", ["foreign", "other_name"])
def test_a_leaf_of_another_authority_or_for_another_name_fails_every_call_and_nothing_is_sent(
    leaves: Leaves, tmp_path: Path, shown: str
) -> None:
    # The same backend twice: over plain HTTP, where the test itself claims a job, and over TLS with the leaf
    # under test.
    state = StandIn(credential=CREDENTIAL)
    with contextmanager(serving)(state):
        plain_url = state.url
        job_id = state.offer("ingestion", {"stage": "clean"}, trace_id=new_trace_id(), inputs={"source": b"pdf"})
        claim = JobsApi(plain_url, CREDENTIAL).claim(UUID(job_id), new_trace_id())
        assert claim.job is not None
        seen = len(state.requests)
        with backend(getattr(leaves, shown), state=state) as stand_in:
            tls = backend_httpx_args(checked_for(stand_in.url, leaves.ca))

            with pytest.raises(httpx.ConnectError):
                fetch_contract_version(stand_in.url, new_trace_id(), credential=CREDENTIAL, httpx_args=tls)
            with pytest.raises(httpx.ConnectError):
                state_index_recipe(stand_in.url, new_trace_id(), credential=CREDENTIAL, httpx_args=tls)
            with pytest.raises(httpx.ConnectError):
                JobsApi(stand_in.url, CREDENTIAL, httpx_args=tls).claim(UUID(job_id), new_trace_id())
            files = JobFiles(stand_in.url, CREDENTIAL, tls)
            with pytest.raises(httpx.ConnectError):
                files.download(claim.job, "source", tmp_path / "source.pdf")
            (tmp_path / "out.bin").write_bytes(b"output")
            with pytest.raises(httpx.ConnectError):
                files.upload(claim.job, tmp_path / "out.bin")

        # No request, and so no credential or grant, reached the backend that could not prove who it is.
        assert len(state.requests) == seen
        assert not (tmp_path / "source.pdf").exists()
        assert state.outputs == {}


def test_a_backend_limited_to_tls_1_2_is_not_called(leaves: Leaves) -> None:
    with backend(leaves.trusted, highest=ssl.TLSVersion.TLSv1_2) as stand_in:
        tls = backend_httpx_args(checked_for(stand_in.url, leaves.ca))

        with pytest.raises(httpx.ConnectError):
            fetch_contract_version(stand_in.url, new_trace_id(), credential=CREDENTIAL, httpx_args=tls)
        assert stand_in.requests == []


def test_the_supervisor_treats_a_backend_that_fails_verification_as_unreachable(
    leaves: Leaves, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(settings, "CA_FILE", leaves.ca)
    health_file = tmp_path / "healthy"
    with backend(leaves.foreign) as stand_in:
        environment = {MODE: "test", BACKEND_URL: stand_in.url, "GMSHIELD_WORK_DIR": str(tmp_path / "work")}
        with running(environment, health_file):
            wait_for(lambda: capsys.readouterr().out.count('"event":"backend.unreachable"') >= 1)
            assert not health.is_healthy(health_file)
        assert stand_in.requests == []


def test_the_worker_starts_and_becomes_healthy_over_https(
    leaves: Leaves, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(settings, "CA_FILE", leaves.ca)
    health_file = tmp_path / "healthy"
    with backend(leaves.trusted) as stand_in:
        stand_in.credential = settings.TEST_MODE_WORKER_CREDENTIAL
        environment = {MODE: "test", BACKEND_URL: stand_in.url, "GMSHIELD_WORK_DIR": str(tmp_path / "work")}
        with running(environment, health_file) as result:
            wait_for(lambda: health.is_healthy(health_file) and bool(stand_in.recipe_statements))
        assert result["status"] == 0
    lines = log_lines(capsys.readouterr().out)
    checked = next(line for line in lines if line["event"] == "startup.checked")
    assert checked["backendTls"] is True
    assert stand_in.recipe_statements  # the recipe went over the same verified connection


@pytest.mark.parametrize("mode", ["test", "production"])
@pytest.mark.parametrize("certificate", ["missing", "empty", "not a certificate", "a folder"])
def test_an_https_address_without_a_usable_authority_certificate_is_refused_by_name(
    tmp_path: Path, mode: str, certificate: str
) -> None:
    ca = tmp_path / "ca.crt"
    if certificate == "empty":
        ca.write_text("")
    elif certificate == "not a certificate":
        ca.write_text("-----BEGIN CERTIFICATE-----\nnot one\n-----END CERTIFICATE-----\n")
    elif certificate == "a folder":
        ca.mkdir()
    environment = {MODE: "test"} if mode == "test" else dict(COMPLETE)
    environment[BACKEND_URL] = "https://gmshield-backend:8443"

    with pytest.raises(SettingsRefused) as refused:
        check_settings(environment, ca_file=str(ca))

    assert refused.value.reason == "setting.invalid"
    assert refused.value.settings == [BACKEND_URL]
    assert str(refused.value) == f"setting.invalid: {BACKEND_URL}"
    assert refused.value.__cause__ is None and str(tmp_path) not in repr(refused.value)


def test_a_start_with_an_https_address_and_no_certificate_mounted_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Nothing is mounted at /run/gmshield/certs here, as in a worker deployed without `certs`.
    environment = {
        MODE: "test",
        BACKEND_URL: "https://gmshield-backend:8443",
        "GMSHIELD_WORK_DIR": str(tmp_path / "work"),
    }
    with running(environment, tmp_path / "healthy") as result:
        wait_for(lambda: "status" in result)
    assert result["status"] == main.REFUSED_EXIT_STATUS
    refused = log_lines(capsys.readouterr().err)[-1]
    assert refused["event"] == "startup.refused"
    assert refused["reason"] == "setting.invalid"
    assert refused["settings"] == [BACKEND_URL]


def test_an_http_address_needs_no_certificate_and_is_called_as_before(stand_in: StandIn, tmp_path: Path) -> None:
    checked = check_settings({MODE: "test", BACKEND_URL: stand_in.url}, ca_file=str(tmp_path / "none.crt"))

    assert checked.backend_ca_file is None
    assert backend_httpx_args(checked) is None
    assert fetch_contract_version(stand_in.url, new_trace_id(), httpx_args=backend_httpx_args(checked)).status == 200
    assert check_settings(dict(COMPLETE)).backend_ca_file is None
