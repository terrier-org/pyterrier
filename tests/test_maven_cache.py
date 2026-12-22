import io
import json
import multiprocessing
import threading
import time
import urllib.error
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

from pyterrier.java import mavenresolver as maven


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('PYTERRIER_HOME', str(tmp_path / 'cache'))
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    monkeypatch.delenv('PYTERRIER_MAVEN_OFFLINE', raising=False)
    monkeypatch.delenv('PYTERRIER_MAVEN_UPDATE_POLICY', raising=False)
    monkeypatch.setattr(maven, '_online_mode', maven.OnlineMode.UNSET)
    monkeypatch.setattr(maven, '_update_policy', None)
    monkeypatch.setattr(maven, '_refresh_requested_at', 0.0)


def metadata_path():
    return Path(maven.pt.io.pyterrier_home()) / 'maven-metadata/org.test/pkg.json'


def put_metadata(data):
    path = metadata_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def local_jar(version, suffix=''):
    path = Path(maven.pt.io.pyterrier_home()) / f'pkg-{version}{suffix}.jar'
    path.write_bytes(b'local')
    return path


class Response:
    def __init__(self, body, headers=None):
        self.body = body
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        return self.body


def test_cache_policy_conditional_and_refresh(monkeypatch):
    calls = []

    def fetch(request, timeout):
        calls.append(request)
        if len(calls) == 1:
            return Response(b'<metadata><versioning><latest>1.2</latest></versioning></metadata>',
                            {'ETag': '"abc"', 'Last-Modified': 'Wed, 21 Oct 2015 07:28:00 GMT'})
        raise urllib.error.HTTPError(request.full_url, 304, 'Not Modified', {}, None)

    monkeypatch.setattr(maven.urllib.request, 'urlopen', fetch)
    assert maven.latest_version_num('org.test', 'pkg') == '1.2'
    assert maven.latest_version_num('org.test', 'pkg') == '1.2'
    assert len(calls) == 1
    data = json.loads(metadata_path().read_text())
    data['checked_at'] = time.time() - 86401
    put_metadata(data)
    assert maven.latest_version_num('org.test', 'pkg') == '1.2'
    assert calls[-1].get_header('If-none-match') == '"abc"'
    assert calls[-1].get_header('If-modified-since') == 'Wed, 21 Oct 2015 07:28:00 GMT'
    assert json.loads(metadata_path().read_text())['checked_at'] > data['checked_at']
    maven.set_update_policy('never')
    maven.refresh()
    assert maven.latest_version_num('org.test', 'pkg') == '1.2'
    assert maven.latest_version_num('org.test', 'pkg') == '1.2'
    assert len(calls) == 3


def test_weekly_offline_and_local_maven(monkeypatch):
    monkeypatch.setenv('PYTERRIER_MAVEN_UPDATE_POLICY', 'weekly')
    put_metadata({'latest': '3.0', 'checked_at': time.time() - 2 * 86400})
    with patch.object(maven.urllib.request, 'urlopen', side_effect=AssertionError('network')):
        assert maven.latest_version_num('org.test', 'pkg') == '3.0'
        monkeypatch.setenv('PYTERRIER_MAVEN_OFFLINE', 'true')
        local_jar('2.0')
        local_jar('4.0', '-jar-with-dependencies')
        repo = Path.home() / '.m2/repository/org/test/pkg/2.5'
        repo.mkdir(parents=True)
        (repo / 'pkg-2.5.jar').touch()
        assert maven.latest_version_num('org.test', 'pkg') == '2.5'
        assert maven.latest_version_num('org.test', 'pkg', 'jar-with-dependencies') == '4.0'
        with pytest.raises(ValueError, match='local version'):
            maven.latest_version_num('org.test', 'missing')


def test_never_without_cache_and_explicit_refresh(monkeypatch):
    maven.set_update_policy('never')
    local_jar('1.0')
    with patch.object(maven.urllib.request, 'urlopen', side_effect=AssertionError('network')):
        with pytest.warns(UserWarning, match='updates disabled'):
            assert maven.latest_version_num('org.test', 'pkg') == '1.0'
    maven.refresh()
    monkeypatch.setattr(maven.urllib.request, 'urlopen', lambda *args, **kwargs: Response(
        b'<metadata><latest>2.0</latest></metadata>'))
    assert maven.latest_version_num('org.test', 'pkg') == '2.0'


def test_retry_after_persisted_and_respected(monkeypatch):
    local_jar('1.0')
    put_metadata({'latest': '2.0', 'checked_at': 1})
    calls = []

    def rate_limit(request, timeout):
        calls.append(request)
        raise urllib.error.HTTPError(request.full_url, 429, 'rate limited', {'Retry-After': '120'}, None)

    monkeypatch.setattr(maven.urllib.request, 'urlopen', rate_limit)
    with pytest.warns(UserWarning, match='HTTP 429'):
        assert maven.latest_version_num('org.test', 'pkg') == '1.0'
    assert json.loads(metadata_path().read_text())['cooldown_until'] > time.time() + 100
    maven.refresh()
    with pytest.warns(UserWarning, match='cooldown'):
        assert maven.latest_version_num('org.test', 'pkg') == '1.0'
    assert len(calls) == 1
    assert maven._retry_after({'Retry-After': 'Wed, 21 Oct 2015 07:28:00 GMT'}, 0) == 1445412480


def test_failure_fallback_and_missing_local(monkeypatch):
    def fail(*args, **kwargs):
        raise urllib.error.URLError('unavailable')
    monkeypatch.setattr(maven.urllib.request, 'urlopen', fail)
    local_jar('1.0')
    with pytest.warns(UserWarning, match='using local version'):
        assert maven.latest_version_num('org.test', 'pkg') == '1.0'
    with pytest.raises(ValueError, match='no local'):
        maven.latest_version_num('org.test', 'missing')


def test_download_failure_falls_back_only_for_automatic_version(monkeypatch):
    put_metadata({'latest': '2.0', 'checked_at': time.time()})
    local = local_jar('1.0')
    monkeypatch.setattr(maven.pt.io, 'download', lambda *args, **kwargs: (_ for _ in ()).throw(
        urllib.error.URLError('unavailable')))
    with pytest.warns(UserWarning, match='using local version 1.0'):
        assert maven.resolve_latest_jar('org.test', 'pkg') == ('1.0', str(local))
    with pytest.raises(maven.MavenDownloadError):
        maven.get_package_jar('org.test', 'pkg', '2.0')


def test_download_rate_limit_blocks_subsequent_requests(monkeypatch):
    put_metadata({'latest': '2.0', 'checked_at': time.time()})
    local = local_jar('1.0')
    calls = []

    def rate_limit(url, *args, **kwargs):
        calls.append(url)
        raise urllib.error.HTTPError(url, 429, 'rate limited', {'Retry-After': '120'}, None)

    monkeypatch.setattr(maven.pt.io, 'download', rate_limit)
    with pytest.warns(UserWarning, match='using local version 1.0'):
        assert maven.resolve_latest_jar('org.test', 'pkg') == ('1.0', str(local))
    with pytest.warns(UserWarning, match='cooldown'):
        assert maven.resolve_latest_jar('org.test', 'pkg') == ('1.0', str(local))
    with pytest.raises(maven.MavenDownloadError, match='cooldown'):
        maven.get_package_jar('org.test', 'pkg', '2.0')
    assert len(calls) == 1


def test_explicit_terrier_versions_skip_metadata(monkeypatch):
    from pyterrier.terrier import java

    monkeypatch.setattr(java, 'configure', {
        'terrier_version': '5.10', 'helper_version': '0.0.8', 'force_download': True
    })
    monkeypatch.setattr(maven, 'latest_version_num', lambda *args, **kwargs: pytest.fail('metadata requested'))
    calls = []
    monkeypatch.setattr(maven, 'get_package_jar', lambda org, pkg, version, **kwargs: calls.append(
        (pkg, version)) or pkg)
    class Config:
        def add_classpath(self, jar):
            pass
    java.TerrierJavaInit().pre_init(Config())
    assert calls == [('terrier-assemblies', '5.10'), ('terrier-python-helper', '0.0.8')]


def test_automatic_terrier_fallback_records_selected_versions(monkeypatch):
    from pyterrier.terrier import java

    config = {'terrier_version': None, 'helper_version': None, 'force_download': True}
    monkeypatch.setattr(java, 'configure', config)
    monkeypatch.setattr(maven, 'resolve_latest_jar', lambda org, pkg, **kwargs: (
        ('5.9', 'assemblies.jar') if pkg == 'terrier-assemblies' else ('0.0.7', 'helper.jar')))
    jars = []
    class Config:
        def add_classpath(self, jar):
            jars.append(jar)
    java.TerrierJavaInit().pre_init(Config())
    assert (config['terrier_version'], config['helper_version']) == ('5.9', '0.0.7')
    assert jars == ['assemblies.jar', 'helper.jar']


def test_failed_download_preserves_existing_file(tmp_path, monkeypatch):
    target = tmp_path / 'pkg-1.0.jar'
    target.write_bytes(b'existing')
    monkeypatch.setattr(maven.pt.io, 'download', lambda *args, **kwargs: (_ for _ in ()).throw(
        urllib.error.URLError('unavailable')))
    with pytest.warns(UserWarning, match='using cached'):
        assert maven.get_package_jar('org.test', 'pkg', '1.0', str(tmp_path), force_download=True) == str(target)
    assert target.read_bytes() == b'existing'
    monkeypatch.setattr(maven.pt.io, 'download', lambda url, path, **kwargs: Path(path).write_bytes(b'bad'))
    with pytest.raises(zipfile.BadZipFile):
        maven.get_package_jar('org.test', 'pkg', '1.0', str(tmp_path), force_download=True)
    assert target.read_bytes() == b'existing'


def _resolve_and_download(base_url):
    maven.MAVEN_BASE_URL = base_url
    version = maven.latest_version_num('org.test', 'pkg')
    return maven.get_package_jar('org.test', 'pkg', version)


def test_concurrent_processes_share_metadata_and_download(monkeypatch):
    content = io.BytesIO()
    with zipfile.ZipFile(content, 'w') as archive:
        archive.writestr('entry', 'contents')
    jar = content.getvalue()
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            time.sleep(0.1)
            data = b'<metadata><latest>1.0</latest></metadata>' if self.path.endswith('.xml') else jar
            self.send_response(200)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        base_url = f'http://127.0.0.1:{server.server_port}/'
        with multiprocessing.get_context('spawn').Pool(6) as pool:
            results = pool.map(_resolve_and_download, [base_url] * 6)
        assert len(set(results)) == 1
        assert Path(results[0]).read_bytes() == jar
        assert len(requests) == 2
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
