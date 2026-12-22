from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import timezone
from email.message import Message
from email.utils import parsedate_to_datetime
from enum import Enum
import errno
import json
import os
from pathlib import Path
import re
import tempfile
import time
import urllib.error
import urllib.request
from warnings import warn
from xml.parsers.expat import ExpatError
from xml.dom import minidom
import zipfile
from typing import Any, TextIO, cast

from packaging.version import Version
import pyterrier as pt

MAVEN_BASE_URL = "https://repo1.maven.org/maven2/"
JITPACK_BASE_URL = "https://jitpack.io/"
USER_AGENT = f"PyTerrier/{pt.__version__} (https://github.com/terrier-org/pyterrier)"


class OnlineMode(Enum):
    ONLINE = 'ONLINE'
    OFFLINE = 'OFFLINE'
    UNSET = 'UNSET'


_online_mode = OnlineMode.UNSET
_update_policy = None
_refresh_requested_at = 0.0
_POLICY_SECONDS = {'daily': 86400, 'weekly': 604800, 'never': None}


def online_mode() -> OnlineMode:
    """Return the configured network mode, including the offline environment setting."""
    if _online_mode != OnlineMode.UNSET:
        return _online_mode
    value = os.environ.get('PYTERRIER_MAVEN_OFFLINE', 'false').lower()
    if value in ('true', '1', 'yes', 'on'):
        return OnlineMode.OFFLINE
    if value not in ('false', '0', 'no', 'off', ''):
        raise ValueError(f'Invalid PYTERRIER_MAVEN_OFFLINE value: {value!r}')
    return OnlineMode.UNSET


def offline(is_offline: bool = True) -> None:
    """Enable or disable offline mode."""
    global _online_mode
    _online_mode = OnlineMode.OFFLINE if is_offline else OnlineMode.ONLINE


def online(is_online: bool = True) -> None:
    """Enable or disable online mode."""
    offline(not is_online)


def set_update_policy(policy: str) -> None:
    """Set metadata update policy to ``daily``, ``weekly``, or ``never``."""
    if policy not in _POLICY_SECONDS:
        raise ValueError(f'Invalid Maven update policy: {policy!r}')
    global _update_policy
    _update_policy = policy


def refresh() -> None:
    """Request a metadata recheck on subsequent resolutions, subject to cooldown."""
    global _refresh_requested_at
    _refresh_requested_at = time.time()


def _policy() -> str:
    policy = _update_policy or os.environ.get('PYTERRIER_MAVEN_UPDATE_POLICY', 'daily').lower()
    if policy not in _POLICY_SECONDS:
        raise ValueError(f'Invalid Maven update policy: {policy!r}')
    return policy


@contextmanager
def _lock(path: str | Path) -> Iterator[None]:
    """Lock a persistent sidecar file; all cooperating processes must use this lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            while True:
                try:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(0.1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _metadata_path(org: str, package: str) -> Path:
    return Path(pt.io.pyterrier_home()) / 'maven-metadata' / org / f'{package}.json'


def _read_metadata(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding='utf8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError('metadata is not an object')
        for field in ('checked_at', 'cooldown_until'):
            if field in data and not isinstance(data[field], (int, float)):
                raise ValueError(f'invalid {field}')
        for field in ('latest', 'etag', 'last_modified'):
            if field in data and not isinstance(data[field], str):
                raise ValueError(f'invalid {field}')
        return data
    except FileNotFoundError:
        return {}
    except (ValueError, OSError) as exc:
        warn(f'Cannot read Maven metadata cache {path}: {exc}; rechecking')
        return {}


def _write_metadata(path: Path, data: dict[str, Any]) -> None:
    with pt.io.finalized_open(str(path), 't') as f:
        json.dump(data, cast(TextIO, f))  # noqa: PT100 (this is typing.cast, not jnius.cast)


def _retry_after(headers: Mapping[str, str] | Message, now: float) -> float:
    """Convert a Retry-After response header to an absolute cooldown timestamp.

    Called after an HTTP request returns status 429, before the cooldown is cached.
    """
    value = headers.get('Retry-After', '')
    try:
        return now + max(0, int(value))
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            return max(now, date.timestamp())
        except (TypeError, ValueError, OverflowError):
            return now + 60


def _artifact_cooldown(
    org: str, package: str, retry_headers: Mapping[str, str] | Message | None = None
) -> float:
    """Read or persist the package's Maven rate-limit cooldown."""
    path = _metadata_path(org.replace('/', '.'), package)
    with _lock(str(path) + '.lock'):
        data = _read_metadata(path)
        if retry_headers is not None:
            data['cooldown_until'] = max(data.get('cooldown_until', 0),
                                         _retry_after(retry_headers, time.time()))
            _write_metadata(path, data)
        return data.get('cooldown_until', 0)


def _local_or_raise(org: str, package: str, reason: str, artifact: str) -> str:
    version = latest_local_version_num(package, org, artifact)
    if version is None:
        raise ValueError(f'Cannot resolve {org}:{package}: {reason}; no local JAR available')
    warn(f'Cannot refresh {org}:{package}: {reason}; using local version {version}')
    return version


def latest_version_num(orgName: str, packageName: str, artifact: str = 'jar') -> str:
    """Resolve and cache the latest Maven release version under the configured policies."""
    org = orgName.replace('/', '.')
    if 'com.github' in org:
        return '-SNAPSHOT'
    if online_mode() == OnlineMode.OFFLINE:
        version = latest_local_version_num(packageName, org, artifact)
        if version is None:
            raise ValueError(f'Could not find latest local version of {packageName}')
        return version

    path = _metadata_path(org, packageName)
    url = MAVEN_BASE_URL + org.replace('.', '/') + '/' + packageName + '/maven-metadata.xml'
    with _lock(str(path) + '.lock'):
        data = _read_metadata(path)
        now = time.time()
        policy = _policy()
        latest = data.get('latest')
        if data.get('cooldown_until', 0) > now:
            return _local_or_raise(org, packageName, 'server cooldown in effect', artifact)
        if latest and data.get('checked_at', 0) >= _refresh_requested_at:
            if policy == 'never' or now - data.get('checked_at', 0) < _POLICY_SECONDS[policy]:
                return latest
        if policy == 'never' and not _refresh_requested_at:
            return _local_or_raise(org, packageName, 'metadata updates disabled', artifact)

        headers = {'User-Agent': USER_AGENT}
        if data.get('etag'):
            headers['If-None-Match'] = data['etag']
        if data.get('last_modified'):
            headers['If-Modified-Since'] = data['last_modified']
        try:
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:
                    xml = minidom.parseString(response.read())
                    nodes = xml.getElementsByTagName('latest')
                    child = cast(Any, nodes[0].firstChild) if nodes else None  # noqa: PT100 (this is typing.cast, not jnius.cast)
                    if not child or not child.nodeValue.strip():
                        raise ValueError(f'Missing latest version in {url}')
                    data = {'latest': child.nodeValue.strip(), 'checked_at': time.time()}
                    for field, header in [('etag', 'ETag'), ('last_modified', 'Last-Modified')]:
                        if response.headers.get(header):
                            data[field] = response.headers[header]
            except urllib.error.HTTPError as exc:
                if exc.code == 304 and latest:
                    data['checked_at'] = time.time()
                    data.pop('cooldown_until', None)
                elif exc.code == 429:
                    data['cooldown_until'] = _retry_after(exc.headers, time.time())
                    _write_metadata(path, data)
                    return _local_or_raise(org, packageName, f'HTTP 429 until {data["cooldown_until"]}', artifact)
                else:
                    raise
        except (urllib.error.URLError, OSError, ValueError, ExpatError) as exc:
            return _local_or_raise(org, packageName, str(exc), artifact)
        _write_metadata(path, data)
        return data['latest']


def latest_local_version_num(
    packageName: str, orgName: str | None = None, artifact: str | None = None
) -> str | None:
    """Return the newest numbered locally downloaded artifact for a package."""
    versions = []
    extension = 'pom' if artifact == 'pom' else 'jar'
    paths = list(Path(pt.io.pyterrier_home()).glob(f'{packageName}-*.{extension}'))
    if orgName:
        repo = Path.home() / '.m2' / 'repository' / orgName.replace('.', '/') / packageName
        paths.extend(repo.glob(f'*/{packageName}-*.{extension}'))
    suffix = (
        {'jar': '', 'pom': '', 'jar-with-dependencies': '-jar-with-dependencies', 'fatjar': '-fatjar'}.get(artifact)
        if artifact is not None else None
    )
    if suffix is None:
        suffix_pattern = r'(?:-jar-with-dependencies|-fatjar)?'
    else:
        suffix_pattern = re.escape(suffix)
    pattern = re.compile(rf'^{re.escape(packageName)}-([0-9]+(?:\.[0-9]+)+){suffix_pattern}\.{extension}$')
    for jar_path in paths:
        match = pattern.match(jar_path.name)
        if match:
            versions.append(Version(match.group(1)))
    return str(max(versions)) if versions else None


class MavenDownloadError(ValueError):
    """A Maven artifact could not be downloaded."""


def resolve_latest_jar(
    orgName: str, packageName: str, artifact: str = 'jar'
) -> tuple[str, str]:
    """Resolve and download an artifact, falling back locally on download failure."""
    version = latest_version_num(orgName, packageName, artifact)
    try:
        return version, get_package_jar(orgName, packageName, version, artifact=artifact)
    except MavenDownloadError as exc:
        local_version = latest_local_version_num(packageName, orgName, artifact)
        if local_version is None or local_version == version:
            raise
        warn(f'{exc}; using local version {local_version}')
        return local_version, get_package_jar(orgName, packageName, local_version, artifact=artifact)


def get_package_jar(
    orgName: str,
    packageName: str,
    version: str,
    file_path: str | os.PathLike[str] | None = None,
    artifact: str = "jar",
    force_download: bool = False,
) -> str:
    """Return a local artifact, downloading and validating it if needed."""
    if file_path is None:
        file_path = pt.io.pyterrier_home()
    org = orgName.replace('.', '/')
    suffix = '-' + artifact if artifact in ('jar-with-dependencies', 'fatjar') else ''
    ext = 'pom' if artifact == 'pom' else 'jar'
    filename = packageName + '-' + version + suffix + '.' + ext
    location = org + '/' + packageName + '/' + version + '/' + filename
    target = Path(file_path) / filename

    with _lock(str(target) + '.lock'):
        mode = online_mode()
        if target.is_file() and (not force_download or mode == OnlineMode.OFFLINE):
            return str(target)
        local = Path.home() / '.m2' / 'repository' / location
        if local.is_file():
            return str(local)
        if mode == OnlineMode.OFFLINE:
            raise ValueError(f'Offline mode, and {filename} not found')

        url = (JITPACK_BASE_URL if 'com/github' in org else MAVEN_BASE_URL) + location
        cooldown = _artifact_cooldown(org, packageName)
        if cooldown > time.time():
            if target.is_file():
                warn(f'Cannot fetch {url}: server cooldown until {cooldown}; using cached {target}')
                return str(target)
            raise MavenDownloadError(f'Cannot fetch {url}: server cooldown until {cooldown}')
        print(f'{packageName} {version} {artifact} downloading to {file_path}...')
        fd, temporary = tempfile.mkstemp(prefix=f'.{filename}.', suffix='.tmp', dir=file_path)
        os.close(fd)
        try:
            pt.io.download(url, temporary, verbose=True, headers={'User-Agent': USER_AGENT})
            if ext == 'jar':
                with zipfile.ZipFile(temporary) as jar:
                    bad_file = jar.testzip()
                    if bad_file:
                        raise ValueError(f'Corrupt entry {bad_file} in {url}')
            else:
                minidom.parse(temporary)
            os.replace(temporary, target)
        except (urllib.error.URLError, OSError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                _artifact_cooldown(org, packageName, exc.headers or {})
            if target.is_file():
                warn(f'Could not fetch {url}: {exc}; using cached {target}')
                return str(target)
            raise MavenDownloadError(f'Could not fetch {url}') from exc
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)
        print('Done')
        return str(target)
