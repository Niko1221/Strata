"""Offline Hakua release gate. Never signs, downloads, overwrites or publishes."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'terminal'))
from strata_control import feed, signing

KEY = '1daf8588d50b1049'
BASE = 'https://github.com/zapabob/Strata/releases/download/'
TARGETS = {'windows-x86_64': 'windows-x64-setup.exe', 'linux-x86_64': 'linux-x86_64.AppImage'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    require(len(dict(pairs)) == len(pairs), 'duplicate JSON key')
    return dict(pairs)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)


def contract(manifest, tag):
    version = manifest['product_version']
    require(re.fullmatch(r'(?:0|[1-9][0-9]*)(?:[.](?:0|[1-9][0-9]*)){2}', version)
            and tag == manifest['tag'] == 'v' + version, 'invalid release tag/version')
    assets = manifest['assets']
    require(isinstance(assets, list) and len(assets) == len(set(assets)), 'invalid assets')
    names = {}
    for target, suffix in TARGETS.items():
        matches = {f'Strata-{v}-{suffix}' for v in (version, tag)}.intersection(assets)
        require(len(matches) == 1, f'expected one {target} installer')
        names[target] = matches.pop()
    required = {'latest.json', feed.FEED_NAME, feed.FEED_NAME + '.sig'}
    for name in names.values():
        required.update((name, name + '.sig'))
    require(required <= set(assets), f'missing declarations: {sorted(required.difference(assets))}')
    return names


def prepare(directory, manifest, tag, pubkey, output):
    """Build app input for feed_tool build-feed --app-json, outside staging."""
    import tempfile
    sys.path.insert(0, str(ROOT / 'tools/packaging'))
    from feed_tool import set_app_platform
    require(directory.resolve() not in output.resolve().parents, 'keep unsigned inputs outside staging')
    with tempfile.TemporaryDirectory() as scratch:
        app = Path(scratch) / 'app.json'
        for target, name in contract(manifest, tag).items():
            installer = directory / name
            signature = directory / (name + '.sig')
            require(not installer.is_symlink() and not signature.is_symlink() and installer.stat().st_size,
                    'invalid installer or signature')
            set_app_platform(app, target=target, archive=installer, signature_file=signature,
                             url=BASE + tag + '/' + name, version=manifest['product_version'], pubkey=pubkey)
        with output.open('xb') as stream:
            stream.write(app.read_bytes())


def check(directory, manifest, tag, pubkey, generate=False):
    names = contract(manifest, tag)
    def asset(name):
        path = directory / name
        require(not path.is_symlink() and path.is_file() and path.stat().st_size, f'missing or empty {name}')
        return path

    payload = asset(feed.FEED_NAME).read_bytes()
    verified = feed.verify_and_parse(payload, asset(feed.FEED_NAME + '.sig').read_bytes(),
                                     source=BASE + tag + '/' + feed.FEED_NAME,
                                     trusted={KEY: signing.load_trusted_keys(environ={})[KEY]}, channel='stable')
    app = json.loads(payload.decode('utf-8'), object_pairs_hook=unique)['app']
    require(verified.app and verified.app.version == manifest['product_version'] and
            set(app['platforms']) == set(names), 'wrong app version or targets')
    for target, name in names.items():
        row = app['platforms'][target]
        installer = asset(name)
        sig = asset(name + '.sig').read_text(encoding='ascii').strip()
        require(sig and row['signature'] == sig and row['url'] == BASE + tag + '/' + name,
                f'{target}: signature or URL mismatch')
        with installer.open('rb') as stream:
            signing.minisign_verify(pubkey, sig, iter(lambda: stream.read(1 << 20), b''))
        with installer.open('rb') as stream:
            require(type(row['size']) is int and row['size'] == installer.stat().st_size and
                    row['sha256'] == hashlib.file_digest(stream, 'sha256').hexdigest(), f'{target}: size or hash')
    if generate:
        with (directory / 'latest.json').open('x', encoding='utf-8') as out:
            json.dump(app, out, indent=2, allow_nan=False)
            out.write('\n')
    require(load(asset('latest.json')) == app, 'latest.json differs from signed app')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('directory', type=Path, nargs='?')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-app', type=Path)
    modes.add_argument('--generate-latest', action='store_true')
    modes.add_argument('--manifest-only', action='store_true')
    args = parser.parse_args()
    release = load(ROOT / 'docs/data/release.json')
    if args.manifest_only and not args.directory and not args.generate_latest:
        contract(release, args.tag)
    elif args.directory and not args.manifest_only:
        config = load(ROOT / 'app/desktop/src-tauri/tauri.conf.json')
        key = config['plugins']['updater']['pubkey']
        if args.prepare_app:
            prepare(args.directory, release, args.tag, key, args.prepare_app)
        else:
            check(args.directory, release, args.tag, key, args.generate_latest)
    else:
        parser.error('provide a staging directory or --manifest-only')
