#!/usr/bin/env python3
"""Strict isolated installs of locally built release artifacts; retain raw logs."""

import argparse
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def clean_environment():
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME', 'POLY_LIB', 'POLY_CORE',
                'POLYGRAD_SKIP_NATIVE', 'NODE_PATH', 'NODE_OPTIONS',
                'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER',
                'npm_config_ignore_scripts', 'NPM_CONFIG_IGNORE_SCRIPTS'):
        env.pop(key, None)
    env['POLY_DEV'] = 'cpu'
    env['DEV'] = 'CPU'
    return env


def run(command, cwd, env, log):
    print('RUN', ' '.join(map(str, command)), '->', log, flush=True)
    with log.open('w') as output:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'exit {result.returncode}: {command}; see {log}')


def only_artifact(directory, pattern):
    matches = list(directory.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f'expected exactly one {pattern} in {directory}, found {matches}')
    return matches[0].resolve()


def copy_sdk_fixtures(work):
    shutil.copyfile(ROOT / 'test/extension_macro_fixture.c', work / 'author.c')
    shutil.copyfile(ROOT / 'js/test/check_extension_methods.js', work / 'check_extension_methods.js')


def python_install(work, env, wheel=False, sdk=False):
    artifact = only_artifact(ROOT / 'py/dist', 'polygrad-*.whl' if wheel else 'polygrad-*.tar.gz')
    venv = work / 'venv'
    run([sys.executable, '-m', 'venv', str(venv)], work, env, work / 'venv.log')
    interpreter = venv / 'bin/python'
    run([str(interpreter), '-I', '-m', 'pip', 'install', '--no-cache-dir', str(artifact)],
        work, env, work / 'install.log')
    run([str(interpreter), '-I', str(ROOT / 'test/package_install_python.py')],
        work, env, work / 'runtime.log')
    if sdk:
        copy_sdk_fixtures(work)
        run([str(interpreter), '-I', str(ROOT / 'test/test_extension_sdk.py'), 'python'],
            work, env, work / 'sdk.log')
    # Retain logs and provenance; discard the bulky isolated virtualenv on pass.
    if venv.exists():
        shutil.rmtree(venv)
    for scratch in ('author.c', 'check_extension_methods.js'):
        (work / scratch).unlink(missing_ok=True)


def check_typescript(prefix, work, env):
    # Resolve declarations through the installed package and its export conditions.
    fixtures = ROOT / 'test/typescript'
    for source in fixtures.iterdir():
        shutil.copyfile(source, prefix / source.name)
    local = ROOT / 'js/node_modules/.bin/tsc'
    command = [str(local) if local.is_file() else 'tsc', '--strict', '--noEmit', '--target', 'es2020']
    run(command + ['--module', 'NodeNext', '--moduleResolution', 'NodeNext',
                   'consumer.cts', 'consumer.mts'], prefix, env, work / 'typescript-node.log')
    run(command + ['--module', 'esnext', '--moduleResolution', 'bundler',
                   '--customConditions', 'browser', '--allowSyntheticDefaultImports', 'false',
                   'browser.mts'], prefix, env, work / 'typescript-browser.log')


def node_install(work, env, npm, node, sdk=False, browser=False):
    run([npm, 'pack', '--ignore-scripts=false', '--pack-destination', str(work)],
        ROOT / 'js', env, work / 'pack.log')
    artifact = only_artifact(work, 'polygrad-*.tgz')
    artifact_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
    for lane, expected in (('native', 'native'), ('fallback', 'wasm')):
        prefix = work / lane
        prefix.mkdir()
        compiler_marker = work / 'compiler-invoked'
        if lane == 'fallback':
            compiler = work / 'failing-compiler'
            compiler.write_text('#!/bin/sh\n: > ' + shlex.quote(str(compiler_marker)) + '\nexit 1\n',
                                encoding='utf-8')
            compiler.chmod(0o700)
            install_env = dict(env, CC=str(compiler), CXX=str(compiler))
        else:
            install_env = env
        log = work / f'{lane}-install.log'
        run([npm, 'install', '--prefix', str(prefix), '--foreground-scripts',
             '--ignore-scripts=false', '--no-audit', '--no-fund', str(artifact)],
            prefix, install_env, log)
        marker = ('native addon built successfully' if lane == 'native'
                  else 'native addon build failed (will use WASM fallback)')
        install_output = log.read_text(encoding='utf-8')
        if marker not in install_output:
            raise RuntimeError(f'{lane}: install lifecycle did not report {marker!r}; see {log}')
        # node-gyp may hide compiler commands in quiet output. Prove execution
        # independently of log verbosity, in addition to checking the fallback.
        if lane == 'fallback' and not compiler_marker.is_file():
            raise RuntimeError(f'forced compiler failure was not observed; see {log}')
        addon = prefix / 'node_modules/polygrad/build/Release/polygrad_napi.node'
        if addon.exists() != (lane == 'native'):
            raise RuntimeError(f'{lane}: unexpected native addon presence at {addon}')
        run([node, str(ROOT / 'test/package_install_node.cjs'), expected],
            prefix, env, work / f'{lane}-runtime.log')
        if lane == 'native':
            check_typescript(prefix, work, env)
        # Exercise the same state transitions against installed package code,
        # before publication, rather than importing the checkout's runtime.
        run([node, '-e', '''
const path = require('node:path')
const pg = require(path.resolve('node_modules/polygrad'))
const {runLifecycleTests} = require(process.argv[1])
runLifecycleTests(opts => pg.create({core:process.argv[2],device:'cpu',...opts}))
  .then(result => { console.log(result); if (result.failed) process.exitCode = 1 })
  .catch(error => { console.error(error); process.exitCode = 1 })
''', str(ROOT / 'js/test/test_lifecycle.js'), expected],
            prefix, env, work / f'{lane}-lifecycle.log')
        if sdk:
            copy_sdk_fixtures(prefix)
            run([sys.executable, str(ROOT / 'test/test_extension_sdk.py'), expected, '--node', node],
                prefix, env, work / f'{lane}-sdk.log')
        if browser and lane == 'fallback':
            for check in ('lifecycle', 'readme'):
                run([node, str(ROOT / 'js/test/browser/run.js'), '--' + check,
                     '--package-dir', str(prefix / 'node_modules/polygrad')],
                    prefix, dict(env, POLY_BROWSER_DEVICES='auto,webgpu',
                                 TMPDIR=env.get('BROWSER_TMPDIR', env.get('TMPDIR', '/tmp'))),
                    work / f'browser-{check}.log')
        # Resolve from the installed consumer directory. Browser conditions in
        # Node verify exports only; the real WebGPU gate remains test-browser.
        for subpath, condition in (('', False), ('', True), ('/async', False),
                                   ('/async', True), ('/browser', True), ('/browser/async', True)):
            code = f'''
import assert from 'node:assert/strict';
import * as pg from 'polygrad{subpath}';
const rt = {'await pg.createAsync' if subpath.endswith('/async') else 'pg.create'}({{core:'wasm'}});
assert.deepEqual(Array.from(new rt.Tensor([1,2,3]).mul(2).toArray()), [2,4,6]);
rt.dispose();
'''
            args = [node, '--input-type=module']
            if condition:
                args.append('--conditions=browser')
            label = (subpath.replace('/', '-') or '-root') + ('-browser' if condition else '-node')
            run(args + ['-e', code], prefix, env, work / f'{lane}{label}.log')
        # Verify browser CommonJS require() exports and esbuild browser bundling
        # against the installed release tarball without consumer aliases.
        esbuild = ROOT / 'js/node_modules/.bin' / ('esbuild.cmd' if os.name == 'nt' else 'esbuild')
        for subpath in ('', '/browser', '/async', '/browser/async'):
            is_async = subpath.endswith('/async')
            slug = subpath.replace('/', '-') or '-root'
            cjs_code = (
                f"const assert = require('node:assert/strict');\n"
                f"const pg = require('polygrad{subpath}');\n"
                + (
                    "pg.createAsync({core:'wasm'}).then(rt => {\n"
                    "  assert.deepEqual(Array.from(new rt.Tensor([1,2,3]).mul(2).toArray()), [2,4,6]);\n"
                    "  rt.dispose();\n"
                    "}).catch(e => { console.error(e); process.exitCode = 1; });\n"
                    if is_async else
                    "const rt = pg.create({core:'wasm'});\n"
                    "assert.deepEqual(Array.from(new rt.Tensor([1,2,3]).mul(2).toArray()), [2,4,6]);\n"
                    "rt.dispose();\n"
                )
            )
            run([node, '--conditions=browser', '-e', cjs_code], prefix, env,
                work / f'{lane}{slug}-browser-cjs.log')
        if esbuild.exists():
            esbuild_check = '''
const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const esbuild = process.argv[1];
const cases = [
  ['polygrad', false],
  ['polygrad/browser', false],
  ['polygrad/async', true],
  ['polygrad/browser/async', true],
];
for (const [spec, isAsync] of cases) {
  for (const mode of ['import', 'require']) {
    const slug = `${mode}-${spec.replace(/\\//g, '_')}`;
    const entry = path.resolve(`esbuild-${slug}.${mode === 'import' ? 'mjs' : 'cjs'}`);
    const out = path.resolve(`esbuild-${slug}.bundle.js`);
    const src = mode === 'import'
      ? (isAsync
        ? `import { createAsync } from '${spec}'; export const run = () => createAsync({core:'wasm'});\\n`
        : `import { create } from '${spec}'; export const run = () => create({core:'wasm'});\\n`)
      : (isAsync
        ? `const { createAsync } = require('${spec}'); globalThis.__pg = () => createAsync({core:'wasm'});\\n`
        : `const { create } = require('${spec}'); globalThis.__pg = () => create({core:'wasm'});\\n`);
    fs.writeFileSync(entry, src);
    try {
      const fmt = mode === 'import' ? '--format=esm' : '--format=iife';
      const r = spawnSync(esbuild, [entry, '--bundle', '--platform=browser', fmt, `--outfile=${out}`], {
        encoding: 'utf8',
      });
      if (r.status !== 0) {
        throw new Error(`${mode} ${spec} failed:\\n${r.stderr || r.stdout}`);
      }
      const bundled = fs.readFileSync(out, 'utf8');
      const expected = isAsync ? 'core.async.js' : 'core.sync.js';
      const forbidden = isAsync ? 'core.sync.js' : 'core.async.js';
      if (!bundled.includes(expected) || bundled.includes(forbidden)) {
        throw new Error(`${mode} ${spec} bundled wrong browser core`);
      }
      console.log(`OK ${mode} ${spec}`);
    } finally {
      fs.rmSync(entry, { force: true });
      fs.rmSync(out, { force: true });
    }
  }
}
'''
            run([node, '-e', esbuild_check, str(esbuild)], prefix, env,
                work / f'{lane}-browser-esbuild.log')
    # Publication must use the tarball installed above, not a rebuild of js/.
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != artifact_hash:
        raise RuntimeError('npm tarball changed during package checks')
    (work / 'SHA256SUMS').write_text(f'{artifact_hash}  {artifact.name}\n', encoding='utf-8')
    # Retain logs, SHA256SUMS, and the tested tarball; discard bulky install trees on pass.
    for lane in ('native', 'fallback'):
        prefix = work / lane
        if prefix.exists():
            shutil.rmtree(prefix)
    for scratch in ('failing-compiler', 'compiler-invoked'):
        (work / scratch).unlink(missing_ok=True)
    print('Tested npm artifact:', artifact, 'SHA256:', artifact_hash, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['python', 'python-wheel', 'node'])
    parser.add_argument('--npm', default='npm')
    parser.add_argument('--node', default='node')
    parser.add_argument('--sdk', action='store_true', help='build authors with installed SDKs; requires Clang, C compiler and Emscripten for Wasm')
    parser.add_argument('--browser', action='store_true', help='run installed npm lifecycle contracts on browser CPU and WebGPU')
    parser.add_argument('--require-python', help='require this exact major.minor for the Python install lane')
    args = parser.parse_args()
    if args.require_python:
        actual = '.'.join(map(str, sys.version_info[:2]))
        if args.kind not in ('python', 'python-wheel') or actual != args.require_python:
            parser.error(f'Python install lane requires {args.require_python}; running {actual}')
    (ROOT / 'temp').mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'package-{args.kind}-', dir=ROOT / 'temp'))
    print('Evidence:', work, flush=True)
    env = clean_environment()
    if args.kind in ('python', 'python-wheel'):
        python_install(work, env, wheel=args.kind == 'python-wheel', sdk=args.sdk)
    else:
        node_install(work, env, args.npm, args.node, sdk=args.sdk, browser=args.browser)
    print(f'PASS: isolated {args.kind} install; logs: {work}', flush=True)


if __name__ == '__main__':
    main()
