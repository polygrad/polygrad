"""Reviewed diagnostics do not permit new warnings, stale proofs or incomplete runs."""

import copy
import json
import runpy
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_verify_uses_reviewed_analysis():
    rule = next(line for line in (ROOT / 'Makefile').read_text(encoding='utf-8').splitlines() if line.startswith('verify:'))
    assert 'test-analyze-reviewed' in rule.split()
    assert 'analyze' not in rule.split()


@pytest.mark.parametrize('cuda, hip', [(0, 0), (1, 0), (0, 1)])
def test_reviewed_analysis_uses_the_same_sources_across_host_backends(cuda, hip):
    review = json.loads((ROOT / 'test/fixtures/analyzer_reviews.json').read_text())
    plan = subprocess.check_output(
        ['make', '--no-print-directory', '-n', 'test-analyze-reviewed',
         f'HAS_CUDA={cuda}', f'HAS_HIP={hip}', 'HAS_X86=1'],
        cwd=ROOT, text=True)
    args = shlex.split(plan.replace('\\\n', ' '))
    for field in ('sources', 'flags'):
        selected = shlex.split(args[args.index('--' + field) + 1])
        assert selected == review['context'][field]


def test_context_tracks_cli_headers(tmp_path):
    check = runpy.run_path(str(ROOT / 'scripts/check_analyzer.py'))
    (tmp_path/'cli').mkdir()
    (tmp_path/'cli/main.c').write_text('#include "io.h"\n')
    header = tmp_path/'cli/io.h'; header.write_text('int open_model(void);\n')
    before = check['context'](tmp_path, ['cli/main.c'], [], 'clang test')
    assert 'cli/io.h' in before['source_inputs']
    header.write_text('int open_model(int flags);\n')
    assert check['context'](tmp_path, ['cli/main.c'], [], 'clang test') != before


@pytest.fixture
def case():
    check = runpy.run_path(str(ROOT / 'scripts/check_analyzer.py'))
    diagnostic = dict(path='src/owner.c', line=4, column=2, message='possible NULL', checker='core.NullDereference')
    context = dict(sources=['src/owner.c'], flags=['-std=c11'], clang='clang test',
                   source_inputs={'src/owner.c': 'hash'})
    review = dict(schema_version=1, context=context,
                  diagnostics=[dict(diagnostic, disposition='false_positive', rationale='Checked caller admits nonnull.')])
    log = '==> src/owner.c\nsrc/owner.c:4:2: warning: possible NULL [core.NullDereference]\nanalyzer-exit: src/owner.c 0\n'
    return check, context, review, log


def test_reviewed_warning_keeps_raw_failure_visible(case):
    check, context, review, log = case
    report = check['evaluate'](log, 2, context, review)
    assert report['status'] == 'passed'
    assert report['raw_exit_code'] == 2
    assert report['reviewed_warnings'] == 1


@pytest.mark.parametrize('mutation', ['new', 'duplicate', 'error', 'tool_exit', 'incomplete', 'unparsed'])
def test_reviewed_gate_rejects_new_or_incomplete_diagnostics(case, mutation):
    check, context, review, log = case
    if mutation == 'new':
        log = log.replace('possible NULL', 'different bug')
    elif mutation == 'duplicate':
        log += 'src/owner.c:4:2: warning: possible NULL [core.NullDereference]\n'
    elif mutation == 'error':
        log += 'src/owner.c:9:2: error: failed to compile\n'
    elif mutation == 'tool_exit':
        log = log.replace('analyzer-exit: src/owner.c 0', 'analyzer-exit: src/owner.c 139')
    elif mutation == 'incomplete':
        log = log.replace('analyzer-exit: src/owner.c 0', '')
    else:
        log += 'clang: warning: unknown diagnostic format\n'
    assert check['evaluate'](log, 2, context, review)['status'] == 'failed'


@pytest.mark.parametrize('field', ['sources', 'flags', 'clang', 'source_inputs'])
def test_reviewed_gate_rejects_stale_context(case, field):
    check, context, review, log = case
    changed = copy.deepcopy(context)
    changed[field] = [] if isinstance(context[field], list) else 'changed'
    assert check['evaluate'](log, 2, changed, review)['status'] == 'failed'


def test_review_requires_reason_and_exact_disposition(case):
    check, context, review, log = case
    review['diagnostics'][0]['rationale'] = ''
    assert check['evaluate'](log, 2, context, review)['status'] == 'failed'


def test_clean_raw_run_needs_no_warning_allowances(case):
    check, context, review, _ = case
    report = check['evaluate']('==> src/owner.c\nanalyzer-exit: src/owner.c 0\n', 0, context, review)
    assert report['status'] == 'passed'
    assert report['reviewed_warnings'] == 0


def test_warning_without_nonzero_raw_gate_is_inconsistent(case):
    check, context, review, log = case
    assert check['evaluate'](log, 0, context, review)['status'] == 'failed'


def test_default_output_preserves_repeated_runs(case, tmp_path, monkeypatch):
    check, _, _, _ = case
    main = check['main']
    monkeypatch.setitem(main.__globals__, 'ROOT', tmp_path)
    (tmp_path / 'owner.c').write_text('/* analyzer fixture */\n')
    current = check['context'](tmp_path, ['owner.c'], [], 'test clang\n')
    review = tmp_path / 'review.json'
    review.write_text(json.dumps(dict(schema_version=1, context=current, diagnostics=[])))

    def run(command, **kwargs):
        if '--version' in command:
            return SimpleNamespace(stdout='test clang\n', returncode=0)
        kwargs['stdout'].write('analyzer-exit: owner.c 0\n')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(main.__globals__['subprocess'], 'run', run)
    monkeypatch.setattr(sys, 'argv', ['check_analyzer.py', '--review', str(review),
                                    '--sources', 'owner.c', '--flags', ''])
    assert main() == 0
    first = list((tmp_path / 'temp').glob('analyzer-reviewed-*/report.json'))
    assert len(first) == 1
    saved = first[0].read_bytes()
    assert main() == 0
    assert len(list((tmp_path / 'temp').glob('analyzer-reviewed-*/report.json'))) == 2
    assert first[0].read_bytes() == saved
    # Explicit release evidence paths remain immutable, not silently replaced.
    sys.argv.extend(['--output', str(first[0].parent)])
    with pytest.raises(FileExistsError):
        main()
    assert first[0].read_bytes() == saved
