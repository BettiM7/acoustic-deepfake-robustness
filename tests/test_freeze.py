import subprocess

import pytest

from acoustic_deepfake_robustness.train import git_state, verify_freeze


def git(root, *args):
    subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', *args],
                   cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, 'init', '-q')
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'model.py').write_text('x = 1\n')
    (tmp_path / 'uv.lock').write_text('lock\n')
    git(tmp_path, 'add', '.')
    git(tmp_path, 'commit', '-q', '-m', 'protocol')
    git(tmp_path, 'tag', 'freeze')
    return tmp_path


def test_run_outputs_and_docs_do_not_make_the_protocol_dirty(repo):
    (repo / 'runs' / 'baseline_seed0').mkdir(parents=True)
    (repo / 'runs' / 'baseline_seed0' / 'history.json').write_text('[]')
    (repo / 'AGENTS.md').write_text('notes')
    state = git_state(repo)
    assert state['git_dirty'] is False and state['git_protocol_changes'] == []
    assert state['git_other_changes'] == 2 and state['git_tags_at_head'] == ['freeze']
    assert verify_freeze('freeze', repo)['freeze_commit'] == state['git_commit']


@pytest.mark.parametrize('change', ['untracked', 'modified'])
def test_protocol_changes_block_the_freeze(repo, change):
    if change == 'untracked':
        (repo / 'src' / 'new.py').write_text('y = 2\n')
    else:
        (repo / 'src' / 'model.py').write_text('x = 2\n')
    assert git_state(repo)['git_dirty'] is True
    with pytest.raises(RuntimeError, match='uncommitted protocol changes'):
        verify_freeze('freeze', repo)


def test_tag_must_point_at_head(repo):
    (repo / 'README.md').write_text('docs')
    git(repo, 'add', '.')
    git(repo, 'commit', '-q', '-m', 'later')
    with pytest.raises(RuntimeError, match='points at'):
        verify_freeze('freeze', repo)
    with pytest.raises(RuntimeError, match='not found'):
        verify_freeze('missing', repo)
