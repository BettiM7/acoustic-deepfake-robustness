import json

import torch

from scripts.run_experiments import plan, run_status


def make_run(path, tag, epochs, finished_epochs, checkpoint=True):
    path.mkdir(parents=True)
    (path / 'environment.json').write_text(json.dumps({'freeze_tag': tag}))
    (path / 'history.json').write_text(json.dumps([{'epoch': e} for e in range(1, finished_epochs + 1)]))
    torch.save({'epoch': finished_epochs}, path / 'last_checkpoint.pt')
    if checkpoint:
        (path / 'checkpoint.pt').write_bytes(b'x')


def test_run_status_classifies_runs(tmp_path):
    assert run_status(tmp_path / 'none', 'tag', 20) == 'missing'
    make_run(tmp_path / 'done', 'tag', 20, 20)
    make_run(tmp_path / 'stopped', 'tag', 20, 7)
    make_run(tmp_path / 'old', 'old-tag', 20, 20)
    (tmp_path / 'empty').mkdir()
    assert run_status(tmp_path / 'done', 'tag', 20) == 'complete'
    assert run_status(tmp_path / 'stopped', 'tag', 20) == 'incomplete'
    assert run_status(tmp_path / 'old', 'tag', 20) == 'other_freeze'
    assert run_status(tmp_path / 'empty', 'tag', 20) == 'incomplete'


def test_plan_skips_complete_and_blocks_partial(tmp_path):
    make_run(tmp_path / 'baseline_seed0', 'tag', 20, 20)
    make_run(tmp_path / 'room_seed0', 'tag', 20, 3)
    todo, done, blocked = plan(tmp_path, [0, 42], ['baseline', 'room'], 'tag', 20)
    assert done == [tmp_path / 'baseline_seed0']
    assert blocked == [(tmp_path / 'room_seed0', 'incomplete')]
    assert [(s, c) for s, c, _ in todo] == [(42, 'baseline'), (42, 'room')]
