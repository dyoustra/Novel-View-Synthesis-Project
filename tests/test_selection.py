import pytest

from nvs.selection import select_heldout, select_refs

# Real episode layout (data/frames_manifest.csv): 9 episodes over 250 frames.
BOUNDS = [(0, 36), (37, 70), (71, 86), (87, 96), (97, 105), (106, 128), (129, 135), (136, 151), (152, 249)]
EPISODE_OF = {f: e for e, (a, b) in enumerate(BOUNDS) for f in range(a, b + 1)}
ALL = sorted(EPISODE_OF)


def test_heldout_covers_every_episode_at_about_one_in_eight():
    held = select_heldout(ALL, EPISODE_OF, every=8)
    assert {EPISODE_OF[f] for f in held} == set(range(9))
    assert 28 <= len(held) <= 36


def test_heldout_never_takes_an_episode_first_frame():
    held = set(select_heldout(ALL, EPISODE_OF, every=8))
    assert not held & {a for a, _ in BOUNDS}


def test_refs_exact_count_min_two_per_episode_and_disjoint_from_heldout():
    held = set(select_heldout(ALL, EPISODE_OF))
    pool = [f for f in ALL if f not in held]
    refs = select_refs(pool, EPISODE_OF, n_refs=25, min_per_episode=2)
    assert len(refs) == len(set(refs)) == 25
    assert not set(refs) & held
    per_ep = [sum(EPISODE_OF[f] == e for f in refs) for e in range(9)]
    assert min(per_ep) >= 2
    assert per_ep[8] == max(per_ep)  # the 98-frame episode gets the most


def test_refs_only_from_registered_frames():
    pool = list(range(108, 250))  # e.g. the June baseline's coverage
    refs = select_refs(pool, EPISODE_OF, n_refs=10, min_per_episode=2)
    assert all(f in pool for f in refs)


def test_refs_rejects_impossible_request():
    with pytest.raises(ValueError):
        select_refs(ALL, EPISODE_OF, n_refs=10, min_per_episode=2)  # 9 episodes x 2 > 10
