from nvs.episodes import assign_episodes, parse_scene_cuts


def test_assign_episodes_counts_cuts_before_each_time():
    times = [0.0, 10.0, 36.0, 36.2, 70.0, 80.0]
    cuts = [36.1, 70.1]
    assert assign_episodes(times, cuts) == [0, 0, 0, 1, 1, 2]


def test_frame_exactly_at_cut_starts_new_episode():
    assert assign_episodes([5.0], [5.0]) == [1]


def test_no_cuts_means_single_episode():
    assert assign_episodes([0.0, 1.0, 2.0], []) == [0, 0, 0]


def test_unsorted_cuts_are_handled():
    assert assign_episodes([1.0, 3.0, 5.0], [4.0, 2.0]) == [0, 1, 2]


def test_parse_scene_cuts_reads_showinfo_pts_times():
    log = (
        "[Parsed_showinfo_1 @ 0x1] n:   0 pts:  1084 pts_time:36.133984 duration: 1\n"
        "some unrelated line\n"
        "[Parsed_showinfo_1 @ 0x1] n:   1 pts:  2104 pts_time:70.135026 duration: 1\n"
    )
    assert parse_scene_cuts(log) == [36.133984, 70.135026]


def test_coverage_by_episode_counts_registered_per_episode():
    from nvs.episodes import coverage_by_episode
    episode_of = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2}
    assert coverage_by_episode({0, 2, 3}, episode_of) == {0: (1, 2), 1: (2, 2), 2: (0, 1)}
