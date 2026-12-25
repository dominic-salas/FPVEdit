"""What the app relies on: progress and cancel, rendering edited shots in any order, and
the window itself (offscreen, when PySide6 is installed)."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

from fpvedit.errors import CancelledError
from fpvedit.media import find_tools, probe, run_tool_with_progress
from fpvedit.montage import Shot
from fpvedit.pairing import Alignment, Pair
from fpvedit.pipeline import (
    ClipJob,
    PipelineConfig,
    combine_clips,
    montage_parts,
    plan_in_worker,
    plan_montage,
    render_montage,
    shown_from_camera,
)
from fpvedit.render import EncodeConfig
from media_fixtures import (
    Span,
    ffmpeg_available,
    frames_shown,
    make_flight,
    make_line_clips,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg/ffprobe not on PATH"),
]

FAST = PipelineConfig(encode=EncodeConfig(preset="ultrafast"))


@pytest.fixture(scope="module")
def clips(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    folder = tmp_path_factory.mktemp("app-clips")
    small = make_flight(folder / "small.ts", [Span("idle", 4), Span("flip", 10), Span("idle", 4)])
    large = make_flight(
        folder / "large.mp4",
        [Span("active", 6), Span("flip", 10), Span("active", 6)],
        width=480,
        height=360,
        fps=60,
    )
    return small, large


@pytest.mark.parametrize("workers", [1, 2])
def test_progress_is_reported_and_cancel_stops(
    clips: tuple[Path, Path], tmp_path: Path, workers: int
) -> None:
    tools = find_tools()
    infos = [probe(tools, clip) for clip in clips]
    seen: list[tuple[str, float]] = []
    plan = plan_montage(
        tools,
        infos,
        config=FAST,
        cache_dir=tmp_path,
        progress=lambda t, s: seen.append((t, s)),
        workers=workers,
    )
    assert plan.shots
    shares = [share for _, share in seen]
    assert shares == sorted(shares) and shares[0] >= 0 and shares[-1] <= 1
    texts = {text for text, _ in seen}
    if workers == 1:
        assert texts == {f"Analysing {clip.name}" for clip in clips}
    else:
        assert all(text.startswith("Analysing 2 clips") for text in texts)

    def cancel(text: str, share: float) -> None:
        if share > 0.1:
            raise CancelledError("cancelled")

    cache = tmp_path / "cancelled"
    with pytest.raises(CancelledError):
        plan_montage(tools, infos, config=FAST, cache_dir=cache, progress=cancel, workers=workers)
    if workers == 1:
        assert not list(cache.glob("*.npz"))  # the cancelled clip was not cached


def test_parallel_analysis_gives_the_same_plan(clips: tuple[Path, Path]) -> None:
    tools = find_tools()
    infos = [probe(tools, clip) for clip in clips]
    alone = plan_montage(tools, infos, config=FAST, workers=1)
    together = plan_montage(tools, infos, config=FAST, workers=2)
    assert together.shots == alone.shots
    assert together.candidates == alone.candidates
    assert together.warnings == alone.warnings


def test_reordered_shots_render_in_the_new_order(clips: tuple[Path, Path], tmp_path: Path) -> None:
    tools = find_tools()
    infos = [probe(tools, clip) for clip in clips]
    plan = plan_montage(tools, infos, config=FAST)
    large = next(clip for clip in plan.clips if clip.info.path.name == "large.mp4")
    later, earlier = Shot(large.index, 8, 12, 1.0, ()), Shot(large.index, 1, 4, 1.0, ())
    # Going back in time within one clip needs a second part.
    assert len(montage_parts(plan.clips, [later, earlier])) == 2
    assert len(montage_parts(plan.clips, [earlier, later])) == 1
    seen: list[float] = []
    output = tmp_path / "reordered.mp4"
    length = render_montage(
        tools,
        plan.clips,
        [later, earlier, *plan.shots],
        output,
        force=False,
        encode=FAST.encode,
        progress=lambda _, share: seen.append(share),
    )
    assert output.is_file()  # validated inside render_montage
    # Measured from the file, not the renderer's own sum: every shot, every frame.
    measured = probe(tools, output, count_frames=True)
    rate = measured.video.nominal_rate
    assert rate is not None and measured.video.frame_count is not None
    shots = [later, earlier, *plan.shots]
    assert measured.video.frame_count == sum(frames_shown(s.duration, rate) for s in shots)
    assert length == pytest.approx(measured.video.frame_count / rate, abs=1e-6)
    assert seen[-1] == 1.0
    assert not list(tmp_path.glob("*.partial.mp4"))


def test_score_overlay_keeps_every_frame(clips: tuple[Path, Path], tmp_path: Path) -> None:
    tools = find_tools()
    infos = [probe(tools, clip) for clip in clips]
    plan = plan_montage(tools, infos, config=FAST)
    output = tmp_path / "scored.mp4"
    length = render_montage(
        tools, plan.clips, plan.shots, output, force=False, encode=FAST.encode, score_overlay=True
    )
    measured = probe(tools, output, count_frames=True)
    rate = measured.video.nominal_rate
    assert rate is not None and measured.video.frame_count is not None
    assert length == pytest.approx(measured.video.frame_count / rate, abs=1e-6)


def test_a_paired_goggle_recording_is_shown_from_its_camera_file(
    clips: tuple[Path, Path], tmp_path: Path
) -> None:
    tools = find_tools()
    infos = [probe(tools, clip) for clip in clips]
    plan = plan_montage(tools, infos, config=FAST)
    goggle, camera = plan.clips
    pair = Pair(goggle.index, camera.index, Alignment(6.0, 0.9, 0.5))
    inside, outside = Shot(goggle.index, 1, 5, 1.0, ()), Shot(goggle.index, 14, 18, 1.0, ())
    moved = shown_from_camera(plan.clips, [inside, outside], [pair])
    assert (moved[0].clip, moved[0].start, moved[0].end) == (camera.index, 7, 11)
    assert moved[1] == outside  # past the end of the camera file: stays on the goggles
    output = tmp_path / "paired.mp4"
    length = render_montage(
        tools,
        plan.clips,
        [inside, outside],
        output,
        force=False,
        encode=FAST.encode,
        score_overlay=True,
        pairs=[pair],
    )
    measured = probe(tools, output, count_frames=True)
    rate = measured.video.nominal_rate
    assert rate is not None and measured.video.frame_count is not None
    assert length == pytest.approx(8.0, abs=2 / float(rate))


def test_cancelled_render_leaves_no_output(clips: tuple[Path, Path], tmp_path: Path) -> None:
    tools = find_tools()
    plan = plan_montage(tools, [probe(tools, clip) for clip in clips], config=FAST)
    output = tmp_path / "cancelled.mp4"

    def cancel(text: str, share: float) -> None:
        if text.startswith("Rendering") and share > 0:
            raise CancelledError("cancelled")

    with pytest.raises(CancelledError):
        render_montage(
            tools, plan.clips, plan.shots, output, force=False, encode=FAST.encode, progress=cancel
        )
    assert list(tmp_path.iterdir()) == []


def test_tool_progress_counts_frames(tmp_path: Path) -> None:
    tools = find_tools()
    frames: list[int] = []
    args = [
        *(tools.ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi"),
        *("-i", "testsrc=size=64x64:rate=30", "-frames:v", "90", "-f", "null", "-"),
    ]
    run_tool_with_progress(args, action="test", on_frames=frames.append)
    assert frames and frames[-1] == 90


def test_window_lists_and_edits_the_shots(
    clips: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from fpvedit.app.myratings import MyRatings
    from fpvedit.app.settings import AppSettings
    from fpvedit.app.window import MainWindow, video_files
    from fpvedit.pipeline import taste_predictor
    from fpvedit.taste import Taste

    app = QApplication.instance() or QApplication([])
    tools = find_tools()
    # A settings file of its own, so the test never touches the user's settings.
    settings = AppSettings(QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat))
    window = MainWindow(tools, None, settings)
    window.show()
    try:
        window.add_paths([clips[0].parent])  # a folder: its recordings are added
        assert [p.name for p in window.clip_paths()] == sorted(c.name for c in clips)
        assert video_files([clips[0].with_name("missing.ts")]) == []
        plan = plan_montage(tools, [probe(tools, p) for p in window.clip_paths()], config=FAST)
        window._plan_ready(plan)
        review = window._review
        assert len(review._timeline._blocks) == len(plan.shots)
        review._picked(0, 0.0)  # a click on the first shot on the timeline
        before = window._current_shots()[0]
        review._trim(False, 0.25)
        assert window._current_shots()[0].start == pytest.approx(before.start + 0.25)
        review.remove_selected()
        assert len(review._timeline._blocks) == len(plan.shots) - 1
        window._undo()
        window._undo()
        assert window._current_shots() == plan.shots
        review._mine = MyRatings(tmp_path / "my-ratings.jsonl")  # not the user's file
        assert not settings.learn_taste  # rating works whether or not it filters shots
        assert not any(star.isHidden() for star in review._my_star_buttons)
        montage_before = window._current_shots()
        review.rate_current(4)  # the pilot's own stars for the open shot
        assert review._mine.stars(plan.infos[0].path, window._current_shots()[0]) == 4
        assert window._current_shots() == montage_before  # nothing changes until the next montage
        # The learned taste gives a rated shot its own stars; with fewer ratings than it
        # needs to learn, every other shot keeps the app's own stars.
        taste = taste_predictor(plan.infos, review._mine, Taste.fit(review._mine.rated_shots()))
        rated, *others = window._current_shots()
        assert taste(rated) == 4.0
        for other in others:
            assert other.quality is not None
            assert taste(other) == float(other.quality.stars)
        # An export remembers what the edit said; a file it cannot write loses only that.
        review._picked(0, 0.0)
        review.remove_selected()
        review.note_exported()
        edits = (tmp_path / "my-edits.jsonl").read_text(encoding="utf-8")
        assert '"edit": "removed"' in edits
        review._mine.edits_file = tmp_path  # a folder: appending to it fails
        review.note_exported()
        window._undo()
        # A missed shot: play a whole recording, mark a moment no shot shows.
        review._mine.edits_file = tmp_path / "my-edits.jsonl"
        review._open_finder()
        assert review._choosing == "find" and review._mode == "clip"
        clip = review._searched()
        assert clip is not None
        taken = [(s.start, s.end) for s in window._current_shots() if s.clip == clip]
        free = [
            t / 2
            for t in range(int(plan.clips[clip].analysed_duration * 2))
            if all(not a - 3 <= t / 2 < b + 3 for a, b in taken)
        ]
        assert free, "the fixture leaves room for a marked shot"
        review._find_moved(free[len(free) // 2])
        review.mark_here()
        assert review._choosing is None
        assert len(window._current_shots()) == len(plan.shots) + 1
        review.note_exported()
        assert '"edit": "marked"' in (tmp_path / "my-edits.jsonl").read_text(encoding="utf-8")
        window._undo()
        if len(plan.shots) > 1:
            review._moved(0, len(plan.shots))  # drag the first shot to the end
            assert window._current_shots()[-1] == plan.shots[0]
            window._undo()
        assert window._current_shots() == plan.shots
        app.processEvents()
        # Clips with nothing to show: said on the Clips page, never in a dialog (a dialog
        # waits for a click and stops everything, including an unattended run).
        import fpvedit.app.window as window_module

        def no_dialog(*args: object) -> None:
            raise AssertionError(f"a dialog opened: {args[1:]}")

        monkeypatch.setattr(window_module.QMessageBox, "information", no_dialog)
        empty = dataclasses.replace(plan, shots=(), candidates=(), warnings=("a.ts: no flip",))
        window._plan_ready(empty)
        monkeypatch.undo()
        assert window._pages.currentIndex() == window.CLIPS
        assert not window._clips_message.isHidden()
        assert "No flip, spin or close pass" in window._clips_message.text()
        assert "a.ts: no flip" in window._clips_message.text()
        window._clips_changed()
        assert window._clips_message.isHidden()
    finally:
        window.close()


def test_clips_analysed_one_by_one_combine_into_the_same_plan(clips: tuple[Path, Path]) -> None:
    """What the app does: analyse each clip on its own (any order), then combine."""

    class Never:
        def is_set(self) -> bool:
            return False

    class Drop:
        def put(self, item: object) -> None:
            pass

    tools = find_tools()
    infos = [probe(tools, clip) for clip in clips]
    expected = plan_montage(tools, infos, config=FAST, workers=1)
    alone = [
        plan_in_worker(ClipJob(tools, info, 7 + i, FAST, FAST.montage, None), Drop(), Never())
        for i, info in enumerate(reversed(infos))
    ]
    results = [result.moved_to(len(infos) - 1 - i) for i, result in enumerate(alone)]
    combined = combine_clips(infos, results, FAST.montage)
    assert combined.shots == expected.shots
    assert sorted(combined.candidates, key=repr) == sorted(expected.candidates, key=repr)
    assert [c.index for c in combined.clips] == [c.index for c in expected.clips]
    assert combined.warnings == expected.warnings


def test_window_analyses_clips_in_the_background(clips: tuple[Path, Path], tmp_path: Path) -> None:
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from fpvedit.app.myratings import MyRatings
    from fpvedit.app.settings import AppSettings
    from fpvedit.app.window import MainWindow

    app = QApplication.instance() or QApplication([])
    tools = find_tools()
    settings = AppSettings(QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat))
    window = MainWindow(tools, tmp_path / "cache", settings)
    window.show()

    def wait(done: object, seconds: float = 120) -> None:
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:  # type: ignore[operator]
            app.processEvents()
            time.sleep(0.05)
        assert done(), "timed out"  # type: ignore[operator]

    try:
        window.add_paths(list(clips))
        paths = window.clip_paths()

        def analysed() -> bool:
            states = [window._analysis.state(p) for p in paths]
            return all(s is not None and s.finished for s in states)

        wait(analysed)
        window._find_shots()  # nothing left to analyse: the shots are picked at once
        wait(lambda: not window._busy(), 5)
        expected = plan_montage(tools, [probe(tools, p) for p in paths], workers=1)

        def where(found: tuple[Shot, ...]) -> list[tuple[int, float, float]]:
            return [(s.clip, s.start, s.end) for s in found]

        # The same shots; the window's also carry the learned taste (always learned).
        assert where(window._current_shots()) == where(expected.shots)
        assert window._pages.currentIndex() == window.REVIEW
        # "My ratings" off (the default): every shot found is kept, whatever its stars.
        assert window._plan is not None and window._plan.left_out == ()
        shots = window._current_shots()
        assert len(shots) >= 2
        # On: a shot the pilot rated 1 star is left out; the others stay.
        window._review._mine = MyRatings(tmp_path / "my-ratings.jsonl")
        disliked = shots[0]
        window._review._mine.rate(window._plan.infos[disliked.clip].path, disliked, 1)
        settings.learn_taste = True
        window._find_shots()
        wait(lambda: not window._busy(), 5)
        # Too few ratings to learn from: the others keep the app's own stars, and those
        # below the minimum (3 unless changed) go too, unless none would be left.
        stars = [1] + [s.quality.stars for s in shots[1:] if s.quality is not None]
        bar = min(settings.min_stars, max(stars))
        expected_left = {
            (s.clip, s.start, s.end) for s, n in zip(shots, stars, strict=True) if n < bar
        }
        judged = window._plan
        assert judged is not None
        left = {(s.clip, s.start, s.end) for s in judged.left_out}
        assert (disliked.clip, disliked.start, disliked.end) in left
        assert left == expected_left
        assert len(window._current_shots()) == len(shots) - len(left)
        settings.learn_taste = False
        # Reordering the clips needs no new analysis either.
        window._clips.insertItem(0, window._clips.takeItem(1))
        window._clips_changed()
        window._find_shots()
        wait(lambda: not window._busy(), 5)
        again = plan_montage(tools, [probe(tools, p) for p in window.clip_paths()], workers=1)
        assert where(window._current_shots()) == where(again.shots)
    finally:
        window.close()
        app.processEvents()


def test_lines_cross_the_worker_process_and_follow_their_clip(tmp_path: Path) -> None:
    """The lines found in the worker reach the plan's clips, also when a clip is analysed
    on its own and moved to its place in the montage."""
    tools = find_tools()
    infos = [probe(tools, clip) for clip in make_line_clips(tmp_path)]
    alone = plan_montage(tools, infos, config=FAST, workers=1)
    pooled = plan_montage(tools, infos, config=FAST, workers=2)  # real processes: pickled
    lines = [clip.lines for clip in alone.clips]
    assert all(lines) and [clip.lines for clip in pooled.clips] == lines

    class Never:
        def is_set(self) -> bool:
            return False

    class Drop:
        def put(self, item: object) -> None:
            pass

    results = [
        plan_in_worker(ClipJob(tools, info, 5 + i, FAST, FAST.montage, None), Drop(), Never())
        for i, info in enumerate(reversed(infos))
    ]
    moved = [result.moved_to(len(infos) - 1 - i) for i, result in enumerate(results)]
    combined = combine_clips(infos, moved, FAST.montage)
    assert [clip.lines for clip in combined.clips] == lines
    assert [line.clip for clip in combined.clips for line in clip.lines] == [0, 1]


def test_window_switches_between_the_montage_and_the_lines_without_new_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from fpvedit.app.settings import AppSettings
    from fpvedit.app.window import MainWindow

    app = QApplication.instance() or QApplication([])
    tools = find_tools()
    settings = AppSettings(QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat))
    window = MainWindow(tools, tmp_path / "cache", settings)
    folder = tmp_path / "footage"
    folder.mkdir()
    line_clips = make_line_clips(folder)

    def wait(done: object, seconds: float = 120) -> None:
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:  # type: ignore[operator]
            app.processEvents()
            time.sleep(0.05)
        assert done(), "timed out"  # type: ignore[operator]

    def default_stem() -> str:
        output = window._default_output()
        assert output is not None
        return output.stem

    try:
        window.add_paths(list(line_clips))
        paths = window.clip_paths()
        wait(lambda: all((s := window._analysis.state(p)) and s.finished for p in paths))
        window._find_shots()
        wait(lambda: not window._busy() and window._plan is not None, 30)
        montage = window._current_shots()
        assert montage and not window._lines_mode
        assert default_stem().endswith("_montage")

        def no_analysis(*args: object, **kwargs: object) -> None:
            raise AssertionError("switching modes must not analyse again")

        monkeypatch.setattr("fpvedit.app.window.combine_clips", no_analysis)
        monkeypatch.setattr(window._analysis, "add", no_analysis)
        window._choose_mode(True)
        lines = window._current_shots()
        assert window._lines_mode and window._review.lines_mode
        assert len(lines) == 2  # one line in each recording
        assert all(s.duration > 10 for s in lines)
        assert default_stem().endswith("_lines")
        assert window._pages.currentIndex() == window.REVIEW
        window._choose_mode(False)
        assert window._current_shots() == montage
        assert not window._review.lines_mode
        assert default_stem().endswith("_montage")
    finally:
        window.close()


def test_the_card_shows_the_recording_kind_and_it_can_be_set_per_clip(tmp_path: Path) -> None:
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from fpvedit.app.cliplist import CHOICE, FOUND, SOURCE
    from fpvedit.app.settings import AppSettings
    from fpvedit.app.window import MainWindow
    from media_fixtures import make_clip

    analog = make_clip(
        tmp_path / "analog.mp4", pillarbox=True, grain=30, osd=True, seconds=5, fps=60
    )
    digital = make_clip(tmp_path / "digital.mp4", osd=True, seconds=5, fps=60)
    app = QApplication.instance() or QApplication([])
    settings = AppSettings(QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat))
    window = MainWindow(find_tools(), tmp_path / "cache", settings)
    window.show()

    def wait(done: object, seconds: float = 120) -> None:
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:  # type: ignore[operator]
            app.processEvents()
            time.sleep(0.05)
        assert done(), "timed out"  # type: ignore[operator]

    def analysed(path: Path) -> bool:
        state = window._analysis.state(path)
        return state is not None and state.finished

    def card(path: Path) -> dict[str, object]:
        (item,) = window._clip_items(path)
        return {
            "label": item.data(SOURCE),
            "found": item.data(FOUND),
            "choice": item.data(CHOICE),
            "tip": item.toolTip(),
        }

    try:
        window.add_paths([analog, digital])
        # Before analysis finishes nothing extra is shown.
        assert card(analog)["label"] is None and card(digital)["label"] is None
        wait(lambda: analysed(analog) and analysed(digital))
        window._refresh_clips()
        assert (card(analog)["label"], card(digital)["label"]) == ("Analog", "HDZero")
        assert "analog grain" in str(card(analog)["tip"])  # the reason is the tooltip
        assert str(analog) in str(card(analog)["tip"])
        assert "fills the frame" in str(card(digital)["tip"])
        before = window._analysis.state(analog)
        assert before is not None

        # Naming the kind of one clip analyses only that clip again.
        window._rated_clips.update({analog.resolve(), digital.resolve()})
        window._set_clip_source(str(digital), "analog")
        assert window._rated_clips == {analog.resolve()}  # only the changed clip is fed again
        assert window._analysis.state(analog) is before
        wait(lambda: analysed(digital))
        window._refresh_clips()
        named = card(digital)
        assert named["label"] == "Analog (set)"
        assert named["found"] == "HDZero"  # what it found by itself is kept for the menu
        assert named["choice"] == "analog"
        assert "chosen by the user" in str(named["tip"])
        assert card(analog)["label"] == "Analog" and card(analog)["choice"] == "auto"

        # Auto finds it out again.
        window._set_clip_source(str(digital), "auto")
        wait(lambda: analysed(digital))
        window._refresh_clips()
        assert card(digital)["label"] == "HDZero" and card(digital)["choice"] == "auto"
        assert window._analysis.state(analog) is before
    finally:
        window.close()
        app.processEvents()


def test_the_rate_page_forgets_the_shots_of_a_clip_that_is_analysed_again(tmp_path: Path) -> None:
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from fpvedit.app.myratings import MyRatings
    from fpvedit.app.ratepage import RatePage
    from media_fixtures import make_clip

    app = QApplication.instance() or QApplication([])
    tools = find_tools()
    a = probe(tools, make_clip(tmp_path / "a.mp4", seconds=2))
    b = probe(tools, make_clip(tmp_path / "b.mp4", seconds=2))
    mine = MyRatings(tmp_path / "ratings.jsonl")
    page = RatePage(tools, mine)
    try:
        old_a = [Shot(0, 0.0, 1.0, 1.0, ()), Shot(0, 1.0, 2.0, 1.0, ())]
        shots_b = [Shot(0, 0.0, 1.0, 1.0, ()), Shot(0, 1.0, 2.0, 1.0, ())]
        mine.rate(a.path, Shot(0, 5.0, 6.0, 1.0, ()), 4)  # a rating saved earlier
        page.add_shots(a, old_a)
        page.add_shots(b, shots_b)

        def waiting() -> list[tuple[str, float]]:
            items = [page._current, *page._queue]
            return sorted((i.path.name, s.start) for i, s in (x for x in items if x is not None))

        assert waiting() == [("a.mp4", 0.0), ("a.mp4", 1.0), ("b.mp4", 0.0), ("b.mp4", 1.0)]
        page.drop_clip(a.path)
        assert waiting() == [("b.mp4", 0.0), ("b.mp4", 1.0)]  # also the shot on screen
        assert page._current is not None and page._current[0].path == b.path
        assert mine.count == 1  # the saved rating stays

        # The next feed queues the clip's new shots, even where they start as the old ones did.
        page.add_shots(a, [Shot(0, 0.0, 1.5, 1.0, ()), Shot(0, 3.0, 4.0, 1.0, ())])
        assert waiting() == [("a.mp4", 0.0), ("a.mp4", 3.0), ("b.mp4", 0.0), ("b.mp4", 1.0)]
    finally:
        page.stop()
        page.close()
        app.processEvents()
