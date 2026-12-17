import cv2

from kyberia.core.types import Frame, Point, Prediction
from kyberia.pipelines.base import Pipeline, Source
from kyberia.preprocessing.filters import Deduplicate
from kyberia.preprocessing.io import ExportPredictionsCsv, SaveFrames
from kyberia.preprocessing.sources import VideoSource
from kyberia.preprocessing.transforms import Resize


class ListSource(Source):
    def __init__(self, frames):
        self.frames = frames

    def __iter__(self):
        yield from self.frames


def test_pipeline_chains_steps(frames, tmp_path):
    duplicated = frames[:3] + [Frame(image=frames[2].image.copy(), index=99, source="x.mp4")]
    pipe = Pipeline(
        ListSource(duplicated),
        [Deduplicate(), Resize(64, 32), SaveFrames(str(tmp_path))],
    )
    out = list(pipe)
    assert len(out) == 3  # le doublon a été supprimé
    assert all(f.image.shape == (32, 64, 3) for f in out)
    assert len(list(tmp_path.glob("*.jpg"))) == 3


def test_video_source_stride(frames, tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    for f in frames:
        writer.write(f.image)
    writer.release()
    got = list(VideoSource(str(path), stride=2))
    assert [f.index for f in got] == [0, 2, 4]


def test_export_csv(frames, tmp_path):
    frames[0].predictions["ball"] = Prediction(points=[Point(10, 20, 0.9, "ball")])
    out = tmp_path / "preds.csv"
    assert Pipeline(ListSource(frames), [ExportPredictionsCsv(str(out))]).run() == len(frames)
    lines = out.read_text().splitlines()
    assert len(lines) == 2 and "ball" in lines[1]


def test_draw_colors_by_class(frames):
    from kyberia.core.types import Detection
    from kyberia.inference.visualize import DrawPredictions

    def drawn(color_by):
        f = Frame(image=frames[0].image.copy() * 0, index=0, timestamp=3725.0)
        f.predictions["g"] = Prediction(
            detections=[
                Detection((10, 40, 50, 100), 0.9, 0, "serve"),
                Detection((90, 40, 130, 100), 0.8, 1, "block"),
            ]
        )
        img = DrawPredictions(color_by=color_by, frame_info=True).process(f).image
        return tuple(img[70, 10]), tuple(img[70, 90])

    by_class, by_model = drawn("class"), drawn("model")
    assert by_class[0] != by_class[1] and by_model[0] == by_model[1]


def test_write_video_with_ffmpeg(frames, tmp_path):
    import shutil

    import pytest

    from kyberia.preprocessing.io import WriteVideo

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg absent")
    out = tmp_path / "v.mp4"
    step = WriteVideo(str(out), fps=10, ffmpeg_args=["-c:v", "mpeg4"])
    assert len(list(step(iter(frames)))) == len(frames)
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(frames)
