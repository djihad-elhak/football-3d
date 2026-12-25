"""All settings. A YAML file can override any of them, see `configs/`."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

RELEASE = 'https://github.com/mguti97/SoccerNet-v3D/releases/download/v1.0.0/'
RTMPOSE_X = (
    'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/'
    'rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip'
)


@dataclass
class Config:
    """Upper-case names, because the stages read them as constants."""

    # data
    DATA_URL: str = 'https://www.dropbox.com/s/3zhms9iv4gy3k81/Sequences.zip?dl=1'  # '' = use your own clips
    VIDEO_DIR: str = 'data/issia'
    CALIB_URL: str = RELEASE
    FLIP: list = field(default_factory=lambda: [2, 6])  # cameras that are published mirrored
    OUT_DIR: str = 'outputs'
    START: int = 1000  # first frame
    N_FRAMES: int = 250  # frames per camera, 250 = 10 s
    CHUNK: int = 100  # frames per saved chunk of detections
    # names in the videos and the report
    TEAM_NAMES: tuple = ('Team A', 'Team B')
    PLAYER_NAMES: dict = field(default_factory=dict)  # track number -> name
    # detection
    DET_MODEL: str = 'yolo26x.pt'
    DET_SIZE: int = 1920
    PLAYER_CONF: float = 0.15
    BALL_CONF: float = 0.08
    BALL_PX: tuple = (6, 18)
    ONLY_PITCH: bool = True
    # pose
    POSE: str = 'rtmpose'  # 'rtmpose' (with feet) or 'yolo' (without feet)
    RTM_MODEL: str = RTMPOSE_X
    RTM_SIZE: tuple = (288, 384)

    @classmethod
    def load(cls, path: str | Path | None = None, **override) -> 'Config':
        """Defaults, then the YAML file, then keyword arguments."""
        values = {}
        if path is not None:
            import yaml

            values = yaml.safe_load(Path(path).read_text()) or {}
        values.update({k: v for k, v in override.items() if v is not None})
        types = {f.name: f for f in fields(cls)}
        unknown = set(values) - set(types)
        if unknown:
            raise ValueError(f'unknown settings: {sorted(unknown)}')
        for k in ('TEAM_NAMES', 'BALL_PX', 'RTM_SIZE'):  # YAML has lists only
            if k in values:
                values[k] = tuple(values[k])
        return cls(**values)

    def namespace(self) -> dict:
        return asdict(self)
