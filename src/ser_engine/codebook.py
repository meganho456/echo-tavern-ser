"""Load/validate codebook_v2.json and map emotion+intensity -> soundscape."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

TONES = ("calm", "joy", "tense", "sad", "angry", "surprise",
         "fear", "disgust", "awe", "humor")
PARAM_KEYS = ("tempo_bpm", "density", "brightness", "reverb", "gain_db")


@dataclass(frozen=True)
class SoundscapeParams:
    tempo_bpm: float
    density: float      # 0..1 how many layers / note density
    brightness: float   # 0..1 filter cutoff / timbre brightness
    reverb: float       # 0..1 wet mix
    gain_db: float
    layers: tuple = ()
    game_effect: str = ""


class Codebook:
    def __init__(self, data: dict):
        self.data = data
        self._validate()

    @classmethod
    def load(cls, path: str | Path) -> "Codebook":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    @classmethod
    def default(cls) -> "Codebook":
        """Find codebook_v2.json relative to the repo root."""
        here = Path(__file__).resolve()
        for parent in here.parents:
            candidate = parent / "codebook_v2.json"
            if candidate.exists():
                return cls.load(candidate)
        raise FileNotFoundError("codebook_v2.json not found above " + str(here))

    def _validate(self) -> None:
        tones = self.data.get("tones", {})
        missing = [t for t in TONES if t not in tones]
        if missing:
            raise ValueError(f"codebook missing tones: {missing}")
        ranges = self.data.get("parameter_ranges", {})
        for tone, spec in tones.items():
            for key in PARAM_KEYS:
                if key not in spec.get("base", {}):
                    raise ValueError(f"{tone}.base missing {key}")
                lo, hi = ranges.get(key, (-1e9, 1e9))
                if not (lo <= spec["base"][key] <= hi):
                    raise ValueError(f"{tone}.base.{key}={spec['base'][key]} outside [{lo},{hi}]")
            for dim in ("valence", "arousal"):
                if not (-1.0 <= spec[dim] <= 1.0):
                    raise ValueError(f"{tone}.{dim} must be in [-1,1]")
        for level in ("1", "2", "3"):
            if level not in self.data.get("intensity_modifiers", {}):
                raise ValueError(f"intensity_modifiers missing level {level}")

    def soundscape(self, tone: str, intensity: int) -> SoundscapeParams:
        if tone not in TONES:
            raise ValueError(f"unknown tone {tone!r}; expected one of {TONES}")
        if intensity not in (1, 2, 3):
            raise ValueError("intensity must be 1, 2 or 3")
        spec = self.data["tones"][tone]
        mods = self.data["intensity_modifiers"][str(intensity)]
        ranges = self.data["parameter_ranges"]
        values = {}
        for key in PARAM_KEYS:
            lo, hi = ranges[key]
            values[key] = float(min(hi, max(lo, spec["base"][key] + mods[key])))
        return SoundscapeParams(
            **values,
            layers=tuple(spec.get("soundscape_layers", ())),
            game_effect=spec.get("game_effect", ""),
        )

    def valence_arousal(self, tone: str) -> tuple[float, float]:
        spec = self.data["tones"][tone]
        return float(spec["valence"]), float(spec["arousal"])
