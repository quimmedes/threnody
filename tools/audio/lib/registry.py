"""Sound definition registry. Generator modules register sounds with the @sound decorator.

A generator is fn(v, r) -> ndarray | dict(audio=ndarray, **extra_manifest_fields), where v is the
variant index (0-based) and r a numpy Generator seeded from (name, v) — deterministic and independent
of build order.
"""
from dataclasses import dataclass, field

REG = {}


@dataclass
class Def:
    name: str                 # base / group name
    fn: object
    variants: int = 1
    cat: str = 'sfx'          # output sub-folder
    bus: str = 'sfx'          # default runtime bus: sfx|ambience|music|voice|ui
    loop: bool = False        # generator returns an exactly periodic loop body
    stereo: bool = False
    norm: tuple = ('peak', -1.0)  # ('peak', dB) | ('lufs', momentary-max LUFS) | ('lufsi', integrated LUFS) | ('none',)
    ceiling: float = -1.0     # peak ceiling dBFS after loudness normalization (soft-limited)
    volume: float = 1.0       # default runtime volume (linear)
    ref: float = 2.0          # PannerNode refDistance (m)
    rolloff: float = 1.0      # PannerNode rolloffFactor
    maxd: float = 80.0        # max audible distance (m); engine culls beyond
    positional: bool = True   # default: 3D positioned when a position/object is given
    preload: bool = True      # decode at init (False: decode on demand)
    groups: list = field(default_factory=list)  # extra group memberships (e.g. 'suit_foley')
    priority: int = 1         # voice stealing priority (higher = more important)
    max_voices: int = 0       # per-group simultaneous voice cap (0 = engine default)
    pitch_var: float = 0.0    # default random pitch variation (semitones, +/-)
    vol_var: float = 0.0      # default random volume variation (dB, +/-)
    fade_in: float = 0.0005   # one-shot safety fades (s)
    fade_out: float = 0.01
    loop_pad: float = 0.1     # periodic padding (s) on both sides of loop bodies (codec-delay robust)
    desc: str = ''
    extra: dict = field(default_factory=dict)

    def variant_name(self, v):
        return f'{self.name}_{v + 1:02d}' if self.variants > 1 else self.name


def sound(name, **kw):
    def deco(fn):
        if name in REG:
            raise ValueError(f'duplicate sound {name}')
        REG[name] = Def(name=name, fn=fn, **kw)
        return fn
    return deco
