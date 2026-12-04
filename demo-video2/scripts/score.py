"""Render the original 24-bar instrumental cue at 128 BPM."""
from pathlib import Path
import wave
import numpy as np

RATE = 48000
BEAT = 60 / 128
rng = np.random.default_rng(128)
mix = np.zeros((45 * RATE, 2))
tau = 2 * np.pi


def timebase(duration):
    return np.arange(round(RATE * duration)) / RATE


def put(beat, signal, pan=0):
    start = round(beat * BEAT * RATE)
    length = min(len(signal), len(mix) - start)
    if length > 0:
        gains = np.sqrt([(1-pan)/2, (1+pan)/2])
        mix[start:start+length] += signal[:length, None] * gains


def note(beat, midi, length, level, pan, bass=False):
    t = timebase(length * BEAT)
    phase = tau * 440 * 2 ** ((midi-69)/12) * t
    env = (1-np.exp(-t/.005)) * np.exp(-t/(.23 if bass else .155))
    release = np.minimum(1, (len(t)/RATE-t)/.038)
    osc = np.sin(phase) + .31*np.sin(2*phase) + .14*np.sin(3*phase)
    if not bass:
        osc += .28*np.sin(1.002*phase) + .17*np.sin(4*phase)*np.exp(-t/.08)
    sound = level * env * release * osc
    put(beat, sound, pan)
    if not bass:
        put(beat+.375, sound*.16, -pan)


def drums(beat, clap=False, hat=False, soft=False):
    t = timebase(.14 if hat else .25)
    noise = rng.normal(0, 1, len(t))
    high = np.diff(noise, prepend=0)
    if hat:
        put(beat, .034*high*np.exp(-t/(.040 if soft else .024)), .3 if soft else -.24)
    elif clap:
        tail = np.exp(-t/.040) + (t>.018)*np.exp(-np.maximum(t-.018,0)/.032)
        put(beat, .069*high*tail + .13*np.sin(tau*182*t)*np.exp(-t/.044), -.04)
    else:
        phase = tau * (49*t + 100*.032*(1-np.exp(-t/.032)))
        put(beat, .77*np.sin(phase)*np.exp(-t/.066) + .038*high*np.exp(-t/.006))


chords = [(50,[62,66,69,76]), (45,[61,64,69,71]),
          (47,[62,66,71,73]), (43,[59,62,66,69])]
for bar in range(24):
    start = bar*4
    root, tones = chords[bar%4] if bar < 23 else chords[0]
    for count in range(4):
        if bar == 23 and count > 1:
            continue
        drums(start+count)
        if count % 2:
            drums(start+count, clap=True)
        drums(start+count+.5, hat=True, soft=True)
        if bar % 8 >= 2:
            drums(start+count+.25, hat=True)
    for tick, shift in [(0,0),(.75,0),(1.5,7),(2,0),(2.75,12),(3.5,7)]:
        if bar < 23 or tick < 2:
            note(start+tick,root-12+shift,.58,.48,-.02,True)
    for i, k in enumerate([0,2,1,3,2,0,3,1]):
        if bar == 23 and i >= 4:
            continue
        if bar % 8 in (0,1) and i in (2,6):
            continue
        note(start+i*.5,tones[k],.68,.19 if i%2==0 else .14,(-1)**i*.32)
    if bar%4 in (1,3) and bar<23:
        for offset,k in [(1.5,2),(2.25,1),(3,0)]:
            note(start+offset,tones[k]+12,.65,.092,.13)
    if bar==23:
        for k,m in enumerate(tones):
            note(start+2+k*.038,m,1.8,.22,(k-1.5)*.22)

mix = np.tanh(mix*1.42)
mix *= .87 / np.max(np.abs(mix))
mix[-24000:] *= np.linspace(1,0,24000)[:,None]
target = Path(__file__).resolve().parents[1] / "assets/score.wav"
with wave.open(str(target),'wb') as out:
    out.setparams((2,2,RATE,0,'NONE','not compressed'))
    out.writeframes((mix*32767).astype('<i2').tobytes())
print(f"{target.name}: 128 BPM, 24 bars, 45 seconds, stereo PCM")

