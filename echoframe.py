"""One CP-OFDM burst, two receivers. Run this module to build an offline report."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

C = 299_792_458.0


@dataclass(frozen=True)
class Grid:
    n: int = 128                  # subcarriers
    m: int = 128                  # symbols per coherent burst
    cp: int = 32                  # prefix length, samples
    spacing: float = 120e3        # Hz
    carrier: float = 28e9        # Hz

    def __post_init__(self):
        if any(type(x) is not int for x in (self.n, self.m, self.cp)):
            raise ValueError("Dimensions must be integers")
        if not (self.n >= 8 and self.m >= 8 and self.m % 2 == 0 and 1 <= self.cp < self.n):
            raise ValueError("Invalid OFDM grid")
        if not all(np.isfinite(x) and x > 0 for x in (self.spacing, self.carrier)):
            raise ValueError("Frequencies must be positive and finite")

    @property
    def fs(self):
        return self.n * self.spacing

    @property
    def dr(self):
        return C / (2 * self.fs)

    @property
    def dv(self):
        burst_time = self.m * (self.n + self.cp) / self.fs
        return C / (2 * self.carrier * burst_time)


@dataclass(frozen=True)
class Echo:
    delay: int                    # two-way delay, integer samples
    speed: float                  # m/s, positive approaching
    gain: float = 1.0             # voltage ratio


def transmit(bits, g):
    """Map bits to QPSK and generate the complex baseband burst."""
    bits = np.asarray(bits)
    if bits.shape != (2 * g.n * g.m,) or not np.isin(bits, [0, 1]).all():
        raise ValueError("Expected two bits per resource element")
    iq = (1.0 - 2.0 * bits).reshape(g.m, g.n, 2)
    symbols = (iq[:, :, 0] + 1j * iq[:, :, 1]) / np.sqrt(2)
    x = np.fft.ifft(symbols, axis=1, norm="ortho")
    return symbols, np.concatenate((x[:, -g.cp:], x), axis=1)


def demodulate(wave, g):
    return np.fft.fft(wave[:, g.cp:], axis=1, norm="ortho")


def decide(symbols):
    return np.stack((symbols.real < 0, symbols.imag < 0), axis=-1).astype(np.uint8).ravel()


def reflect(wave, echoes, g):
    """Apply delays to the continuous burst, then rotate every sample by Doppler."""
    stream = wave.ravel()
    t = np.arange(len(stream)) / g.fs
    rx = np.zeros_like(stream)
    for e in echoes:
        if type(e.delay) is not int or not 0 <= e.delay < g.cp:
            raise ValueError("Echo outside the displayed delay interval")
        if not abs(e.speed) < g.m / 2 * g.dv or not np.isfinite(e.gain) or e.gain <= 0:
            raise ValueError("Invalid gain or aliased Doppler")
        fd = 2 * g.carrier * e.speed / C
        shifted = np.roll(stream, e.delay)
        shifted[:e.delay] = 0
        rx += e.gain * shifted * np.exp(2j * np.pi * fd * t)
    return rx.reshape(wave.shape)


def range_doppler(rx, symbols, g):
    """Amplitude ratio with axes [delay, shifted Doppler]."""
    channel = demodulate(rx, g) / symbols
    impulse = np.fft.ifft(channel, axis=1)[:, :g.cp]
    taper = np.hanning(g.m)
    spectrum = np.fft.fft(impulse * taper[:, None], axis=0) / taper.sum()
    return np.abs(np.fft.fftshift(spectrum, axes=0)).T


def peaks(amplitude, count, g):
    """Pick a known number of separated peaks, suppressing circular Doppler neighbours."""
    if not 0 <= count <= amplitude.size:
        raise ValueError("Invalid peak count")
    work = amplitude.copy()
    found = []
    for _ in range(count):
        r, d = np.unravel_index(work.argmax(), work.shape)
        if work[r, d] <= 0:
            break
        found.append([int(r), int(d - g.m // 2)])
        work[max(0, r-1):r+2, (d + np.arange(-2, 3)) % g.m] = 0
    return found


def experiment(message, echoes, snrs, seed=12, g=Grid()):
    """Hold the bits, targets and noise realizations fixed across an SNR sweep."""
    payload = message.encode("utf-8")
    if not 0 < len(payload) <= g.n * g.m // 4:
        raise ValueError("Message must fit into one nonempty frame")
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, 2 * g.n * g.m, dtype=np.uint8)
    bits[:8*len(payload)] = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    symbols, burst = transmit(bits, g)
    reflected = reflect(burst, echoes, g)

    def noise():
        return (rng.standard_normal(burst.shape) + 1j * rng.standard_normal(burst.shape)) / np.sqrt(2)

    direct_noise, echo_noise = noise(), noise()
    frames = []
    for snr in snrs:
        if not -80 <= snr <= 100:
            raise ValueError("SNR outside [-80, 100] dB")
        sigma = 10.0 ** (-snr / 20.0)
        received = demodulate(burst + sigma * direct_noise, g)
        decoded = decide(received)
        recovered = np.packbits(decoded).tobytes()[:len(payload)]
        rd = range_doppler(reflected + sigma * echo_noise, symbols, g)
        db = 20 * np.log10(np.maximum(rd, 1e-9))
        iq = received.ravel()[:384]
        frames.append(dict(
            snr=float(snr), errors=int(np.count_nonzero(bits != decoded)),
            message=recovered.decode("utf-8", errors="replace"),
            peaks=peaks(rd, len(echoes), g),
            db=np.round(np.clip(db, -60, 6)).astype(int).tolist(),
            iq=np.round(np.column_stack((iq.real, iq.imag)), 3).tolist(),
        ))
    return dict(message=message, bits=len(bits), dr=g.dr, dv=g.dv, n=g.n, m=g.m, cp=g.cp,
                targets=[[e.delay * g.dr, e.speed] for e in echoes], frames=frames)


def render(data):
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    safe = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return template.replace("/*FRAME_DATA*/null", safe.replace("<", r"\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--message", default="Сигнал принят · OFDM 28 GHz")
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--target", action="append", nargs=3, type=float,
                        metavar=("DELAY_SAMPLES", "SPEED_M_S", "GAIN"))
    parser.add_argument("--out", type=Path, default=Path("index.html"))
    args = parser.parse_args()
    targets = args.target or [(8, 16, 1), (22, -24, 0.55)]
    if any(not d.is_integer() for d, _, _ in args.target or []):
        parser.error("Delays must be integer sample counts")
    try:
        echoes = [Echo(int(d), v, a) for d, v, a in targets]
        data = experiment(args.message, echoes, [-18, -12, -6, 0, 6, 12, 18], args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    if args.out.resolve() in (Path(__file__).resolve(), Path(__file__).with_name("report.html").resolve()):
        parser.error("Choose an output path separate from the source and template")
    args.out.write_text(render(data), encoding="utf-8", newline="\n")
    for row in data["frames"]:
        print(f"{row['snr']:4.0f} dB | BER {row['errors']/data['bits']:.6f} | "
              f"(range, Doppler) bins {row['peaks']}")


if __name__ == "__main__":
    main()
