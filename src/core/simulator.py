import math
import random
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class HarmonicComponent:
    magnitude: float
    phase: float

@dataclass
class PulseComponent:
    mu: float
    sigmaPhi: float
    amplitude: float

@dataclass
class GaitModelParams:
    frequency: float
    amplitude: List[float]
    harmonics: List[float]
    phaseShift: List[float]
    gravity: List[float]
    noiseSigma: float
    rotationAmplitude: List[float] = field(default_factory=lambda: [0.1, 0.05, 0.05])
    dcAccel: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    dcGyro: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    noiseSigmaAccel: float = 0.0
    noiseSigmaGyro: float = 0.0
    noiseSigmaGravity: float = 0.0
    humanize: bool = True
    humanizeIntensity: float = 1.0
    seed: Optional[int] = None
    
    # Fourier Series Coefficients: List[List[HarmonicComponent]]
    fourierAccel: Optional[List[List[HarmonicComponent]]] = None
    fourierGyro: Optional[List[List[HarmonicComponent]]] = None
    fourierGravity: Optional[List[List[HarmonicComponent]]] = None
    
    # Gaussian Pulse Components: List[List[PulseComponent]]
    pulseAccel: Optional[List[List[PulseComponent]]] = None
    pulseGyro: Optional[List[List[PulseComponent]]] = None
    pulseGravity: Optional[List[List[PulseComponent]]] = None
    
    freqMulAccel: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    freqMulGyro: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    freqMulGravity: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])

    @staticmethod
    def from_json(data: dict) -> 'GaitModelParams':
        def parse_harmonics(flat_list_list):
            if not flat_list_list: return None
            result = []
            for flat_list in flat_list_list:
                components = []
                # flat list is [mag1, phase1, mag2, phase2, ...]
                for i in range(0, len(flat_list), 2):
                    if i + 1 < len(flat_list):
                        components.append(HarmonicComponent(float(flat_list[i]), float(flat_list[i+1])))
                result.append(components)
            return result

        def parse_pulses(flat_list_list):
            if not flat_list_list: return None
            result = []
            for flat_list in flat_list_list:
                components = []
                # flat list is [mu1, sigma1, amp1, mu2, sigma2, amp2, ...]
                for i in range(0, len(flat_list), 3):
                    if i + 2 < len(flat_list):
                        components.append(PulseComponent(float(flat_list[i]), float(flat_list[i+1]), float(flat_list[i+2])))
                result.append(components)
            return result

        return GaitModelParams(
            frequency=float(data.get("frequency", 1.8)),
            amplitude=[float(x) for x in data.get("amplitude", [0, 0, 0])],
            harmonics=[float(x) for x in data.get("harmonics", [])],
            phaseShift=[float(x) for x in data.get("phaseShift", [0, 0, 0])],
            gravity=[float(x) for x in data.get("gravity", [0, -9.81, 0])],
            noiseSigma=float(data.get("noiseSigma", 0.1)),
            rotationAmplitude=[float(x) for x in data.get("rotationAmplitude", [0.1, 0.05, 0.05])],
            dcAccel=[float(x) for x in data.get("dcAccel", [0.0, 0.0, 0.0])],
            dcGyro=[float(x) for x in data.get("dcGyro", [0.0, 0.0, 0.0])],
            noiseSigmaAccel=float(data.get("noiseSigmaAccel", 0.0)),
            noiseSigmaGyro=float(data.get("noiseSigmaGyro", 0.0)),
            noiseSigmaGravity=float(data.get("noiseSigmaGravity", 0.0)),
            humanize=bool(data.get("humanize", True)),
            humanizeIntensity=float(data.get("humanizeIntensity", 1.0)),
            seed=(int(data["seed"]) if "seed" in data and data["seed"] is not None else None),
            fourierAccel=parse_harmonics(data.get("fourierAccel")),
            fourierGyro=parse_harmonics(data.get("fourierGyro")),
            fourierGravity=parse_harmonics(data.get("fourierGravity")),
            pulseAccel=parse_pulses(data.get("pulseAccel")),
            pulseGyro=parse_pulses(data.get("pulseGyro")),
            pulseGravity=parse_pulses(data.get("pulseGravity")),
            freqMulAccel=[float(x) for x in data.get("freqMulAccel", [1, 1, 1])],
            freqMulGyro=[float(x) for x in data.get("freqMulGyro", [1, 1, 1])],
            freqMulGravity=[float(x) for x in data.get("freqMulGravity", [1, 1, 1])]
        )

class GaitSimulator:
    def __init__(self, params: GaitModelParams):
        self.params = params
        self.state = "RUNNING"
        
        # Drift state
        self.bias = [0.0] * 6
        self.phase_jitter = 0.0
        self.gain_jitter_linear = [0.0] * 3
        self.gain_jitter_gyro = [0.0] * 3
        self.gain_jitter_gravity = [0.0] * 3
        
        # Humanization state
        self.freq_drift = 0.0
        self.freq_drift_target = 0.0
        self.tremor_phase = 0.0
        
        # For nextGaussian equivalent
        self._rng = random.Random(self.params.seed) if self.params.seed is not None else random.Random()

    def next_gaussian(self):
        return self._rng.gauss(0, 1)

    def wrap_angle(self, x: float) -> float:
        two_pi = 2.0 * math.pi
        v = (x + math.pi) % two_pi
        if v < 0: v += two_pi
        return v - math.pi

    def get_motion_values(self, t_sec: float) -> tuple:
        intensity = float(self.params.humanizeIntensity) if self.params.humanizeIntensity is not None else 1.0
        intensity = 0.0 if intensity < 0.0 else intensity

        def mul_at(arr, idx):
            return arr[idx] if idx < len(arr) else 1.0

        def sigma_for(sensor: str) -> float:
            base = float(self.params.noiseSigma)
            if sensor == "linear":
                s = float(self.params.noiseSigmaAccel) if self.params.noiseSigmaAccel > 0 else base
            elif sensor == "gyro":
                s = float(self.params.noiseSigmaGyro) if self.params.noiseSigmaGyro > 0 else base
            else:
                s = float(self.params.noiseSigmaGravity) if self.params.noiseSigmaGravity > 0 else base
            return max(0.0, s)

        if not self.params.humanize or intensity <= 0.0:
            omega = 2 * math.pi * float(self.params.frequency)
            phase = omega * float(t_sec)
            out_gyro = [0.0] * 3
            out_gravity = [0.0] * 3
            out_linear = [0.0] * 3
            out_accel = [0.0] * 3

            if self.params.fourierGyro and len(self.params.fourierGyro) >= 3:
                for i in range(3):
                    signal = 0.0
                    axis_phase = phase * mul_at(self.params.freqMulGyro, i)
                    for index, comp in enumerate(self.params.fourierGyro[i]):
                        k = index + 1
                        signal += comp.magnitude * math.sin(k * axis_phase + comp.phase)
                    if self.params.pulseGyro and len(self.params.pulseGyro) > i:
                        for p in self.params.pulseGyro[i]:
                            d = self.wrap_angle(axis_phase - p.mu)
                            signal += p.amplitude * math.exp(-0.5 * (d / p.sigmaPhi) ** 2)
                    out_gyro[i] = signal + (self.params.dcGyro[i] if i < len(self.params.dcGyro) else 0.0)

            if self.params.fourierGravity and len(self.params.fourierGravity) >= 3:
                for i in range(3):
                    signal = 0.0
                    axis_phase = phase * mul_at(self.params.freqMulGravity, i)
                    for index, comp in enumerate(self.params.fourierGravity[i]):
                        k = index + 1
                        signal += comp.magnitude * math.sin(k * axis_phase + comp.phase)
                    if self.params.pulseGravity and len(self.params.pulseGravity) > i:
                        for p in self.params.pulseGravity[i]:
                            d = self.wrap_angle(axis_phase - p.mu)
                            signal += p.amplitude * math.exp(-0.5 * (d / p.sigmaPhi) ** 2)
                    out_gravity[i] = self.params.gravity[i] + signal
            else:
                out_gravity = list(self.params.gravity)

            if self.params.fourierAccel and len(self.params.fourierAccel) >= 3:
                for i in range(3):
                    signal = 0.0
                    axis_phase = phase * mul_at(self.params.freqMulAccel, i)
                    for index, comp in enumerate(self.params.fourierAccel[i]):
                        k = index + 1
                        signal += comp.magnitude * math.sin(k * axis_phase + comp.phase)
                    if self.params.pulseAccel and len(self.params.pulseAccel) > i:
                        for p in self.params.pulseAccel[i]:
                            d = self.wrap_angle(axis_phase - p.mu)
                            signal += p.amplitude * math.exp(-0.5 * (d / p.sigmaPhi) ** 2)
                    out_linear[i] = signal + (self.params.dcAccel[i] if i < len(self.params.dcAccel) else 0.0)

            out_accel[0] = out_linear[0] + out_gravity[0]
            out_accel[1] = out_linear[1] + out_gravity[1]
            out_accel[2] = out_linear[2] + out_gravity[2]
            return out_accel, out_gyro, out_gravity, out_linear

        # Update drift (Random Walk)
        if self._rng.randint(0, 49) == 0:
            for i in range(6):
                self.bias[i] += (self._rng.random() - 0.5) * 0.02 * intensity
                # Clamp bias
                self.bias[i] = max(-0.5, min(0.5, self.bias[i]))

        if self.state == "RUNNING":
            # 1. Human-like Frequency Drift
            if self._rng.randint(0, 124) == 0:
                self.freq_drift_target = (self._rng.random() - 0.5) * 0.16 * self.params.frequency * intensity
            
            self.freq_drift += (self.freq_drift_target - self.freq_drift) * 0.02
            
            effective_freq = self.params.frequency + self.freq_drift
            omega = 2 * math.pi * effective_freq
            
            # 2. Physiological Tremor
            self.tremor_phase += (10.0 + (self._rng.random() - 0.5) * 4.0) * 0.02 # approx dt
            tremor_amp = 0.1 * sigma_for("linear") * intensity
            tremor_val = math.sin(self.tremor_phase) * tremor_amp
            
            sigma_linear = sigma_for("linear")
            self.phase_jitter = (self.phase_jitter * 0.9992) + self.next_gaussian() * (0.0020 * sigma_linear * intensity)
            phase = omega * t_sec + self.phase_jitter
            
            out_gyro = [0.0] * 3
            out_gravity = [0.0] * 3
            out_linear = [0.0] * 3
            out_accel = [0.0] * 3

            # --- Gyro ---
            if self.params.fourierGyro and len(self.params.fourierGyro) >= 3:
                sigma_gyro = sigma_for("gyro")
                for i in range(3):
                    self.gain_jitter_gyro[i] = self.gain_jitter_gyro[i] * 0.985 + self.next_gaussian() * 0.015 * intensity
                    signal = 0.0
                    axis_phase = phase * mul_at(self.params.freqMulGyro, i)
                    
                    for index, comp in enumerate(self.params.fourierGyro[i]):
                        k = index + 1
                        signal += comp.magnitude * math.sin(k * axis_phase + comp.phase)
                    
                    if self.params.pulseGyro and len(self.params.pulseGyro) > i:
                        for p in self.params.pulseGyro[i]:
                            d = self.wrap_angle(axis_phase - p.mu)
                            signal += p.amplitude * math.exp(-0.5 * (d / p.sigmaPhi)**2)
                    
                    gain = max(0.7, min(1.3, 1.0 + self.gain_jitter_gyro[i] * (0.03 * sigma_gyro)))
                    wobble = self.next_gaussian() * (0.02 * sigma_gyro * intensity)
                    tremor_gyro = tremor_val * 0.5 * (0.2 if i == 1 else 1.0)
                    dc = self.params.dcGyro[i] if i < len(self.params.dcGyro) else 0.0
                    out_gyro[i] = (signal * gain) + dc + self.bias[i+3] + wobble + tremor_gyro + (self._rng.random() - 0.5) * 0.04 * intensity
            else:
                 # Fallback (simplified)
                 # Not implementing full fallback here as we expect Fourier params
                 pass

            # --- Gravity ---
            if self.params.fourierGravity and len(self.params.fourierGravity) >= 3:
                sigma_gravity = sigma_for("gravity")
                for i in range(3):
                    self.gain_jitter_gravity[i] = self.gain_jitter_gravity[i] * 0.992 + self.next_gaussian() * 0.008 * intensity
                    signal = 0.0
                    axis_phase = phase * mul_at(self.params.freqMulGravity, i)
                    
                    for index, comp in enumerate(self.params.fourierGravity[i]):
                        k = index + 1
                        signal += comp.magnitude * math.sin(k * axis_phase + comp.phase)
                    
                    if self.params.pulseGravity and len(self.params.pulseGravity) > i:
                        for p in self.params.pulseGravity[i]:
                            d = self.wrap_angle(axis_phase - p.mu)
                            signal += p.amplitude * math.exp(-0.5 * (d / p.sigmaPhi)**2)
                            
                    gain = max(0.85, min(1.15, 1.0 + self.gain_jitter_gravity[i] * (0.01 * sigma_gravity)))
                    wobble = self.next_gaussian() * (0.004 * sigma_gravity * intensity)
                    # Add DC component (Average Gravity)
                    out_gravity[i] = self.params.gravity[i] + (signal * gain) + wobble
            else:
                out_gravity = list(self.params.gravity)

            # --- Linear Accel ---
            if self.params.fourierAccel and len(self.params.fourierAccel) >= 3:
                sigma_lin = sigma_for("linear")
                for i in range(3):
                    self.gain_jitter_linear[i] = self.gain_jitter_linear[i] * 0.982 + self.next_gaussian() * 0.018 * intensity
                    signal = 0.0
                    axis_phase = phase * mul_at(self.params.freqMulAccel, i)
                    
                    for index, comp in enumerate(self.params.fourierAccel[i]):
                        k = index + 1
                        signal += comp.magnitude * math.sin(k * axis_phase + comp.phase)
                    
                    if self.params.pulseAccel and len(self.params.pulseAccel) > i:
                        for p in self.params.pulseAccel[i]:
                            d = self.wrap_angle(axis_phase - p.mu)
                            signal += p.amplitude * math.exp(-0.5 * (d / p.sigmaPhi)**2)
                    
                    jerk = (self._rng.random() - 0.5) * sigma_lin * intensity * (1.0 + abs(signal))
                    gain = max(0.7, min(1.3, 1.0 + self.gain_jitter_linear[i] * (0.03 * sigma_lin)))
                    wobble = self.next_gaussian() * (0.03 * sigma_lin * intensity)
                    tremor_linear = tremor_val * (0.5 if i == 1 else 1.0)
                    
                    dc = self.params.dcAccel[i] if i < len(self.params.dcAccel) else 0.0
                    out_linear[i] = (signal * gain) + dc + self.bias[i] + jerk * 0.25 + wobble + tremor_linear

            out_accel[0] = out_linear[0] + out_gravity[0]
            out_accel[1] = out_linear[1] + out_gravity[1]
            out_accel[2] = out_linear[2] + out_gravity[2]
            
            return out_accel, out_gyro, out_gravity, out_linear
            
        else:
            return ([0]*3, [0]*3, [0]*3, [0]*3)

