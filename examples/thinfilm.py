"""Si 웨이퍼 위 투명 막의 박막 간섭색 (시뮬레이션용).

수직 입사, 공기 / 막 / Si 3층 Fresnel 반사율 R(λ)를 계산하고, 백색광 조명 아래 카메라가 보는
sRGB 색으로 바꾼다. 막 두께가 바뀌면 색이 바뀐다(산화막 색표와 같은 현상).

- 막: SiO2 (Malitson 1965 Sellmeier), Si3N4 (Luke 2015 Sellmeier)
- 기판 Si: 복소 굴절률 표(Aspnes & Studna 1983 / Green 2008 근사값) 보간
- 색: CIE 1931 2° 등색함수 해석 근사(Wyman, Sloan, Shirley 2013), 조명 6500 K 흑체,
  카메라 화이트밸런스 = 완전 반사체(R=1)가 흰색
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

WL = np.arange(390.0, 781.0, 5.0)   # nm

_SI = np.array([  # λ nm, n, k
    [390, 6.00, 0.60], [400, 5.57, 0.39], [450, 4.67, 0.14], [500, 4.29, 0.07],
    [550, 4.08, 0.04], [600, 3.94, 0.02], [650, 3.84, 0.016], [700, 3.77, 0.010],
    [750, 3.72, 0.008], [800, 3.68, 0.006]])


def n_si(wl):
    return np.interp(wl, _SI[:, 0], _SI[:, 1]) - 1j * np.interp(wl, _SI[:, 0], _SI[:, 2])


def n_sio2(wl):
    x = (wl / 1000.0) ** 2
    return np.sqrt(1 + 0.6961663 * x / (x - 0.0684043 ** 2) + 0.4079426 * x / (x - 0.1162414 ** 2)
                   + 0.8974794 * x / (x - 9.896161 ** 2))


def n_si3n4(wl):
    x = (wl / 1000.0) ** 2
    return np.sqrt(1 + 3.0249 * x / (x - 0.1353406 ** 2) + 40314 * x / (x - 1239.842 ** 2))


FILMS = {"SiO2": n_sio2, "Si3N4": n_si3n4}


def reflectance(thickness_nm, film="SiO2", wl=WL):
    """R(λ). thickness_nm: 스칼라 또는 배열 (…,) → 반환 (…, len(wl))."""
    d = np.asarray(thickness_nm, float)[..., None]
    n1 = FILMS[film](wl)
    n2 = n_si(wl)
    r01 = (1 - n1) / (1 + n1)
    r12 = (n1 - n2) / (n1 + n2)
    ph = np.exp(-2j * (2 * np.pi * n1 * d / wl))
    r = (r01 + r12 * ph) / (1 + r01 * r12 * ph)
    return np.abs(r) ** 2


def _g(x, mu, s1, s2):
    return np.exp(-0.5 * ((x - mu) / np.where(x < mu, s1, s2)) ** 2)


def cmf(wl=WL):
    x = 1.056 * _g(wl, 599.8, 37.9, 31.0) + 0.362 * _g(wl, 442.0, 16.0, 26.7) - 0.065 * _g(wl, 501.1, 20.4, 26.2)
    y = 0.821 * _g(wl, 568.8, 46.9, 40.5) + 0.286 * _g(wl, 530.9, 16.3, 31.1)
    z = 1.217 * _g(wl, 437.0, 11.8, 36.0) + 0.681 * _g(wl, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], axis=1)


def _illum(wl=WL, T=6500.0):
    lam = wl * 1e-9
    return 1 / (lam ** 5 * (np.exp(1.4388e-2 / (lam * T)) - 1))


_XYZ2RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])


@lru_cache(maxsize=4)
def _weights():
    w = cmf() * _illum()[:, None]                 # (λ, 3) XYZ
    w_rgb = w @ _XYZ2RGB.T                         # (λ, 3) 선형 RGB
    white = w_rgb.sum(axis=0)
    return w_rgb / white                           # 화이트밸런스: R=1 → (1,1,1)


def linear_rgb(thickness_nm, film="SiO2"):
    """선형 RGB (완전 반사체 = 1). 음수는 0으로."""
    return np.clip(reflectance(thickness_nm, film) @ _weights(), 0, None)


def encode_srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055) * 255


def decode_srgb(v):
    v = np.asarray(v, float) / 255
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def film_rgb(thickness_nm, film="SiO2", gain=1.0):
    """카메라 8비트 sRGB 값(실수). gain: 조명·노출 배율(맨 Si 밝기를 정함)."""
    return encode_srgb(gain * linear_rgb(thickness_nm, film))


if __name__ == "__main__":
    import colorsys
    for film in FILMS:
        print(film)
        for t in [2, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 350, 400, 500, 600, 800, 1000]:
            rgb = film_rgb(t, film)
            h, s, v = colorsys.rgb_to_hsv(*(rgb / 255))
            print(f"  {t:5d} nm  RGB {rgb.round().astype(int)}  hue {h*360:5.0f}°  sat {s:.2f}  R̄ {reflectance(t, film).mean():.2f}")
