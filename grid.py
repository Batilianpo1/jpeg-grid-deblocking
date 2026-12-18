"""Coordinate conventions are (row, col); a phase is the crop origin modulo 8."""
import numpy as np
import cv2

def spectral(image):
    """A global AC-count heuristic inspired by ZERO, without its statistical test.

    Visit an 8x8 lattice of probes. Every possible first block boundary
    r has the same number of probes and the same relative spacing.
    """
    from scipy.fft import dctn
    assert min(image.shape) >= 72
    view = np.lib.stride_tricks.sliding_window_view(image, (8,8))
    def sample(n):
        base = 8 * np.linspace(0, (n-15)//8, 8, dtype=int)
        return np.arange(8)[:,None] + base[None,:]
    rows, cols = map(sample, image.shape)
    blocks = view[rows[:,None,:,None], cols[None,:,None,:]]
    coeff = dctn(blocks.astype(np.float32), axes=(-2,-1), norm='ortho')
    ac = coeff.reshape(8,8,64,64)[...,1:]
    scores = np.sum(np.abs(ac)<0.5, axis=(-2,-1))
    r,c = np.unravel_index(scores.argmax(), scores.shape)
    return int(-r%8), int(-c%8)

def compress(image, quality):
    """One grayscale OpenCV JPEG round trip. Input and output are uint8."""
    assert image.ndim == 2 and image.dtype == np.uint8
    ok, buf = cv2.imencode('.jpg', image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG compression failed")
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

def estimate(image, mode='clip'):
    """Estimate the pre-crop origin in the JPEG grid using decoded pixels alone."""
    def axis(x):
        # i runs over the second pixel in each difference. A block edge
        # between local i-1 and i occurs when i+origin == 0 (mod 8).
        d = np.abs(np.diff(x.astype(np.float32), axis=0))
        if mode == 'clip':
            d = np.minimum(d, 8.)
        elif mode != 'raw':
            raise ValueError(mode)
        g = d.mean(axis=1)
        scores = [g[(i-1) % 8::8].mean() for i in range(8)]
        return int((-np.argmax(scores)) % 8)
    return axis(image), axis(image.T)

def split_pad(p):
    """Pad budget 16 per axis. Match residue using centered offsets -4..3."""
    return 8 + (p + 4) % 8 - 4

def place(image, phase):
    """Return the padded array and the slice restoring the original support."""
    if phase is None:
        return image, (slice(None), slice(None))
    y, x = map(split_pad, phase)
    a = cv2.copyMakeBorder(image, y, 16-y, x, 16-x, cv2.BORDER_REFLECT_101)
    return a, (slice(y, y + image.shape[0]), slice(x, x + image.shape[1]))

def crop_at(image, phase, size, center=(.5,.5)):
    """Choose the nearest legal origin with this phase, ties toward larger indices."""
    start = []
    for n, p, t in zip(image.shape, phase, center):
        s = int(np.floor(((n-size)*t - p)/8 + .5))*8 + p
        assert 0 <= s <= n-size
        start.append(s)
    a,b = start
    return image[a:a+size,b:b+size], (a,b)

def psnr(x, y, trim=0):
    if trim:
        x, y = [a[trim:-trim, trim:-trim] for a in (x,y)]
    mse = np.mean(np.square(x.astype(np.float64)-y))
    return 10*np.log10(255**2 / mse) if mse else float('inf')

def ssim(x, y):
    """Mean valid SSIM. 11x11 Gaussian, sigma=1.5, population moments, L=255."""
    a,b = x.astype(np.float64), y.astype(np.float64)
    def mean(v):
        return cv2.GaussianBlur(v,(11,11),1.5)[5:-5,5:-5]
    ma, mb = mean(a), mean(b)
    c1, c2 = 2.55**2, 7.65**2
    cov = mean(a*b)-ma*mb
    var = mean(a*a + b*b)-ma*ma-mb*mb
    return float(np.mean((2*ma*mb+c1)*(2*cov+c2)/((ma*ma+mb*mb+c1)*(var+c2))))
