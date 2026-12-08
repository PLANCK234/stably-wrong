"""Demo video (course submission): the website's hero comparison as a 1280x720 H.264 clip. Scene 120 of the main validation,
official Real-ESRGAN, mild degradation: ground truth, the per-frame generator and the bilinear recursive filter (a = 0.4), each with
its x-t slice (centre row of every frame, time downwards, cursor at the current frame) and the two numbers measured on the crop
(website/public/media/media.json, key "hero"). Three loops of 50 frames at 8 fps.
usage: make_demo_video.py MEDIA_DIR OUT_MP4 FFMPEG"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

media, out, ffmpeg = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
hero = json.loads((media / 'media.json').read_text())['hero']
R, T, S = hero['size'], hero['frames'], 3          # crop size, frames, upscale
LAYERS = [('gt', 'Ground truth', 'the real scene'), ('generator', 'Per-frame generator', 'sharp, but it flickers'),
          ('filtered', '+ recursive filter', 'stable, and still wrong')]
COL = {'gt': (20, 24, 32), 'generator': (196, 85, 85), 'filtered': (42, 111, 214)}
F = lambda size, bold=False: ImageFont.truetype('C:/Windows/Fonts/timesbd.ttf' if bold else 'C:/Windows/Fonts/times.ttf', size)  # noqa: E731
frames = {k: [np.array(Image.open(media / 'hero' / k / f'{i:02d}.webp').convert('RGB')) for i in range(T)] for k, _, _ in LAYERS}
slices = {k: np.stack([f[R // 2] for f in v], 0) for k, v in frames.items()}   # T x R x 3

W, H, PW = 1280, 720, R * S
x0s = [(W - 3 * PW - 2 * 40) // 2 + i * (PW + 40) for i in range(3)]
with tempfile.TemporaryDirectory() as tmp:
    n = 0
    for loop in range(3):
        for t in range(T):
            im = Image.new('RGB', (W, H), (250, 250, 247)); d = ImageDraw.Draw(im)
            d.text((W // 2, 34), 'A video can be stably wrong', font=F(34, True), fill=(20, 24, 32), anchor='mm')
            d.text((W // 2, 68), f'Scene {hero["clip"]}, official Real-ESRGAN, mild degradation  ·  frame {t + 1:02d} / {T}',
                   font=F(19), fill=(98, 107, 121), anchor='mm')
            for (k, name, note), x0 in zip(LAYERS, x0s):
                d.rectangle([x0, 92, x0 + PW, 95], fill=COL[k])
                d.text((x0 + PW // 2, 112), name, font=F(22, True), fill=(20, 24, 32), anchor='mm')
                d.text((x0 + PW // 2, 136), note, font=F(17), fill=(98, 107, 121), anchor='mm')
                im.paste(Image.fromarray(frames[k][t]).resize((PW, PW), Image.NEAREST), (x0, 150))
                sl = Image.fromarray(slices[k]).resize((PW, T * 2), Image.NEAREST)
                im.paste(sl, (x0, 150 + PW + 8))
                y = 150 + PW + 8 + 2 * t
                d.line([x0, y, x0 + PW, y], fill=(255, 255, 255), width=2)
                st = hero['stats'][k]
                corr = '1' if k == 'gt' else f'{st["corr_hf"]:.2f}'
                d.text((x0, 150 + PW + 8 + 2 * T + 10), f'frame difference {st["warp_error"]:.1f}', font=F(18), fill=(20, 24, 32))
                d.text((x0 + PW, 150 + PW + 8 + 2 * T + 10), f'agreement with truth {corr}', font=F(18), fill=(20, 24, 32), anchor='ra')
            d.text((W // 2, H - 22), 'github.com/PLANCK234/stably-wrong  ·  arXiv:2612.08166  ·  planck234.github.io/stably-wrong',
                   font=F(17), fill=(98, 107, 121), anchor='mm')
            im.save(Path(tmp) / f'{n:04d}.png'); n += 1
    subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-framerate', '8', '-i', str(Path(tmp) / '%04d.png'), '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', '-crf', '18', '-r', '24', str(out)], check=True)
print('wrote', out, n, 'frames')
