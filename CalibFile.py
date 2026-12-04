import datetime as dt
import os
from pathlib import Path
import yaml
import sys
import cv2
import numpy as np


class CalibTransformer:
    _SPECIAL_DATES = [
        (dt.date(2026, 10, 2), "quin", "maus-quin.yaml", 6),
        (dt.date(2026, 10, 1), "pixi", "pixi_2026-10-01.yaml", 10),
        (dt.date(2026, 9, 28), "pixi", "pixi_2026-09-28.yaml", 15),
        (dt.date(2026, 9, 25), "pixi", "pixi_2026-09-25.yaml", 15),
        (dt.date(2026, 8, 24), "pixi", "pixi_2026-08-24_old-camera.yaml", 15),
    ]
    _MATRIX_KEYS = ('camera_matrix', 'homography')
    _KEY_ORDER = ('image_size', 'camera_matrix', 'dist_coeffs',
                  'rms_reprojection_error_px', 'homography', 'out_size',
                  'mm_per_px', 'plate_center_px', 'hotplate_diameter_mm', 'offset_mm')

    _loaded_calibs = {}

    @classmethod
    def _pick_calib_file(cls, dateStr):
        day = dt.datetime.strptime(dateStr, "%Y-%m-%d").date()

        for special in cls._SPECIAL_DATES:
            if day < special[0]:
                continue
            elif day >= special[0]:
                return Path(f"bird_eye_{special[1]}", special[2]), special[3]
        return "", 0

    @classmethod
    def _load_calib(cls, path, video=False):
        calibFileName, offset = cls._pick_calib_file(cls._get_date_string(path, video))
        if calibFileName is None:
            sys.exit(f'Failed to load adequate config file')

        if calibFileName in cls._loaded_calibs:
            return cls._loaded_calibs[calibFileName]

        cfg = yaml.safe_load(Path(calibFileName).read_text(encoding='utf-8')) or {}
        params = (cfg.get('image_recognition') or {}).get('ros__parameters', {}) or {}
        calib = {k[len('vision.calib.'):]: v for k, v in params.items()
                 if k.startswith('vision.calib.')}
        for key in cls._MATRIX_KEYS:
            if key in calib:
                flat = calib[key]
                calib[key] = [list(flat[i * 3:(i + 1) * 3]) for i in range(3)]

        calib['offset_mm'] = offset
        cls._loaded_calibs[calibFileName] = calib
        return calib

    @staticmethod
    def _undistort(img, calib):
        if 'camera_matrix' not in calib:
            return img
        k = np.array(calib['camera_matrix'], np.float64)
        d = np.array(calib['dist_coeffs'], np.float64)
        return cv2.undistort(img, k, d)

    @classmethod
    def _get_date_string(cls, path, video=False):
        stem = os.path.splitext(os.path.basename(path))[0]
        i = 0
        if video:
            i+=1
        dateStr = stem.split("_")[i]

        return dateStr

    @classmethod
    def hotplate_data(cls, path, dim, video=False):
        calib = cls._load_calib(path, video)

        out_size = calib['out_size']
        final_h, final_w = dim

        scale_x = out_size / final_w
        scale_y = out_size / final_h

        cx, cy = calib['plate_center_px']
        center = int(cx / scale_x), int(cy / scale_y)

        mm_per_px = calib['mm_per_px'] * scale_x

        diameter_mm = calib['hotplate_diameter_mm']-calib['offset_mm']
        diameter_px = diameter_mm / mm_per_px

        radius_px = diameter_px/2

        return {
            'center': center,
            'radius_px': int(radius_px),
            'diameter_px': diameter_mm,
            'mm_per_px': mm_per_px,
            'scale': scale_x,
        }

    @classmethod
    def calib_transform_img(cls, path):
        calib = cls._load_calib(path)

        if 'homography' not in calib:
            sys.exit(f'{path}: no calibration found - run intrinsics '
                     'and homography first (or "import" an existing calib file)')

        image = cv2.imread(path)
        if image is None:
            sys.exit('cannot read image')

        img = cls._undistort(image, calib)
        h = np.array(calib['homography'], np.float64)
        out_size = int(calib['out_size'])
        warped = cv2.warpPerspective(img, h, (out_size, out_size))
        return warped

    @classmethod
    def calib_transform_vid(cls, path):
        calib = cls._load_calib(path, True)

        if 'homography' not in calib:
            sys.exit(f'{path}: no calibration found - run intrinsics '
                     'and homography first (or "import" an existing calib file)')

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            sys.exit(f'cannot open video: {path}')

        h = np.array(calib['homography'], np.float64)
        out_size = int(calib['out_size'])

        video_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        video_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

        # Calib resolution comes from image_size — NOT from out_size.
        calib_w, calib_h = calib['image_size']
        scale_x = calib_w / video_w
        scale_y = calib_h / video_h

        final_w = int(out_size/2)
        final_h = int(out_size/2)

        if abs(scale_x - scale_y) > 1e-3:
            sys.exit(f'aspect mismatch: calib {calib_w}x{calib_h} '
                     f'vs video {int(video_w)}x{int(video_h)}')

        scale = scale_x
        print(f'upscaling video {int(video_w)}x{int(video_h)} -> '
              f'calib {calib_w}x{calib_h}  (scale={scale:.3f})')

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if abs(scale - 1.0) > 1e-6:
                    frame = cv2.resize(
                        frame, (calib_w, calib_h),
                        interpolation=cv2.INTER_LINEAR
                    )
                img = cv2.warpPerspective(cls._undistort(frame, calib), h, (out_size, out_size))

                if (img.shape[1], img.shape[0]) != (final_w, final_h):
                    interp = (cv2.INTER_AREA if final_w < out_size
                              else cv2.INTER_LINEAR)
                    img = cv2.resize(
                        img, (final_w, final_h), interpolation=interp
                    )

                yield img
        finally:
            cap.release()