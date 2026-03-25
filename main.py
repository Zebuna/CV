#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Literal, Optional, Tuple
import cv2
import numpy as np
import pandas as pd

PersonState = Literal["empty", "occupied"]
EventKind = Literal["table_empty", "table_occupied", "approach"]


@dataclass
class EventRow:
    frame: int
    time_sec: float
    event: EventKind


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="События у столика: пусто / занят / подход (YOLO или движение в ROI).",
        epilog='Пример: py main.py "видео 1.mp4"  |  py main.py "v.mp4" --detector motion',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "video_pos",
        nargs="?",
        default=None,
        metavar="VIDEO",
        help="Входное видео.",
    )
    p.add_argument(
        "--video",
        dest="video_opt",
        type=str,
        default=None,
        help="Путь к видео (альтернатива позиционному аргументу).",
    )
    p.add_argument(
        "--detector",
        choices=["yolo", "motion"],
        default="yolo",
        help="yolo — люди YOLOv8; motion — доля движения в ROI (MOG2).",
    )
    p.add_argument(
        "--output",
        type=str,
        default="",
        help="Выходное видео (по умолчанию <имя>_annotated.mp4).",
    )
    p.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Веса YOLO (только для --detector yolo).",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Порог уверенности человека (YOLO).",
    )
    p.add_argument(
        "--stable-frames",
        type=int,
        default=8,
        metavar="N",
        help="Подряд кадров одного сырого состояния «в зоне / нет» до смены логического пусто/занят.",
    )
    p.add_argument(
        "--motion-ratio",
        type=float,
        default=0.02,
        metavar="R",
        help="Для motion: доля пикселей переднего плана в ROI (0–1), выше — «занято».",
    )
    p.add_argument(
        "--motion-warmup",
        type=int,
        default=45,
        metavar="K",
        help="Первые K кадров для motion не считаем занятостью (обучение фона).",
    )
    p.add_argument(
        "--csv",
        type=str,
        default="",
        help="Сохранить таблицу событий в CSV (pandas).",
    )
    p.add_argument(
        "--report",
        type=str,
        default="",
        help="Текстовый отчёт со средней задержкой и интервалами.",
    )
    args = p.parse_args()
    video = args.video_opt if args.video_opt else args.video_pos
    if not video:
        p.error('Укажите видео: py main.py "файл.mp4"')
    args.video = video
    if args.stable_frames < 1:
        p.error("--stable-frames >= 1")
    if not 0 < args.motion_ratio <= 1.0:
        p.error("--motion-ratio должен быть в (0, 1]")
    return args


def bbox_center_in_roi(
    x1: float, y1: float, x2: float, y2: float, roi: Tuple[int, int, int, int]
) -> bool:
    rx, ry, rw, rh = roi
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return bool(rx <= cx <= rx + rw and ry <= cy <= ry + rh)


def detect_person_yolo(
    frame: np.ndarray,
    model: Any,
    roi: Tuple[int, int, int, int],
    conf: float,
) -> bool:
    results = model(frame, classes=[0], conf=conf, verbose=False)
    if not results:
        return False
    r0 = results[0]
    if r0.boxes is None or len(r0.boxes) == 0:
        return False
    for row in r0.boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = map(float, row)
        if bbox_center_in_roi(x1, y1, x2, y2, roi):
            return True
    return False


def detect_motion_roi(
    frame: np.ndarray,
    subtractor: cv2.BackgroundSubtractor,
    roi: Tuple[int, int, int, int],
    min_ratio: float,
    frame_idx: int,
    warmup: int,
) -> bool:
    if frame_idx < warmup:
        subtractor.apply(frame)
        return False
    fg = subtractor.apply(frame)
    _, binary = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
    rx, ry, rw, rh = roi
    h, w = binary.shape[:2]
    rx2 = min(rx + rw, w)
    ry2 = min(ry + rh, h)
    if rx2 <= rx or ry2 <= ry:
        return False
    patch = binary[ry:ry2, rx:rx2]
    ratio = float(np.count_nonzero(patch)) / float(patch.size)
    return ratio >= min_ratio


def update_stable_state(
    raw_occupied: bool,
    stable: Optional[PersonState],
    streak_occ: int,
    streak_emp: int,
    n_confirm: int,
) -> Tuple[Optional[PersonState], int, int]:
    if raw_occupied:
        streak_occ += 1
        streak_emp = 0
    else:
        streak_emp += 1
        streak_occ = 0

    if stable is None:
        if streak_occ >= n_confirm:
            stable = "occupied"
        elif streak_emp >= n_confirm:
            stable = "empty"
    else:
        if stable == "empty" and streak_occ >= n_confirm:
            stable = "occupied"
        elif stable == "occupied" and streak_emp >= n_confirm:
            stable = "empty"

    return stable, streak_occ, streak_emp


def run() -> None:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.is_file():
        print(f"Файл не найден: {video_path}", file=sys.stderr)
        sys.exit(1)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Не удалось открыть видео: {video_path}", file=sys.stderr)
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fps = max(fps, 1e-3)
    dt = 1.0 / fps

    ok, first = cap.read()
    if not ok or first is None:
        print("Не удалось прочитать первый кадр.", file=sys.stderr)
        cap.release()
        sys.exit(1)

    window = "Выберите зону столика (прямоугольник) и нажмите SPACE или ENTER"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    roi_xywh = cv2.selectROI(window, first, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window)

    rx, ry, rw, rh = map(int, roi_xywh)
    if rw <= 0 or rh <= 0:
        print("ROI не выбран.", file=sys.stderr)
        cap.release()
        sys.exit(1)

    roi: Tuple[int, int, int, int] = (rx, ry, rw, rh)
    print(f"ROI: x={rx}, y={ry}, w={rw}, h={rh}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    out_path = (
        Path(args.output)
        if args.output
        else video_path.with_name(video_path.stem + "_annotated.mp4")
    )
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        print(f"Не удалось создать выходное видео: {out_path}", file=sys.stderr)
        cap.release()
        sys.exit(1)

    model: Any = None
    subtractor: Optional[cv2.BackgroundSubtractor] = None
    raw_fn: Callable[..., bool]

    if args.detector == "yolo":
        try:
            from ultralytics import YOLO
        except ImportError:
            print("Для --detector yolo: pip install ultralytics", file=sys.stderr)
            sys.exit(1)
        print("Загрузка YOLO...")
        model = YOLO(args.model)

        def raw_fn(frame: np.ndarray, idx: int) -> bool:
            return detect_person_yolo(frame, model, roi, args.conf)

    else:
        subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=True
        )
        print(
            f"Режим движения (MOG2): порог доли в ROI={args.motion_ratio}, "
            f"прогрев {args.motion_warmup} кадр."
        )

        def raw_fn(frame: np.ndarray, idx: int) -> bool:
            assert subtractor is not None
            return detect_motion_roi(
                frame,
                subtractor,
                roi,
                args.motion_ratio,
                idx,
                args.motion_warmup,
            )

    n_confirm = args.stable_frames
    print(f"Детектор: {args.detector}; stable_frames={n_confirm}")

    events: List[EventRow] = []
    durations_empty_to_approach: List[float] = []
    last_empty_time: Optional[float] = None

    stable: Optional[PersonState] = None
    streak_occ = 0
    streak_emp = 0
    frame_idx = 0
    problem_frame_path = out_path.with_name(out_path.stem + "_problem_frame.png")
    best_approach_after_empty: Optional[float] = None
    problem_frame_saved = False

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        t = frame_idx * dt
        raw_occ = raw_fn(frame, frame_idx)

        prev_stable = stable
        stable, streak_occ, streak_emp = update_stable_state(
            raw_occ, stable, streak_occ, streak_emp, n_confirm
        )

        if prev_stable is not None and stable is not None and stable != prev_stable:
            if stable == "empty":
                events.append(EventRow(frame_idx, t, "table_empty"))
                last_empty_time = t
            else:
                events.append(EventRow(frame_idx, t, "table_occupied"))
                if not problem_frame_saved:
                    cv2.imwrite(str(problem_frame_path), frame)
                    problem_frame_saved = True
                if prev_stable == "empty":
                    events.append(EventRow(frame_idx, t, "approach"))
                    if last_empty_time is not None:
                        delay = t - last_empty_time
                        durations_empty_to_approach.append(delay)
                        if (
                            best_approach_after_empty is None
                            or delay < best_approach_after_empty
                        ):
                            cv2.imwrite(str(problem_frame_path), frame)
                            best_approach_after_empty = delay
                            problem_frame_saved = True

        display: PersonState = stable if stable is not None else (
            "occupied" if raw_occ else "empty"
        )
        color = (0, 0, 255) if display == "occupied" else (0, 255, 0)
        x, y, w, h = roi
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    df = pd.DataFrame(
        [{"frame": e.frame, "time_sec": e.time_sec, "event": e.event} for e in events]
    )

    mean_delay: Optional[float] = None
    if durations_empty_to_approach:
        mean_delay = float(np.mean(durations_empty_to_approach))

    if args.csv and not df.empty:
        df.to_csv(args.csv, index=False, encoding="utf-8-sig")
        print(f"\nСобытия сохранены в CSV: {Path(args.csv).resolve()}")

    print(f"\nСобытий: {len(df)}; пусто→подход: {len(durations_empty_to_approach)}")
    if mean_delay is not None:
        print(f"Среднее время пусто→подход: {mean_delay:.2f} сек")
    else:
        print("Нет пар для среднего (table_empty → next approach).")

    report_body: List[str] = [
        "Отчёт: прототип детекции столика",
        f"Видео: {video_path}",
        f"Детектор: {args.detector}",
        f"stable_frames={n_confirm}",
        f"Интервалов пусто→подход: {len(durations_empty_to_approach)}",
    ]
    if mean_delay is not None:
        report_body.append(f"Средняя задержка (сек): {mean_delay:.4f}")
        report_body.append("")
        report_body.append("Интервалы (сек):")
        for i, d in enumerate(durations_empty_to_approach, 1):
            report_body.append(f"  {i}. {d:.4f}")

    if args.report:
        Path(args.report).write_text("\n".join(report_body) + "\n", encoding="utf-8")
        print(f"\nТекстовый отчёт: {Path(args.report).resolve()}")

    # выходное видео сохраняется рядом с исходным


if __name__ == "__main__":
    run()
