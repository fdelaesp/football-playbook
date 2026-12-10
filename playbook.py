"""Broadcast footage -> player tracking -> "playbook" (rutas de cada jugador).

Uso:
  py -3.13 playbook.py partido.mp4 --start 0 --dur 60 --imgsz 1920
  py -3.13 playbook.py --selftest

Salida (carpeta out/):
  <clip>_tracking.mp4  transmision real con el rastro de cada jugador pegado al cesped + minimapa
  <clip>_tracks.json   posiciones por frame; abrelo en sim/index.html para correr la simulacion

Como funciona: YOLO detecta personas y balon, BoT-SORT les da ID, flujo optico
compensa el movimiento de camara, k-means sobre color de camiseta separa equipos.
Si hay un corte de camara (repeticion, primer plano) se reinicia el tracking y sigue.
"""
import argparse
import collections
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

PERSON, BALL = 0, 32  # clases COCO
BALL_BGR = (0, 230, 255)
TAIL_SECONDS = 2.5  # largo del rastro dibujado sobre el video


def green_mask(bgr):
    return cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), (30, 40, 40), (90, 255, 255))


def on_grass(frame, x, y):
    """Descarta publico/banquillo: los pies deben pisar cesped."""
    h, w = frame.shape[:2]
    patch = frame[max(0, y - 2):min(h, y + 8), max(0, x - 10):min(w, x + 10)]
    return patch.size > 0 and green_mask(patch).mean() > 255 * 0.4


def jersey_color(frame, x1, y1, x2, y2):
    """Color medio del torso en Lab, ignorando pixeles de cesped."""
    h, w = y2 - y1, x2 - x1
    patch = frame[y1 + h // 5:y1 + h // 2, x1 + w // 4:x2 - w // 4]
    if patch.size == 0:
        return None
    keep = green_mask(patch).reshape(-1) == 0
    if keep.sum() < 5:
        return None
    return cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3)[keep].mean(0)


def camera_step(prev_gray, gray, boxes, grass=None):
    """Transformacion frame actual -> frame previo, usando solo cesped sin jugadores."""
    # Solo cesped: marcador/logos (fijos) y publico/jugadores (se mueven solos) engañan al estimador.
    mask = np.full(prev_gray.shape, 255, np.uint8) if grass is None else cv2.erode(grass, np.ones((15, 15), np.uint8))
    for x1, y1, x2, y2 in boxes:
        mask[max(0, y1 - 10):y2 + 10, max(0, x1 - 10):x2 + 10] = 0  # margen: sombras y piernas
    pts = cv2.goodFeaturesToTrack(prev_gray, 500, 0.003, 10, mask=mask)  # cesped tiene poca textura: umbral bajo
    if pts is None or len(pts) < 8:
        return np.eye(3)
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None)
    good = status.ravel() == 1
    if good.sum() < 8:
        return np.eye(3)
    # ponytail: similitud (traslacion+zoom+giro), no homografia completa: acumular
    # homografias explota con paneos rapidos. Precio: no corrige perspectiva.
    aff, _ = cv2.estimateAffinePartial2D(nxt[good], pts[good], method=cv2.RANSAC, ransacReprojThreshold=3.0)
    return np.vstack([aff, [0, 0, 1]]) if aff is not None else np.eye(3)


def warp(hom, x, y):
    v = hom @ np.array([x, y, 1.0])
    return v[0] / v[2], v[1] / v[2]


def read_frame(cap, crop):
    ok, frame = cap.read()
    if ok and crop:
        x, y, w, h = crop
        frame = frame[y:y + h, x:x + w]
    return frame if ok else None


def track_clip(cap, n_frames, crop, model, imgsz, conf):
    """Pasada 1 de UNA toma de camara. Para en el primer corte.

    Devuelve (frames, colors, refs, cut): por frame la lista de (id, clase, caja, punto en
    coordenadas del primer frame, conf); refs[i] lleva el frame i al primer frame.
    """
    frames, refs, colors = [], [], collections.defaultdict(list)
    to_ref, prev_gray, prev_boxes, prev_grass = np.eye(3), None, [], None
    for _ in range(n_frames):
        frame = read_frame(cap, crop)
        if frame is None:
            return frames, colors, refs, False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            if cv2.absdiff(prev_gray, gray).mean() > 14:  # corte de camara (medido: paneo <10, corte 18). ponytail: umbral fijo
                return frames, colors, refs, True
            # ponytail: transformacion acumulada, deriva en tomas largas (>~30 s).
            # Mejora: modelo de keypoints de cancha por frame.
            to_ref = to_ref @ camera_step(prev_gray, gray, prev_boxes, prev_grass)
        # botsort trae compensacion de camara; bytetrack pierde los ID en cada paneo
        res = model.track(frame, persist=True, classes=[PERSON, BALL], tracker=str(Path(__file__).parent / "tracker.yaml"),
                          imgsz=imgsz, conf=conf, verbose=False)[0]
        dets, prev_boxes = [], []
        for box in res.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls)
            if cls == BALL:
                dets.append((-1, BALL, (x1, y1, x2, y2), warp(to_ref, (x1 + x2) / 2, (y1 + y2) / 2),
                             float(box.conf)))
                continue
            prev_boxes.append((x1, y1, x2, y2))
            foot = ((x1 + x2) // 2, y2)
            if box.id is None or not on_grass(frame, *foot):
                continue
            tid = int(box.id)
            color = jersey_color(frame, x1, y1, x2, y2)
            if color is not None:
                colors[tid].append(color)
            dets.append((tid, PERSON, (x1, y1, x2, y2), warp(to_ref, *foot), float(box.conf)))
        balls = [d for d in dets if d[1] == BALL]
        if len(balls) > 1:  # un solo balon: el de mayor confianza
            best = max(balls, key=lambda d: d[4])
            dets = [d for d in dets if d[1] != BALL] + [best]
        frames.append(dets)
        refs.append(to_ref.copy())
        prev_gray, prev_grass = gray, green_mask(frame)
    return frames, colors, refs, False


def assign_teams(colors, min_len):
    """k-means (k=2) sobre color medio de camiseta. Devuelve {id: color BGR del equipo}."""
    # ponytail: arbitro y porteros caen en el equipo de color mas parecido. Mejora: k=3 o clasificador.
    ids = [t for t, c in colors.items() if len(c) >= min_len]
    if len(ids) < 2:
        return {t: (255, 255, 255) for t in ids}
    data = np.float32([np.median(colors[t], axis=0) for t in ids])
    _, labels, centers = cv2.kmeans(data, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5),
                                    5, cv2.KMEANS_PP_CENTERS)
    bgr = cv2.cvtColor(np.uint8(centers).reshape(1, 2, 3), cv2.COLOR_LAB2BGR)
    # camisetas oscuras (granate, azul) se pierden sobre el cesped: mismo tono, mas brillo
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hsv[..., 2] = np.maximum(hsv[..., 2], 235)
    hsv[..., 1] = np.minimum(255, hsv[..., 1].astype(int) * 3 // 2).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]
    return {t: tuple(int(v) for v in bgr[int(l)]) for t, l in zip(ids, labels.ravel())}


def draw_tail(img, pts, color, max_thick):
    """Rastro que engorda hacia la posicion actual: se lee la direccion del movimiento."""
    n = len(pts)
    for j in range(1, n):
        a, b = pts[j - 1], pts[j]
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) > 120:  # salto de ID, no movimiento real
            continue
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, 1 + max_thick * j // n, cv2.LINE_AA)


def hexcolor(bgr):
    return "#%02x%02x%02x" % (bgr[2], bgr[1], bgr[0])


def render_segment(cap, frames, refs, teams, crop, fps, writer):
    """Pasada 2: dibuja sobre la transmision real y devuelve el segmento para el JSON."""
    keep = [d for f in frames for d in f if d[0] in teams or d[1] == BALL]
    pts = np.array([d[3] for d in keep]) if keep else np.zeros((1, 2))
    lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    span = np.maximum(hi - lo, 1)
    disp = {}  # IDs de BoT-SORT llegan a 1400: se muestran 1, 2, 3... por toma
    for f in frames:
        for d in f:
            if d[0] in teams and d[0] not in disp:
                disp[d[0]] = len(disp) + 1
    tail_len = int(TAIL_SECONDS * fps)
    tails, seen, out_frames = {}, {}, []
    for i, dets in enumerate(frames):
        frame = read_frame(cap, crop)
        if frame is None:
            break
        h, w = frame.shape[:2]
        inv = np.linalg.inv(refs[i])
        ball = next((d for d in dets if d[1] == BALL), None)
        players = [d for d in dets if d[0] in teams]
        carrier = None
        if ball and players:
            bx, by = (ball[2][0] + ball[2][2]) / 2, ball[2][3]
            carrier = min(players, key=lambda d: (d[2][0] + d[2][2] - 2 * bx) ** 2 / 4 + (d[2][3] - by) ** 2)[0]
        rows = []
        for d in players + ([ball] if ball else []):
            key = "ball" if d[1] == BALL else d[0]
            tails.setdefault(key, collections.deque(maxlen=tail_len)).append(d[3])
            seen[key] = i
            nx, ny = (np.array(d[3]) - lo) / span
            rows.append([0 if key == "ball" else disp[key], hexcolor(BALL_BGR if key == "ball" else teams[key]),
                         round(float(nx), 4), round(float(ny), 4)])
        out_frames.append(rows)
        for key in [k for k, s in seen.items() if s < i - fps // 2]:  # track perdido > 0.5 s: se borra
            del tails[key], seen[key]

        # rastros en coordenadas de la imagen ACTUAL: se quedan pegados al cesped aunque la camara gire
        overlay = frame.copy()
        for key, dq in tails.items():
            img_pts = [warp(inv, *p) for p in dq]
            draw_tail(overlay, img_pts, BALL_BGR if key == "ball" else teams[key], 2 if key == "ball" else 5)
        frame = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)
        for tid, cls, (x1, y1, x2, y2), _, _ in players:
            color = teams[tid]
            rx = max((x2 - x1) // 2, 8)
            cv2.ellipse(frame, ((x1 + x2) // 2, y2), (rx, rx // 3), 0, -45, 235, color, 2, cv2.LINE_AA)
            if tid == carrier:
                cv2.ellipse(frame, ((x1 + x2) // 2, y2), (rx + 6, rx // 3 + 3), 0, 0, 360, BALL_BGR, 2, cv2.LINE_AA)
            label = str(disp[tid])
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if ball:
            x1, y1, x2, y2 = ball[2]
            cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 9, BALL_BGR, 2, cv2.LINE_AA)

        # minimapa abajo a la derecha: puntos que se mueven con su rastro
        mw, mh, pad = w // 4, h // 4, 14
        mm = np.full((mh, mw, 3), (60, 130, 60), np.uint8)
        scale = min((mw - 2 * pad) / span[0], (mh - 2 * pad) / span[1])

        def to_mm(p):
            return pad + (p[0] - lo[0]) * scale, pad + (p[1] - lo[1]) * scale

        for key, dq in tails.items():
            color = BALL_BGR if key == "ball" else teams[key]
            mp = [to_mm(p) for p in dq]
            draw_tail(mm, mp, color, 2)
            cx, cy = map(int, mp[-1])
            cv2.circle(mm, (cx, cy), 3 if key == "ball" else 5, color, -1, cv2.LINE_AA)
            cv2.circle(mm, (cx, cy), 3 if key == "ball" else 5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.rectangle(mm, (0, 0), (mw - 1, mh - 1), (255, 255, 255), 2)
        frame[h - mh - 16:h - 16, w - mw - 16:w - 16] = mm
        writer.write(frame)
    return {"aspect": round(float(span[0] / span[1]), 4), "frames": out_frames}


def to_h264(tmp, out_mp4):
    if shutil.which("ffmpeg"):  # mp4v no abre en WhatsApp/LinkedIn/navegador; H.264 si
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(out_mp4)], check=True)
        Path(tmp).unlink()
    else:
        Path(tmp).replace(out_mp4)


def selftest():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 255, (240, 320), dtype=np.uint8), (5, 5), 0)
    shifted = np.roll(img, (3, 7), axis=(0, 1))  # camara se mueve 7 px en x, 3 en y
    hom = camera_step(img, shifted, [])
    x, y = warp(hom, 107, 53)
    assert abs(x - 100) < 0.5 and abs(y - 50) < 0.5, (x, y)
    x, y = warp(np.linalg.inv(hom), 100, 50)  # rastro guardado en ref vuelve a la imagen actual
    assert abs(x - 107) < 0.5 and abs(y - 53) < 0.5, (x, y)
    teams = assign_teams({1: [np.array([200, 128, 128])] * 5, 2: [np.array([205, 128, 128])] * 5,
                          3: [np.array([40, 160, 150])] * 5}, 5)
    assert teams[1] == teams[2] != teams[3], teams
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--start", type=float, default=0, help="segundo inicial")
    ap.add_argument("--dur", type=float, default=30, help="segundos a procesar")
    ap.add_argument("--crop", help="x,y,w,h para recortar (quitar marcador, bordes)")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=1280, help="subir si jugadores se ven pequenos")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--out", default=str(Path(__file__).parent / "out"))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.video or not Path(args.video).is_file():
        ap.error("falta el video o no existe")
    from ultralytics import YOLO

    crop = tuple(map(int, args.crop.split(","))) if args.crop else None
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    start, total = int(args.start * fps), int(args.dur * fps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.video).stem.replace(" ", "_")
    tmp = out / f"{stem}_tracking.tmp.mp4"
    writer, segments, pos = None, [], 0
    while pos < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start + pos)
        model = YOLO(args.model)  # modelo nuevo = tracker limpio en cada toma
        frames, colors, refs, cut = track_clip(cap, total - pos, crop, model, args.imgsz, args.conf)
        if not frames:
            break
        teams = assign_teams(colors, min_len=max(5, int(fps // 2)))  # ignora tracks de < 0.5 s
        cap.set(cv2.CAP_PROP_POS_FRAMES, start + pos)
        if writer is None:
            h, w = read_frame(cap, crop).shape[:2]
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start + pos)
        seg = render_segment(cap, frames, refs, teams, crop, fps, writer)
        seg["start_s"] = round(pos / fps, 3)
        segments.append(seg)
        print(f"toma {len(segments)}: {len(frames)} frames, {len(teams)} jugadores" + (" (corte de camara)" if cut else ""))
        pos += len(frames)
        if not cut:
            break
    if writer is None:
        raise SystemExit("sin frames: revisa --start/--dur")
    writer.release()
    to_h264(tmp, out / f"{stem}_tracking.mp4")
    data = {"video": f"{stem}_tracking.mp4", "fps": fps, "segments": segments}
    (out / f"{stem}_tracks.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"{pos} frames ({pos / fps:.1f} s) -> {out / (stem + '_tracking.mp4')} + _tracks.json")


if __name__ == "__main__":
    main()
