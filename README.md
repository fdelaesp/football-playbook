# Football Playbook

Convierte una transmisión de fútbol en un playbook: detecta y sigue a cada jugador y dibuja el recorrido que hizo, pegado al césped aunque la cámara se mueva. Los mismos datos de tracking alimentan un simulador web que reproduce la jugada.

Hecho con modelos YOLO open source (Ultralytics), tracking BoT-SORT y OpenCV.

**Demo en vivo:** https://football-playbook-eight.vercel.app (Barcelona 1-2 Real Madrid, 25 oct 2026). La página está en `web/` y se publica con `vercel deploy --prod` desde esa carpeta, subiendo el `clasico_tracking.mp4` local. El repo no guarda video (`*.mp4` está en `.gitignore`), así que un deploy conectado a GitHub saldría sin video: genera el MP4 con `playbook.py` y cópialo a `web/` antes de desplegar.

## Qué hace

1. **Detecta** jugadores y balón en cada frame (YOLO11, clases COCO).
2. **Sigue** a cada jugador con un ID estable (BoT-SORT, ajustes en `tracker.yaml`).
3. **Compensa el movimiento de cámara** con flujo óptico sobre el césped, así los rastros se quedan en la cancha cuando la cámara gira o hace zoom.
4. **Separa equipos** con k-means sobre el color de camiseta.
5. **Maneja cortes de cámara**: un corte cierra la toma, el tracking se reinicia y el video sigue.
6. **Genera**
   - `out/<clip>_tracking.mp4`: la transmisión real con un rastro detrás de cada jugador, el portador del balón resaltado y un minimapa en movimiento.
   - `out/<clip>_tracks.json`: posiciones por frame, que el simulador reproduce.

## Uso

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 playbook.py --selftest
py -3.13 playbook.py partido.mp4 --start 0 --dur 60 --imgsz 1920
```

| Opción | Por defecto | Para qué |
|---|---|---|
| `--start` | 0 | segundo inicial |
| `--dur` | 30 | segundos a procesar |
| `--imgsz` | 1280 | subir a 1920 si los jugadores se ven pequeños |
| `--crop x,y,w,h` | ninguno | quitar barras negras o gráficos |
| `--conf` | 0.1 | umbral de detección |

En CPU tarda cerca de 1 minuto por cada 5 segundos de video 1080p con `--imgsz 1920`. Con PyTorch para CUDA va mucho más rápido.

## Simulador

`sim/index.html` reproduce un `*_tracks.json`: puntos que se mueven con su rastro, play/pausa, velocidad, barra de tiempo y contador de tomas. Si el `*_tracking.mp4` está junto al JSON, el video se reproduce al lado, sincronizado.

```powershell
py -3.13 -m http.server 8000
```

Abre `http://localhost:8000/sim/` (carga `sim/demo/clasico_tracks.json`), o `?data=../out/<clip>_tracks.json` para tu propio clip. También puedes arrastrar el JSON y el MP4 a la página.

## Límites

- Minimapa y simulador usan la perspectiva de la cámara en el primer frame, no una vista cenital en metros. Para eso hace falta un modelo de puntos clave de la cancha.
- Árbitro y porteros caen en el equipo de color más parecido.
- Transmisiones pequeñas o borrosas (360p, paneos rápidos) parten los IDs en trozos cortos.
- La estimación de cámara deriva poco a poco en tomas sin corte muy largas (más de unos 30 s).

## Metraje

El repo no incluye video de partidos: las transmisiones pertenecen a las ligas y televisoras, usa clips que tengas derecho a usar. `sim/demo/clasico_tracks.json` solo contiene posiciones extraídas de la cámara táctica del Barcelona vs Real Madrid del 25 de octubre de 2026.
