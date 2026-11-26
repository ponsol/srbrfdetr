import sys
import os
import cv2
from rfdetr import RFDETRMedium
import time


PTH_PATH = 'srb_runs-rf-juan5/checkpoint_best_ema.pth'
PTH_PATH = 'srb_runs-rf_hoy/checkpoint_best_ema.pth'
INDIR = 'imagenes_png'
OUTDIR = 'anotaciones_detect'
THRESHOLD = 0.5
EXTS = ('.png', '.jpg', '.jpeg', '.bmp')
DRAW_BOXES = 1
PRED_IMG_DIR = 'images_predict'

CLASES = {
    0: "Type III",
    1: "Type IIIb",
    2: "Type IIIk",
    3: "Type IIIs",
    4: "Type DP",
    5: "Type O",
}

# Colores BGR
COLORES = {
    0: (0, 255, 0),
    1: (255, 0, 0),
    2: (0, 255, 255),
    3: (255, 0, 255),
    4: (255, 255, 0),
    5: (0, 165, 255),
}

MDIR='~/srbwork/srb-aimodel/detr'
PTH_PATH = os.path.join(os.path.expanduser(MDIR), PTH_PATH)


pth_path = PTH_PATH

if not os.path.isfile(pth_path):
    print(f"Error: checkpoint not found: {os.path.abspath(pth_path)}")
    sys.exit(1)

indir = sys.argv[1] if len(sys.argv) > 1 else INDIR
outdir = sys.argv[2] if len(sys.argv) > 2 else OUTDIR

if not os.path.isdir(indir):
    print(f"Error: {indir} is not a directory")
    sys.exit(1)

names = sorted(f for f in os.listdir(indir) if f.lower().endswith(EXTS))
if not names:
    print(f"Error: no images found in {indir}")
    sys.exit(1)

os.makedirs(outdir, exist_ok=True)
if DRAW_BOXES == 1:
    os.makedirs(PRED_IMG_DIR, exist_ok=True)

print(f"Loading model via rfdetr: {pth_path}")
model = RFDETRMedium(pretrain_weights=pth_path, device="cpu")

total_boxes = 0
for i, name in enumerate(names, 1):
    image_path = os.path.join(indir, name)
    image = cv2.imread(image_path)
    if image is None:
        print(f"[{i}/{len(names)}] {name}: cannot read, skipped")
        continue
    h, w = image.shape[:2]

    detections = model.predict(image_path, threshold=THRESHOLD)

    if ( i%10 == 1 ):
       start_time = time.perf_counter()
    if ( i%10 == 0 ):
       end_time = time.perf_counter()
       elapsed_time = end_time - start_time
       print('')
       print(f"{elapsed_time:.6f} #time(s) for 10 images")
       print('')



    lines = []
    counts = {}
    for box, class_id, conf in zip(detections.xyxy, detections.class_id, detections.confidence):
        x1, y1, x2, y2 = (float(v) for v in box)
        x1 = min(max(x1, 0.0), w)
        x2 = min(max(x2, 0.0), w)
        y1 = min(max(y1, 0.0), h)
        y2 = min(max(y2, 0.0), h)
        if x2 <= x1 or y2 <= y1:
            continue
        cx = (x1 + x2) / 2.0 / w
        cy = (y1 + y2) / 2.0 / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append(f"{int(class_id)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} -1 {float(conf):.4f}")

        if DRAW_BOXES == 1:
            cls = int(class_id)
            counts[cls] = counts.get(cls, 0) + 1
            color = COLORES.get(cls, (255, 255, 255))
            label = f"{CLASES.get(cls, str(cls))} #{counts[cls]} {float(conf):.2f}"
            p1 = (int(x1), int(y1))
            p2 = (int(x2), int(y2))
            cv2.rectangle(image, (p1[0] - 1, p1[1] - 1), (p2[0] + 1, p2[1] + 1), (255, 255, 255), 4)
            cv2.rectangle(image, p1, p2, color, 2)
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image, (p1[0] + 2, p1[1] + 2), (p1[0] + 6 + tw, p1[1] + 8 + th), (0, 0, 0), -1)
            cv2.putText(image, label, (p1[0] + 4, p1[1] + 4 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    out_path = os.path.join(outdir, os.path.splitext(name)[0] + ".txt")
    with open(out_path, "w") as fh:
        for line in lines:
            fh.write(line + "\n")

    if DRAW_BOXES == 1:
        cv2.imwrite(os.path.join(PRED_IMG_DIR, name), image)

    total_boxes += len(lines)
    print(f"[{i}/{len(names)}] {name}: {len(lines)} boxes -> {out_path}")

print(f"{len(names)} images, {total_boxes} boxes written to {outdir}/")
