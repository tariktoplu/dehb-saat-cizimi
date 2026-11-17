"""Kör saat kutusu etiketleme aracı (tkinter). Her görüntüde saate tek kutu çizilir.

Kullanım: fareyle sürükleyerek kutu çiz → Enter/Space kaydet ve sonraki, r sıfırla,
Backspace önceki, q çık. Çıktı YOLO txt (sınıf 0 = saat), LabelImg ile aynı biçim.
"""
from __future__ import annotations

from pathlib import Path

from cdt.roi import Box, read_yolo_boxes, write_yolo_box


def canvas_to_box(x0: float, y0: float, x1: float, y1: float, disp_w: int, disp_h: int) -> Box | None:
    xa, xb = sorted((max(0, min(x0, disp_w)), max(0, min(x1, disp_w))))
    ya, yb = sorted((max(0, min(y0, disp_h)), max(0, min(y1, disp_h))))
    if xb - xa < 5 or yb - ya < 5:
        return None
    return ((xa + xb) / 2 / disp_w, (ya + yb) / 2 / disp_h, (xb - xa) / disp_w, (yb - ya) / disp_h)


def run_annotator(blind_dir: Path, labels_dir: Path, max_h: int = 900) -> None:
    import tkinter as tk

    from PIL import Image, ImageTk

    images = sorted(blind_dir.glob("*.jpg"))
    todo = [p for p in images if not (labels_dir / f"{p.stem}.txt").exists()]
    idx = images.index(todo[0]) if todo else 0
    root = tk.Tk()
    canvas = tk.Canvas(root, cursor="cross")
    canvas.pack()
    status = tk.Label(root, anchor="w")
    status.pack(fill="x")
    st = {"start": None, "rect": None, "box": None, "photo": None, "w": 0, "h": 0}

    def show():
        p = images[idx]
        im = Image.open(p)
        s = min(max_h / im.height, 1.0)
        im = im.resize((int(im.width * s), int(im.height * s)))
        st.update(w=im.width, h=im.height, box=None, rect=None, photo=ImageTk.PhotoImage(im))
        canvas.config(width=im.width, height=im.height)
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=st["photo"])
        existing = read_yolo_boxes(labels_dir / f"{p.stem}.txt") if (labels_dir / f"{p.stem}.txt").exists() else []
        if existing:
            xc, yc, w, h = existing[0][1]
            st["box"] = existing[0][1]
            st["rect"] = canvas.create_rectangle((xc - w / 2) * im.width, (yc - h / 2) * im.height,
                                                 (xc + w / 2) * im.width, (yc + h / 2) * im.height,
                                                 outline="red", width=3)
        done = sum((labels_dir / f"{q.stem}.txt").exists() for q in images)
        status.config(text=f"{p.name}  [{idx + 1}/{len(images)}]  tamamlanan: {done}   "
                           "sürükle=kutu, Enter=kaydet+sonraki, r=sıfırla, Backspace=önceki, q=çık")
        root.title(f"Saat kutusu — {p.name}")

    def press(e):
        st["start"] = (e.x, e.y)
        if st["rect"]:
            canvas.delete(st["rect"])
        st["rect"] = canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="red", width=3)

    def drag(e):
        if st["start"]:
            canvas.coords(st["rect"], *st["start"], e.x, e.y)

    def release(e):
        if st["start"]:
            st["box"] = canvas_to_box(*st["start"], e.x, e.y, st["w"], st["h"])
            st["start"] = None

    def save_next(_=None):
        nonlocal idx
        if st["box"] is None:
            status.config(text="Önce saatin etrafına bir kutu çizin.")
            return
        write_yolo_box(labels_dir / f"{images[idx].stem}.txt", st["box"])
        if idx < len(images) - 1:
            idx += 1
            show()
        else:
            status.config(text="Tüm görüntüler bitti. q ile çıkabilirsiniz.")

    def prev(_=None):
        nonlocal idx
        idx = max(0, idx - 1)
        show()

    def reset(_=None):
        if st["rect"]:
            canvas.delete(st["rect"])
        st.update(rect=None, box=None)

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", release)
    for k in ("<Return>", "<space>"):
        root.bind(k, save_next)
    root.bind("<BackSpace>", prev)
    root.bind("r", reset)
    root.bind("q", lambda _: root.destroy())
    show()
    root.mainloop()
