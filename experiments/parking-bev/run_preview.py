import tkinter as tk

import cv2
from PIL import Image, ImageTk


class RunPreview:
    def __init__(self):
        self.window = tk.Tk()
        self.window.title('Lot 1 | Multi-camera fusion')
        self.window.configure(background='#15191d', padx=18, pady=15)
        self.closed = False
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        self.title = tk.Label(self.window, background='#15191d', foreground='#f6f7f8',
                              font=('Segoe UI', 17, 'bold'))
        self.title.pack(anchor='w')
        self.status = tk.Label(self.window, background='#15191d', foreground='#c5cdd3',
                               font=('Segoe UI', 11), pady=7)
        self.status.pack(anchor='w')
        self.panels = tk.Frame(self.window, background='#15191d')
        self.panels.pack()
        self.images = []
        self.captions = []
        for index in range(3):
            image = tk.Label(self.panels, background='#222930', width=350, height=450)
            image.grid(row=1, column=index, padx=(0, 8), sticky='n')
            caption = tk.Label(self.panels, background='#15191d', foreground='#c5cdd3',
                               font=('Segoe UI', 10), pady=5)
            caption.grid(row=0, column=index, sticky='w')
            self.images.append(image)
            self.captions.append(caption)
        self.photos = []

    def close(self):
        self.closed = True
        self.window.destroy()

    def show(self, title, status, panels=()):
        if self.closed:
            return
        self.title.configure(text=title)
        self.status.configure(text=status)
        self.photos = []
        for index, (widget, caption) in enumerate(zip(self.images, self.captions)):
            frame = Image.new('RGB', (350, 450), '#222930')
            caption.configure(text='')
            if index < len(panels):
                name, bgr = panels[index]
                image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                image.thumbnail(frame.size, Image.Resampling.BILINEAR)
                frame.paste(image, ((350 - image.width) // 2, (450 - image.height) // 2))
                caption.configure(text=name)
            self.photos.append(ImageTk.PhotoImage(frame))
            widget.configure(image=self.photos[-1])
        self.window.update()

    def show_pair(self, number, total, first, second, rectified, points_a, points_b):
        left, right = rectified[first], rectified[second]
        overlay = cv2.addWeighted(left, 0.5, right, 0.5, 0)
        for a, b in zip(points_a[::8], points_b[::8]):
            source, destination = tuple(a.round().astype(int)), tuple(b.round().astype(int))
            cv2.line(overlay, source, destination, (30, 190, 255), 1, cv2.LINE_AA)
            cv2.circle(overlay, source, 2, (30, 190, 255), -1, cv2.LINE_AA)
        self.show('2 / 4  RGB feature matching', f'Pair {number} / {total}  •  {len(points_a)} tracked matches',
                  [(first, left), (second, right), ('Tracked points in overlap', overlay)])

    def wait(self):
        if not self.closed:
            self.window.mainloop()
