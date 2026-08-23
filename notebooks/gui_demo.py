import tkinter as tk
from PIL import ImageTk,Image,ImageDraw
import numpy as np
import cv2
import os
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
model = joblib.load(os.path.join(REPO_ROOT, 'models', 'sinhala-character-knn.sav'))

width = 500
height = 500

font_btn='Helvetica 20 bold'
font_label = 'Helvetica 18 bold'

# category_dict (see notebooks/01_build_dataset.ipynb) = {'a':0,'ae':1,'e':2,'u':3}
# label_dict below is the corrected glyph mapping (see docs/ml-task.md) -
# the previous version {0:'අ',1:'එ',2:'ඉ',3:'උ'} didn't match category_dict.
label_dict={0:'අ',1:'ඇ',2:'එ',3:'උ'}

win = tk.Tk()
win.title('Sinhala Character Learning - Demo')

count = 0

last_x, last_y = None, None
brush_size = 6
def event_function(event):

    global last_x, last_y

    x, y = event.x, event.y

    if last_x is not None and last_y is not None:
        # draw smooth line on Tkinter canvas
        canvas.create_line(
            last_x, last_y, x, y,
            width=brush_size,
            fill='black',
            capstyle=tk.ROUND,
            smooth=True
        )

        # draw same line on PIL image
        img_draw.line(
            [last_x, last_y, x, y],
            fill='black',
            width=brush_size
        )

    last_x, last_y = x, y

def reset_last(event):
    global last_x, last_y
    last_x, last_y = None, None

def save():
    global count

    img_array = np.array(img)
    path = os.path.join(REPO_ROOT, 'data', str(count)+'.png')
    cv2.imwrite(path,img_array)
    count = count+1

canvas = tk.Canvas(win,width=width,height=height,bg='white')
canvas.grid(row=0,column= 0,columnspan=4)

btn_canvas = tk.Canvas(win, width=140, height=50, highlightthickness=0)
btn_canvas.grid(row=1, column=0, pady=10)

btn_canvas.create_rectangle(
    0, 0, 140, 50,
    fill='green',
    outline='green'
)

btn_canvas.create_text(
    70, 25,
    text='SAVE',
    fill='white',
    font=('Helvetica', 20, 'bold')
)

btn_canvas.bind("<Button-1>", lambda e: save())

def predict():
    img_array = np.array(img)

    # convert to grayscale (you DID this during dataset creation)
    img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

    # resize to 8x8 (same as training)
    img_array = cv2.resize(img_array, (8, 8))

    # flatten to (1,64) EXACTLY like data.npy
    img_array = img_array.reshape(1, 64)

    # predict
    result = int(model.predict(img_array)[0])

    label_status.config(
        text=f"PREDICTED CHARACTER : {label_dict[result]}"
    )
    print(label_dict[result])

btn_predict = tk.Canvas(win, width=140, height= 50, highlightthickness=0)
btn_predict.grid(row=1,column = 1,pady = 10)

btn_predict.create_rectangle(
    0,0,160,50,
    fill='blue',
    outline='blue'
)
btn_predict.create_text (
    80,25,
    text='PREDICT',
    fill ='white',
    font =('Helvetica',20,'bold')
)
btn_predict.bind("<Button-1>",lambda e:predict())

def clear():
    global img,img_draw
    canvas.delete('all')
    img=Image.new('RGB',(width,height),(255,255,255))
    img_draw =ImageDraw.Draw(img)

btn_clear = tk.Canvas(win, width=140, height= 50, highlightthickness=0)
btn_clear.grid(row=1,column = 2,pady = 10)

btn_clear.create_rectangle(
    0,0,140,50,
    fill='orange',
    outline='orange'
)
btn_clear.create_text (
    80,25,
    text='CLEAR',
    fill ='white',
    font =('Helvetica',20,'bold')
)
btn_clear.bind("<Button-1>",lambda e:clear())

def exit_action(event=None):
    win.destroy()

btn_exit = tk.Canvas(win, width=140, height= 50, highlightthickness=0)
btn_exit.grid(row=1,column = 3,pady = 10)

rect_exit=btn_exit.create_rectangle(
    0,0,140,50,
    fill='red',
    outline='red'
)
text_exit=btn_exit.create_text (
    70,25,
    text='EXIT',
    fill ='white',
    font =('Helvetica',20,'bold')
)
btn_exit.bind("<Button-1>", exit_action)
btn_exit.tag_bind(rect_exit, "<Button-1>", exit_action)
btn_exit.tag_bind(text_exit, "<Button-1>", exit_action)

label_status = tk.Label(
    win,
    text='PREDICTED CHARACTER : NONE',
    bg='white',
    fg='black',
    font=font_label
)

label_status.grid(row=2, column=0, columnspan=4, pady=15)

canvas.bind('<B1-Motion>',event_function)
canvas.bind('<ButtonRelease-1>', reset_last)
img = Image.new('RGB',(width,height),(255,255,255))
img_draw = ImageDraw.Draw(img)

win.lift()
win.attributes('-topmost', True)
win.after(300, lambda: win.attributes('-topmost', False))

win.mainloop()
