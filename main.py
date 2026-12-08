import tkinter as tk
from tkinter import filedialog, messagebox
from predict import Predictor
from webcam import capture
def main():
    root=tk.Tk()
    root.title('Smart Bin AI')
    root.geometry('540x300')
    try: predictor=Predictor()
    except Exception as e:
        messagebox.showerror('Model unavailable',str(e))
        root.destroy()
        return
    output=tk.StringVar(value='Choose an image or capture one from your webcam.')
    def run(action):
        try:
            result=action()
            if result: output.set(result)
        except Exception as e: messagebox.showerror('Error',str(e))
    def upload():
        path=filedialog.askopenfilename(filetypes=[('Images','*.jpg *.jpeg *.png'),('All files','*.*')])
        if path: run(lambda:predictor.file(path))
    tk.Label(root,text='Smart Bin AI',font=('Arial',24,'bold')).pack(pady=20)
    tk.Button(root,text='Upload image',command=upload).pack(pady=5)
    tk.Button(root,text='Webcam capture',command=lambda:run(lambda:capture(predictor))).pack(pady=5)
    tk.Label(root,textvariable=output,wraplength=480).pack(pady=20)
    root.mainloop()
if __name__=='__main__': main()
